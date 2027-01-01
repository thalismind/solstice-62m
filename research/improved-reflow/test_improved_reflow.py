"""Replay the tested diff against the public trainer, never against the working files in place."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def test_improved_reflow(tmp_path):
    patch = HERE / "improved-reflow.patch"
    results = json.loads((HERE / "results.json").read_text())
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == results["patch_sha256"]

    # Copy only source and toy inputs. A fresh process keeps imports of distill.py isolated from other tests.
    files = [*ROOT.glob("*.py"), ROOT / "config.json", ROOT / "docs/fine-tuning.md",
             ROOT / "tests/test_distill.py", ROOT / "tests/toy_distill_config.json"]
    for src in files:
        dst = tmp_path / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    for options in (["--check"], []):
        subprocess.run(["git", "apply", *options, patch], cwd=tmp_path, check=True)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="", PYTHONPATH="")
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_distill.py", "-k", "reflow", "-q", "-v",
                    "--basetemp=toy"], cwd=tmp_path, env=env, check=True, timeout=180)

    # Compare payloads rather than file hashes: the two checkpoint headers can differ.
    full, = (tmp_path / "toy").rglob("full/ema.safetensors")
    a, b = load_file(full), load_file(full.parents[1] / "resumed/ema.safetensors")
    assert len(a) == results["toy_resume"]["matching_ema_tensors"] and a.keys() == b.keys()
    for key, value in a.items():
        other = b[key]
        assert value.shape == other.shape and value.dtype == other.dtype, key
        assert value.numpy().tobytes() == other.numpy().tobytes(), key
