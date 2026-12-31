"""train_lora.py shared (the direction a set of LoRAs has in common) on the CPU with small hand-made LoRA files:
identical deltas share everything, orthogonal deltas share nothing, the rsLoRA / alpha scale is read from the
metadata, a probe equal to a set member scores that member's share, and the JSON report. No model, no GPU.

    python -m pytest tests/test_train_lora_shared.py -q
"""
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_lora as T  # noqa: E402

SHAPES = {"blocks.0.attn.q": (12, 8), "blocks.0.mlp.fc1": (16, 8), "blocks.1.attn.q": (12, 8)}


def write(path, deltas, rank=4, alpha=4.0, rslora=False):
    """A LoRA file whose exact delta alpha/rank * B @ A is the given (rank <= 4) matrix per module."""
    stored = alpha * math.sqrt(rank) if rslora else alpha
    scale = stored / rank
    state = {}
    for n, d in deltas.items():
        u, s, vh = torch.linalg.svd(d.double(), full_matrices=False)
        sq = s[:rank].sqrt()
        state[f"{n}.B"] = (u[:, :rank] * sq / scale).float().contiguous()
        state[f"{n}.A"] = (sq[:, None] * vh[:rank]).float().contiguous()
    meta = {"rank": str(rank), "alpha": str(stored)}
    if rslora:
        meta.update(rslora="true", rslora_alpha=f"{alpha:g}")
    save_file(state, str(path), meta)
    return path


def low_rank(g, shape, r=2):
    return torch.randn(shape[0], r, generator=g, dtype=torch.float64) @ torch.randn(r, shape[1], generator=g,
                                                                                     dtype=torch.float64)


def run(argv):
    return T.main(["shared", *map(str, argv)])


def test_identical_deltas_share_everything(tmp_path):
    g = torch.Generator().manual_seed(0)
    d = {n: low_rank(g, s) for n, s in SHAPES.items()}
    files = [write(tmp_path / f"l{i}.safetensors", {n: (i + 1) * m for n, m in d.items()}) for i in range(3)]
    out = run(["--lora", *files])
    assert out["global"]["lam"] == pytest.approx(3.0, abs=1e-6)
    assert out["global"]["excess"] == pytest.approx(1.0, abs=1e-6)
    assert all(v == pytest.approx(1.0, abs=1e-6) for v in out["per_layer_pooled"]["share"].values())


def test_orthogonal_deltas_share_one_over_n(tmp_path):
    # each file lives on its own rows, so every pair of deltas is exactly orthogonal
    files = []
    for i in range(3):
        d = {}
        for n, (o, k) in SHAPES.items():
            m = torch.zeros(o, k, dtype=torch.float64)
            m[4 * i:4 * i + 2, :] = 1.0
            d[n] = m
        files.append(write(tmp_path / f"o{i}.safetensors", d))
    out = run(["--lora", *files])
    assert out["global"]["lam"] == pytest.approx(1.0, abs=1e-6)
    assert out["global"]["excess"] == pytest.approx(0.0, abs=1e-6)
    assert out["global"]["mean_pairwise_cos"] == pytest.approx(0.0, abs=1e-6)
    assert out["per_layer_pooled"]["mean_share"] == pytest.approx(1 / 3, abs=1e-6)


def test_scale_from_metadata_and_probe(tmp_path):
    g = torch.Generator().manual_seed(1)
    common = {n: low_rank(g, s) for n, s in SHAPES.items()}
    deltas = [{n: common[n] + 0.7 * low_rank(g, s) for n, s in SHAPES.items()} for _ in range(4)]
    files = [write(tmp_path / f"s{i}.safetensors", d, alpha=4.0 if i % 2 else 2.0, rslora=bool(i % 2))
             for i, d in enumerate(deltas)]
    # the same delta as file 0, stored with a different rank-1-padded encoding (rank 4, rsLoRA, alpha 8)
    probe = write(tmp_path / "p.safetensors", deltas[0], alpha=8.0, rslora=True)
    out = run(["--lora", *files, "--labels", "a", "b", "c", "d", "--probe", probe, "--probe-labels", "a2",
               "--out", tmp_path / "r.json"])
    assert out["probes"]["global_share"]["a2"] == pytest.approx(out["global"]["share"]["a"], rel=1e-5)
    assert out["probes"]["per_layer_pooled_share"]["a2"] == pytest.approx(out["per_layer_pooled"]["share"]["a"],
                                                                          rel=1e-5)
    assert out["probes"]["cos_to_set"]["a2"]["a"] == pytest.approx(1.0, abs=1e-5)
    # a strong common part: clearly more than the 1/N floor
    assert out["global"]["mean_share"] > 0.5
    # exact check of one layer against a dense reference
    n = "blocks.0.attn.q"
    x = torch.stack([d[n].flatten() for d in deltas])
    x = x / x.norm(dim=1, keepdim=True)
    lam = float(torch.linalg.eigvalsh(x @ x.T)[-1])
    assert out["layers"][n]["lam"] == pytest.approx(lam, rel=1e-5)
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["labels"] == ["a", "b", "c", "d"] and set(saved["layers"]) == set(SHAPES)
    assert set(saved["by_kind"]) == {"blocks.attn.q", "blocks.mlp.fc1"}


def test_needs_two_files(tmp_path):
    g = torch.Generator().manual_seed(2)
    f = write(tmp_path / "x.safetensors", {n: low_rank(g, s) for n, s in SHAPES.items()})
    with pytest.raises(SystemExit):
        run(["--lora", f])


def test_probe_layers_do_not_change_the_set(tmp_path):
    g = torch.Generator().manual_seed(3)
    files = [write(tmp_path / f"q{i}.safetensors", {n: low_rank(g, s) for n, s in SHAPES.items()}) for i in range(3)]
    extra = dict(SHAPES, **{"blocks.1.mlp.fc2": (8, 16)})
    wide = write(tmp_path / "wide.safetensors", {n: low_rank(g, s) for n, s in extra.items()})
    narrow = write(tmp_path / "narrow.safetensors", {"blocks.0.attn.q": low_rank(g, SHAPES["blocks.0.attn.q"])})
    alone = run(["--lora", *files])
    probed = run(["--lora", *files, "--probe", wide, narrow])
    assert probed["layers_used"] == alone["layers_used"] == len(SHAPES)
    assert probed["global"]["lam"] == pytest.approx(alone["global"]["lam"], rel=1e-9)
    assert probed["probes"]["layers_missing"] == {"wide": 0, "narrow": 2}
