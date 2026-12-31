"""solstice_hub.py: local files win, model-repository paths download once at the pinned revision, and other paths are left
alone. The Hub is faked: no network.

    python -m pytest tests/test_hub.py -q
"""
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import solstice_hub as H  # noqa: E402

TURBO = "pytorch/d62-1224/student-20-step.safetensors"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake hub whose downloads land in <tmp>/cache; the repository folder is empty."""
    calls = []

    def hf_hub_download(repo, path, revision=None):
        calls.append((repo, path, revision))
        if "missing" in path:
            raise OSError("404: no such file\nmore")
        file = tmp_path / "cache" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
        return str(file)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    monkeypatch.setattr(H, "ROOT", tmp_path / "repo")
    monkeypatch.chdir(tmp_path)
    return calls


def test_default_is_downloaded_at_the_pinned_revision(hub, tmp_path):
    assert H.checkpoint() == tmp_path / "cache" / TURBO
    assert hub == [(H.REPO, TURBO, H.REVISION)]
    assert len(H.REVISION) == 40   # a commit, not a branch or tag that can move


def test_local_files_win(hub, tmp_path):
    beside = tmp_path / "repo" / TURBO
    beside.parent.mkdir(parents=True)
    beside.touch()
    assert H.checkpoint(TURBO) == beside
    mine = tmp_path / TURBO
    mine.parent.mkdir(parents=True)
    mine.touch()
    assert H.checkpoint(TURBO) == Path(TURBO)
    assert hub == []


def test_a_git_lfs_pointer_is_not_a_checkpoint(hub, tmp_path):
    """A clone made without git-lfs has small text files where the weights belong."""
    pointer = tmp_path / "repo" / TURBO
    pointer.parent.mkdir(parents=True)
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    assert H.checkpoint(TURBO) == tmp_path / "cache" / TURBO


@pytest.mark.parametrize("name", ["model.safetensors", "runs/x/teacher.safetensors", "/data/pytorch/x.safetensors",
                                  "../pytorch/x.safetensors"])
def test_other_paths_are_left_alone(hub, name):
    assert H.checkpoint(name) == Path(name)
    assert hub == []


def test_failed_download_names_the_file(hub):
    with pytest.raises(FileNotFoundError, match="pytorch/missing.safetensors is not on this computer"):
        H.checkpoint("pytorch/missing.safetensors")


@pytest.mark.parametrize("args, checkpoint", [
    (["--prompt", "a cat"], TURBO),
    (["mine.safetensors", "--prompt", "a cat"], "mine.safetensors"),
    (["--prompt", "a cat", "mine.safetensors"], "mine.safetensors"),
    (["--prompt", "a cat", "--batch", "1", "mine.safetensors", "--seed", "3"], "mine.safetensors"),
])
def test_generate_command_line(hub, tmp_path, monkeypatch, args, checkpoint):
    """generate.py needs only --prompt, and the checkpoint may stand before or after the options."""
    import generate as G
    from PIL import Image
    seen = {}

    def generate(prompt, checkpoint, *a, **kw):
        seen.update(prompt=prompt, checkpoint=checkpoint)
        kw["settings"].update(steps=1, sampler="euler")
        return Image.new("RGBA", (32, 32))

    monkeypatch.setattr(G, "generate", generate)
    monkeypatch.setattr(sys, "argv", ["generate.py", *args, "--no-metadata"])
    G.main()
    assert seen["prompt"] == "a cat"
    assert seen["checkpoint"].as_posix().endswith(checkpoint)
    assert (tmp_path / "sprite.png").is_file()


def test_help_works_without_a_download():
    done = subprocess.run([sys.executable, str(ROOT / "generate.py"), "--help"], capture_output=True, text=True,
                          env={"PATH": "", "HF_HUB_OFFLINE": "1"})
    assert done.returncode == 0 and TURBO in done.stdout
