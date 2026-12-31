"""tools/: the one-way copy from the model repository (on a small fake one) and the link checker. No downloads.

    python -m pytest tests/test_tools.py -q
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_links  # noqa: E402
import sync_hf as S  # noqa: E402


def git(folder, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                    "-C", str(folder), *args], check=True, capture_output=True)


def commit(folder, files):
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    git(folder, "add", "-A")
    git(folder, "commit", "-qm", "x")


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """A fake model repository, and an empty copy with this repository's tools pointed at it."""
    there, here = tmp_path / "there", tmp_path / "here"
    there.mkdir()
    git(there, "init", "-q")
    commit(there, {"README.md": "card", "run.py": "a = 1\nb = 2\nc = 3\n", "big/w.safetensors": "weights", "images/a.png": "A",
                   "docs/x.md": "[code](../run.py#L1) [card](../README.md#top) [weights](../big/w.safetensors) "
                                "[big](../big) ![a](../images/a.png) [web](https://example.com)\nnote (internal 1)\n"})
    (there / "scratch.py").write_text("not committed")
    (here / "tools").mkdir(parents=True)
    config = {"repo": "o/m", "copy": ["*.py", "docs/*.md"], "skip": ["*.safetensors"], "images": [], "local": [],
              "scrub": [[r" \(internal \d\)", ""]]}
    monkeypatch.setattr(S, "ROOT", here)
    monkeypatch.setattr(S, "TOOLS", here / "tools")
    monkeypatch.setattr(S, "LOCK", here / "tools/sync.lock.json")
    return there, here, config


def args(there, **more):
    return argparse.Namespace(source=str(there), revision="main", force=False, upstream=False, **more)


def test_pull_check_patch(repos):
    there, here, config = repos
    S.pull(args(there), config)
    assert sorted(json.loads(S.LOCK.read_text())["files"]) == ["docs/x.md", "run.py"]   # committed, listed files only
    text = (here / "docs/x.md").read_text()
    assert "](../run.py#L1)" in text and "](https://huggingface.co/o/m#top)" in text and "](https://example.com)" in text
    assert "/o/m/blob/main/big/w.safetensors)" in text and "/o/m/tree/main/big)" in text
    assert "/o/m/resolve/main/images/a.png)" in text and "internal" not in text
    offline = argparse.Namespace(source=None, upstream=False)
    S.check(offline, config)

    # an edit made here fails the check and blocks a pull until it is recorded, and then survives the next pull
    (here / "run.py").write_text("a = 1\nb = 20\nc = 3\n")
    with pytest.raises(SystemExit, match="1 files differ"):
        S.check(offline, config)
    with pytest.raises(SystemExit, match="edited here"):
        S.pull(args(there), config)
    S.patch(args(there, files=["run.py"]), config)
    S.check(offline, config)
    commit(there, {"run.py": "a = 1\nb = 2\nc = 3\nd = 4\n"})
    with pytest.raises(SystemExit, match="differ"):
        S.check(args(there), config)
    S.pull(args(there), config)
    assert (here / "run.py").read_text() == "a = 1\nb = 20\nc = 3\nd = 4\n"

    # a patch that no longer fits says so
    commit(there, {"run.py": "z = 0\n"})
    with pytest.raises(SystemExit, match="no longer applies"):
        S.pull(args(there), config)

    # a file that is gone upstream goes away here
    S.patch_file("run.py").unlink()
    (there / "run.py").unlink()
    commit(there, {"docs/x.md": "short\n"})
    S.pull(args(there), config)
    assert not (here / "run.py").exists() and (here / "docs/x.md").read_text() == "short\n"


def test_check_links(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images/a.png").write_bytes(b"1")
    (tmp_path / "b.md").write_text("# One `two`, three\n\n## Same\n\n## Same\n")
    (tmp_path / "a.md").write_text("[1](b.md#one-two-three) [2](b.md#same-1) ![3](images/a.png) `[4](no.md)`\n"
                                   "```\n[5](no.md)\n```\n[6](https://example.com)\n")
    assert check_links.problems(tmp_path)[1] == []
    (tmp_path / "a.md").write_text('[1](no.md) [2](b.md#four) <img src="images/b.png"> [4](../x.md)\n')
    (tmp_path / "images/a.png").write_bytes(b"1" * (check_links.MAX_IMAGE + 1))
    found = check_links.problems(tmp_path)[1]
    assert len(found) == 5 and "no such heading" in found[1] and "resize" in found[-1]


def test_this_repository():
    """Every relative link resolves, and no copied file was edited without recording it."""
    assert check_links.problems()[1] == []
    root = Path(check_links.ROOT)
    lock = json.loads((root / "tools/sync.lock.json").read_text())["files"]
    assert [p for p, h in lock.items() if S.sha256((root / p).read_bytes()) != h] == []
