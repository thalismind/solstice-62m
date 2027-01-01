"""Find Solstice weights: a local file first, then the model repository on Hugging Face.

Used by the scripts here and in the code repository (https://github.com/thalismind/solstice-62m), which has no weights.
A checkpoint is named the way the model card names it, by its path in the model repository:

    pytorch/d62-1224/student-20-step.safetensors
    onnx/d62-1224/student-20-step/fp32.onnx

checkpoint() returns a file that exists as given (your own checkpoint, or weights you downloaded), then the same path
next to this script, and otherwise downloads that one file into the Hugging Face cache. The small pointer files that a
git clone without git-lfs leaves in place of the weights count as missing. Downloads are pinned to
REVISION, so the same code always runs the same weights. HF_HUB_OFFLINE=1 uses the cache only.
"""
import argparse
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).absolute().parent
REPO = "ThalisAI/solstice-62m-pixel-art"
REVISION = "b9dc7667e1dbc1b17d115fed02fcd14d31e9f9f0"
DEFAULT_CHECKPOINT = "pytorch/d62-1224/student-20-step.safetensors"   # Solstice 62M 1.0, Turbo 20-step
FOLDERS = ("pytorch", "onnx")   # the weight folders of the model repository
LFS_POINTER = b"version https://git-lfs"


def hub_path(name):
    """`name` as a path in the model repository, or None when it does not name one of its weight folders."""
    path = PurePosixPath(Path(name).as_posix())
    parts = [p for p in path.parts if p != "."]
    if path.is_absolute() or ".." in parts or len(parts) < 2 or parts[0] not in FOLDERS:
        return None
    return "/".join(parts)


def is_weights(path):
    """True for a real file, False for a missing one and for a git-lfs pointer."""
    if not Path(path).is_file():
        return False
    with open(path, "rb") as f:
        return not f.read(len(LFS_POINTER)).startswith(LFS_POINTER)


def checkpoint(name=None):
    """The local file for a checkpoint (default: DEFAULT_CHECKPOINT), downloaded on first use. A name outside the
    model repository's weight folders comes back unchanged, so a wrong path fails where the file is opened."""
    name = DEFAULT_CHECKPOINT if name is None else name
    if is_weights(name):
        return Path(name)
    path = hub_path(name)
    if path is None:
        return Path(name)
    if is_weights(ROOT / path):
        return ROOT / path
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(REPO, path, revision=REVISION))
    except Exception as e:   # noqa: BLE001 - offline, a mistyped name, no disk space: one message for all of them
        raise FileNotFoundError(f"{name} is not on this computer and could not be downloaded from {REPO} "
                                f"({type(e).__name__}: {str(e).strip().splitlines()[0]})") from e


def checkpoint_arg(name):
    """checkpoint() as an argparse type: a failed download is an ordinary command-line error."""
    try:
        return checkpoint(name)
    except FileNotFoundError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def folder(name, patterns):
    """A local folder of weights (e.g. pytorch/d62-1224). When it is not here, the files in it that match one of
    `patterns` (relative to the folder, e.g. "student-20-step.safetensors" or "*.safetensors") are downloaded."""
    path = hub_path(name)
    if Path(name).is_dir() or path is None:
        return Path(name)
    if (ROOT / path).is_dir():
        return ROOT / path
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=[f"{path}/{p}" for p in patterns],
                                  ignore_patterns=[f"{path}/*/*.safetensors"]))
    if not (root / path).is_dir():
        raise FileNotFoundError(f"{name} is not on this computer and is not a folder of {REPO}")
    return root / path
