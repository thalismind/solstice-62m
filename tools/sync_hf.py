"""Keep the shared files here the same as the model repository's on Hugging Face.

The scripts, tests, configs, prompts and docs live in the model repository (ThalisAI/solstice-62m-pixel-art) and are
copied one way, from there to here. This repository adds its own files (README, research/, tools/, CI, solstice_hub.py)
and never sends anything back.

    python tools/sync_hf.py check               # offline: were any copied files edited here?
    python tools/sync_hf.py check --upstream    # is this copy the same as the model repository's main branch?
    python tools/sync_hf.py pull                # copy the model repository's main branch here
    python tools/sync_hf.py pull --source DIR   # the same from a local clone, at its HEAD commit
    python tools/sync_hf.py patch generate.py   # record an edit made here as a patch, kept on every later pull

What changes on the way, all of it set in tools/sync.json:
  - weights, ONNX files and images that are not listed are left out;
  - links in docs/ to files that are not here point to the model repository instead;
  - "scrub" removes notes that only make sense in our own workspace;
  - tools/patches/ holds the few code changes this repository needs (finding weights on Hugging Face).

tools/sync.lock.json records the commit that was copied and a SHA-256 of every file as it was written here.
"""
import argparse
import difflib
import fnmatch
import hashlib
import json
import os
import posixpath
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
LOCK = TOOLS / "sync.lock.json"
LINK = re.compile(r'(\]\(|(?:src|href)=")([^)"\s]+)')
IMAGES = (".png", ".gif", ".svg", ".webp", ".jpg")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def matches(path, patterns):
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


# --- the model repository ---------------------------------------------------------------------------
class Hub:
    """The public repository, one file at a time through the Hugging Face cache."""

    def __init__(self, repo, revision):
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, revision=revision)
        self.repo, self.revision, self.files = repo, info.sha, sorted(s.rfilename for s in info.siblings)

    def read(self, path):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(self.repo, path, revision=self.revision)).read_bytes()


class Clone:
    """A local clone at one commit. Only committed files are read, so notes and backups lying in it never leak."""

    def __init__(self, folder, revision="HEAD"):
        self.folder = str(folder)
        self.revision = self.git("rev-parse", revision).decode().strip()
        self.files = sorted(self.git("ls-tree", "-r", "-z", "--name-only", self.revision).decode().split("\0")[:-1])

    def git(self, *args, data=None):
        return subprocess.run(["git", "-C", self.folder, *args], input=data, stdout=subprocess.PIPE, check=True).stdout

    def read(self, path):
        data = self.git("show", f"{self.revision}:{path}")
        if data.startswith(b"version https://git-lfs.github.com/spec/"):
            data = self.git("lfs", "smudge", data=data)
        return data


# --- what a file looks like here --------------------------------------------------------------------
def relink(text, path, here, upstream, repo):
    """Links to files that are not in this repository -> the same file in the model repository."""
    folders = {posixpath.dirname(f) for f in here}

    def link(match):
        target, _, anchor = match[2].partition("#")
        if not target or re.match(r"[a-z][a-z0-9+.-]*:", target):
            return match[0]
        full = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
        if full in here or full in folders:
            return match[0]
        anchor = f"#{anchor}" if anchor else ""
        if full == "README.md":
            return f"{match[1]}https://huggingface.co/{repo}{anchor}"
        if full in upstream:
            kind = "resolve" if full.endswith(IMAGES) else "blob"
        elif any(f.startswith(full + "/") for f in upstream):
            kind = "tree"
        else:
            raise SystemExit(f"{path}: broken link {match[2]}")
        return f"{match[1]}https://huggingface.co/{repo}/{kind}/main/{full}{anchor}"
    return LINK.sub(link, text)


def patch_file(path):
    return TOOLS / "patches" / (path.replace("/", "__") + ".patch")


def apply_patch(text, path):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        # outside any repository, so git apply edits the plain file
        done = subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch_file(path))], cwd=tmp,
                              capture_output=True, text=True, env={**os.environ, "GIT_CEILING_DIRECTORIES": tmp})
        if done.returncode:
            raise SystemExit(f"{patch_file(path).name} no longer applies to {path}: {done.stderr.strip()}\n"
                             "Make the edit by hand, then record it with: python tools/sync_hf.py patch " + path)
        return file.read_text()


def build(source, config, patched=True):
    """{path: bytes} of every copied file as it belongs here."""
    names = [f for f in source.files if matches(f, config["copy"]) and not matches(f, config["skip"])]
    names += [f for f in config["images"] if f in source.files]
    gone = [f for f in config["images"] if f not in source.files]
    if gone:
        raise SystemExit(f"tools/sync.json lists images the model repository does not have: {', '.join(gone)}")
    here, upstream = set(names) | set(config["local"]), set(source.files)
    out = {}
    for path in sorted(names):
        data = source.read(path)
        if not path.endswith((".png", ".gif")):
            text = data.decode("utf-8")
            for pattern, replacement in config["scrub"]:
                text = re.sub(pattern, replacement, text)
            if path.endswith(".md"):
                text = relink(text, path, here, upstream, config["repo"])
            if patched and patch_file(path).exists():
                text = apply_patch(text, path)
            data = text.encode("utf-8")
        out[path] = data
    return out


# --- commands ---------------------------------------------------------------------------------------
def open_source(args, config, revision):
    return Clone(args.source) if args.source else Hub(config["repo"], revision)


def pull(args, config):
    source = open_source(args, config, args.revision)
    files = build(source, config)
    old = json.loads(LOCK.read_text())["files"] if LOCK.exists() else {}
    edited = [p for p, h in old.items() if (ROOT / p).is_file() and sha256((ROOT / p).read_bytes()) != h]
    if edited and not args.force:
        raise SystemExit(f"edited here since the last pull: {', '.join(edited)}\nRecord each edit with `patch`, or "
                         "pass --force to overwrite them")
    for path in set(old) - set(files):
        (ROOT / path).unlink(missing_ok=True)
        print("removed", path)
    for path, data in files.items():
        file = ROOT / path
        if not file.is_file() or file.read_bytes() != data:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
            print("wrote", path)
    LOCK.write_text(json.dumps({"repo": config["repo"], "revision": source.revision,
                                "files": {p: sha256(d) for p, d in files.items()}}, indent=1) + "\n")
    print(f"{len(files)} files at {source.revision[:7]}")


def check(args, config):
    lock = json.loads(LOCK.read_text())
    if args.upstream or args.source:
        source = open_source(args, config, "main")
        want = {p: sha256(d) for p, d in build(source, config).items()}
        what = f"the model repository at {source.revision[:7]}"
    else:
        want, what = lock["files"], f"the copy made at {lock['revision'][:7]}"
    problems = [f"missing    {p}" for p in want if not (ROOT / p).is_file()]
    problems += [f"different  {p}" for p, h in want.items()
                 if (ROOT / p).is_file() and sha256((ROOT / p).read_bytes()) != h]
    problems += [f"gone there {p}" for p in lock["files"] if p not in want]
    if problems:
        print("\n".join(sorted(problems)))
        raise SystemExit(f"{len(problems)} files differ from {what}. Copied files are edited in the model repository, "
                         "then pulled; see CONTRIBUTING.md")
    print(f"{len(want)} files match {what}")


def patch(args, config):
    lock = json.loads(LOCK.read_text())
    source = open_source(args, config, lock["revision"])
    clean = build(source, config, patched=False)
    for path in args.files:
        if path not in clean:
            raise SystemExit(f"{path} is not a copied file")
        new = (ROOT / path).read_bytes()
        diff = "".join(difflib.unified_diff(clean[path].decode().splitlines(True), new.decode().splitlines(True),
                                            f"a/{path}", f"b/{path}"))
        if diff:
            patch_file(path).parent.mkdir(exist_ok=True)
            patch_file(path).write_text(diff)
        else:
            patch_file(path).unlink(missing_ok=True)
        lock["files"][path] = sha256(new)
        print(f"{path}: {'patch recorded' if diff else 'no change from upstream'}")
    LOCK.write_text(json.dumps(lock, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("check", "pull", "patch"):
        q = sub.add_parser(name)
        q.add_argument("--source", help="a local clone of the model repository (default: download from Hugging Face)")
        if name == "check":
            q.add_argument("--upstream", action="store_true", help="compare with the model repository's main branch now")
        elif name == "pull":
            q.add_argument("--revision", default="main")
            q.add_argument("--force", action="store_true", help="overwrite copied files that were edited here")
        else:
            q.add_argument("files", nargs="+")
    args = p.parse_args()
    config = json.loads((TOOLS / "sync.json").read_text())
    {"check": check, "pull": pull, "patch": patch}[args.command](args, config)


if __name__ == "__main__":
    sys.exit(main())
