"""Text cache: a new shard written to another folder (--shard-dir), listed by absolute path in shards.json."""
import json
import sys
import zlib
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solstice_textcache as TC   # noqa: E402


class Enc:
    length, dim = 8, 16

    def __call__(self, ss):
        t = torch.stack([torch.randn(8, 16, generator=torch.Generator().manual_seed(zlib.crc32(s.encode()))) for s in ss])
        ln = torch.tensor([min(8, len(s.split())) for s in ss])
        t = t * (torch.arange(8)[None] < ln[:, None])[..., None]
        return t, ln, (t.sum(1) / ln.clamp(min=1)[:, None]).half()


def test_shard_dir_top_up(tmp_path, monkeypatch):
    monkeypatch.setattr(TC, "load_encoder", lambda device: Enc())
    quiet = dict(log=lambda *_: None)
    cache, other = tmp_path / "cache", tmp_path / "bigdisk"
    other.mkdir()
    first = ["", "pixel art, 32px, red apple", "pixel art, 32px, blue hat facing left"]
    with pytest.raises(AssertionError):                       # shard_dir only adds to an existing cache
        TC.ensure_cache(cache, first, "cpu", shard_dir=str(other), **quiet)
    TC.ensure_cache(cache, first, "cpu", **quiet)
    caps = first + ["pixel art, 32px, green slime"]
    TC.ensure_cache(cache, caps, "cpu", **quiet)              # local shard_001
    shuf = caps + ["pixel art, 32px, slime, green", "pixel art, 32px, hat facing left, blue"]
    info = TC.ensure_cache(cache, shuf, "cpu", shard_dir=str(other), **quiet)
    assert info["added"] == 2
    target = str((other / "cache_shard_002").resolve())
    assert json.loads((cache / "shards.json").read_text()) == [".", "shard_001", target]
    assert not (cache / "shard_002").exists() and (Path(target) / TC.TEXT_NAME / "tok.i8").exists()
    # rows read back identical to a cache built in one folder
    ref = tmp_path / "ref"
    TC.ensure_cache(ref, shuf, "cpu", **quiet)
    a, b = TC.TextCache(cache), TC.TextCache(ref)
    for s in shuf:
        ia, ib = a.strings.index(s) if isinstance(a.strings, list) else a.index[s], \
            b.strings.index(s) if isinstance(b.strings, list) else b.index[s]
        assert torch.equal(a.tok[[ia]], b.tok[[ib]]) and torch.equal(a.pool[[ia]], b.pool[[ib]])
    # a further top-up without shard_dir goes back inside the cache, with a fresh number
    TC.ensure_cache(cache, shuf + ["pixel art, 32px, iron key"], "cpu", **quiet)
    assert json.loads((cache / "shards.json").read_text())[-1] == "shard_003"
