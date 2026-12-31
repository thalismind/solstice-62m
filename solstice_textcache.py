"""The text cache: the frozen T5Gemma-2b encoder's outputs for every caption string, stored once and read by the
trainers, which never keep the encoder loaded while training.

    import solstice_textcache as TC
    info = TC.ensure_cache("cache/my-set", strings, device)   # builds it, or adds only what is missing
    text = TC.TextCache("cache/my-set", device)
    tokens, mask, pool = text.get(text.ids(["pixel art, 32px, red potion bottle"]))

Layout. A cache folder holds strings.json (row k is string k; row 0 is "", the unconditional prompt) and one or
more shards. A shard is a folder with t5gemma-2b/{tok.i8, scale.f16, pool.f16, len.i16, meta.json}: int8 token
states [U, 64, 2304] with one fp16 scale per token (state = int8 x scale), the masked-mean pooled vector in fp16 and
the token count. The first shard is the cache folder itself; ensure_cache() adds shard_001, shard_002 ... for new
strings and lists them in shards.json, so nothing is ever re-encoded. About 152 KB per string on disk.
"""
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

TEXT_NAME = "t5gemma-2b"
ENCODER_REPO = "google/t5gemma-2b-2b-ul2"
TOKENS, DIM = 64, 2304
BYTES_PER_STRING = TOKENS * DIM + 2 * TOKENS + 2 * DIM + 2
MEASURED_STRINGS_PER_SECOND = 110   # RTX PRO 5000 Blackwell, bf16, batch 256, beside a training run


def cache_shards(folder):
    """The shard folders of a cache, in row order. Entries of shards.json are relative to the cache folder
    (absolute paths are used as they are); a cache without shards.json is one shard."""
    f = Path(folder) / "shards.json"
    if not f.exists():
        return [str(folder)]
    return [s if os.path.isabs(s) else str(Path(folder) / s) for s in json.loads(f.read_text())]


_READERS = None   # thread pool for parallel row reads, made on first use


def _readers():
    global _READERS
    if _READERS is None:
        from concurrent.futures import ThreadPoolExecutor
        _READERS = ThreadPoolExecutor(int(os.environ.get("SOLSTICE_CACHE_READERS", "16")), thread_name_prefix="cache-read")
    return _READERS


class _Rows:
    """Rows of one cache array over one or more shard files; rows[ids] returns a torch tensor of those rows.
    Memory-mapped (the data stays in the page cache), or read into RAM with mmap=False. Memory-mapped rows are read
    with parallel pread calls (a cache larger than RAM is partly on disk; one row at a time was ~100 ms per batch of
    256, parallel reads ~12 ms), straight into the output buffer, which can be pinned for an async copy to the GPU.
    The bytes are the same as indexing the memmap."""

    def __init__(self, shards, fn, dtype, counts, tail, mmap=True):
        self.maps = [np.memmap(Path(sh) / TEXT_NAME / fn, dtype, "r", shape=(int(n),) + tuple(tail))
                     for sh, n in zip(shards, counts)]
        self.fds = None
        if not mmap:
            self.maps = [np.array(m) for m in self.maps]
        else:
            self.fds = [os.open(m.filename, os.O_RDONLY) for m in self.maps]
        self.starts = np.concatenate([[0], np.cumsum([int(n) for n in counts])])
        self.shape = (int(self.starts[-1]),) + tuple(tail)
        self.dtype = np.dtype(dtype)
        self.row_bytes = int(np.prod(tail, dtype=np.int64)) * self.dtype.itemsize if tail else self.dtype.itemsize

    def _pread(self, idx, flat, lo, hi):
        rb, starts, fds = self.row_bytes, self.starts, self.fds
        sh = np.searchsorted(starts, idx[lo:hi], side="right") - 1
        for j, (r, k) in enumerate(zip(idx[lo:hi].tolist(), sh.tolist()), lo):
            got = os.preadv(fds[k], [memoryview(flat[j])], (r - int(starts[k])) * rb)
            if got != rb:
                raise IOError(f"text cache: short read ({got} of {rb} bytes) at row {r}")

    def __getitem__(self, ids, pin=False):
        idx = np.asarray(ids.cpu() if torch.is_tensor(ids) else ids, np.int64).reshape(-1)
        if self.fds is not None and len(idx) >= 8:
            out = torch.empty((len(idx),) + self.shape[1:], dtype=torch.from_numpy(np.empty(0, self.dtype)).dtype,
                              pin_memory=pin)
            flat = out.numpy().reshape(len(idx), -1).view(np.uint8)
            n = len(idx)
            k = min(n, 2 * _readers()._max_workers)
            cuts = [n * i // k for i in range(k + 1)]
            for f in [_readers().submit(self._pread, idx, flat, cuts[i], cuts[i + 1]) for i in range(k)]:
                f.result()
            return out
        if len(self.maps) == 1:
            out = self.maps[0][idx]
        else:
            sh = np.searchsorted(self.starts, idx, side="right") - 1
            out = np.empty((len(idx),) + self.shape[1:], self.maps[0].dtype)
            for k in np.unique(sh):
                sel = sh == k
                out[sel] = self.maps[k][idx[sel] - self.starts[k]]
        t = torch.from_numpy(np.ascontiguousarray(out))
        return t.pin_memory() if pin else t


class MissingStrings(SystemExit):
    """Strings a run needs that are not in the cache."""


class TextCache:
    """A cache opened for reading. ids() maps strings to rows strictly (a missing string is an error, never a
    fallback); get(ids) returns (tokens [B, L, D] float, mask [B, L] bool, pool [B, D] float) on the device."""

    def __init__(self, folder, device="cpu", mmap=True):
        shards = cache_shards(folder)
        metas = [json.loads((Path(sh) / TEXT_NAME / "meta.json").read_text()) for sh in shards]
        counts = [m["shape"][0] for m in metas]
        L, D = metas[0]["shape"][1:]
        assert all(m["shape"][1:] == [L, D] and m.get("int8", False) for m in metas), "shards disagree on shape, or are not int8"
        self.strings = json.loads((Path(folder) / "strings.json").read_text())
        assert len(self.strings) == sum(counts), f"{folder}: strings.json has {len(self.strings)} strings, shards hold {sum(counts)} rows"
        assert self.strings[0] == "", "row 0 of the cache must be the empty string"
        self.where = {s: i for i, s in enumerate(self.strings)}
        self.L, self.D, self.device = L, D, device
        self.tok = _Rows(shards, "tok.i8", np.int8, counts, (L, D), mmap)
        self.scale = _Rows(shards, "scale.f16", np.float16, counts, (L,), mmap)
        self.pool = _Rows(shards, "pool.f16", np.float16, counts, (D,), mmap)
        self.len = _Rows(shards, "len.i16", np.int16, counts, (), False)

    def ids(self, strings, template=""):
        """Row ids of `strings`, each prefixed by its template (one string or one per entry); "" is never prefixed."""
        if isinstance(template, str):
            template = [template] * len(strings)
        want = [(t + s) if s else s for s, t in zip(strings, template)]
        miss = list(dict.fromkeys(w for w in want if w not in self.where))
        if miss:
            raise MissingStrings(f"{len(miss)} caption strings are not in the text cache ({len(self.where)} strings), e.g. "
                                 f"{miss[:3]}: let the trainer add them, or run build_text_cache.py")
        return torch.tensor([self.where[w] for w in want], dtype=torch.long)

    def host(self, ids):
        """The cache rows of `ids` on the cpu (pinned when the cache serves a CUDA device): (int8 tokens, fp16 token
        scales, fp16 pool, int16 lengths). Safe to call from a background thread; to_device() finishes them."""
        ids_c = ids.cpu()
        pin = torch.device(self.device).type == "cuda"
        return (self.tok.__getitem__(ids_c, pin), self.scale.__getitem__(ids_c, pin),
                self.pool.__getitem__(ids_c, pin), self.len.__getitem__(ids_c, pin))

    def to_device(self, h):
        """host() rows -> (tokens [B, L, D] float, mask [B, L] bool, pool [B, D] float) on the device."""
        tok8, scale, pool, ln = h
        tok = tok8.to(self.device, non_blocking=True).float()
        tok = tok * scale.to(self.device, non_blocking=True).float()[..., None]
        pool = pool.to(self.device, non_blocking=True).float()
        mask = torch.arange(self.L, device=self.device)[None] < ln.to(self.device, non_blocking=True).long()[:, None]
        return tok, mask, pool

    def get(self, ids):
        return self.to_device(self.host(ids))


# --- building -----------------------------------------------------------------------------------------
class Encoder:
    """The frozen T5Gemma-2b encoder: strings -> (token states [n, 64, 2304] fp32 with padding zeroed, token
    counts [n], pooled vector [n, 2304] fp16), on the cpu. bf16 on CUDA (5.5 GB peak), fp32 elsewhere."""

    def __init__(self, device, repo=ENCODER_REPO):
        from transformers import AutoTokenizer, T5GemmaEncoderModel
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.tok.padding_side = "right"
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = T5GemmaEncoderModel.from_pretrained(repo, dtype=dtype, is_encoder_decoder=False)
        self.model = self.model.to(self.device).eval().requires_grad_(False)
        self.length, self.dim = TOKENS, self.model.config.encoder.hidden_size

    @torch.no_grad()
    def __call__(self, strings):
        enc = self.tok(strings, padding="max_length", max_length=self.length, truncation=True, return_tensors="pt").to(self.device)
        valid = enc.attention_mask.bool()[..., None]
        # where(), not *: an empty prompt has no valid positions and its states may be NaN
        h = torch.where(valid, self.model(**enc).last_hidden_state.float(), 0.0)
        length = enc.attention_mask.sum(1)
        pool = h.sum(1) / length.clamp(min=1)[:, None]
        return h.cpu(), length.cpu(), pool.half().cpu()


def load_encoder(device):
    """The encoder used to fill a cache (a callable with .length and .dim). Tests replace this."""
    return Encoder(device)


def quantize(tokens):
    """fp32 token states [n, L, D] -> (int8 [n, L, D], fp16 scale [n, L]): one scale per token, absmax / 127."""
    tf = tokens.float()
    sc = (tf.abs().amax(-1) / 127).clamp(min=1e-8)
    return torch.round(tf / sc[..., None]).clamp(-127, 127).to(torch.int8), sc.half()


def write_shard(folder, strings, encoder, batch=256, log=print):
    """Encode `strings` into one shard folder (its own strings.json + t5gemma-2b/)."""
    folder = Path(folder)
    sub = folder / TEXT_NAME
    sub.mkdir(parents=True, exist_ok=True)
    u, L, D = len(strings), encoder.length, encoder.dim
    ftok = np.memmap(sub / "tok.i8", np.int8, "w+", shape=(u, L, D))
    fscale = np.memmap(sub / "scale.f16", np.float16, "w+", shape=(u, L))
    fpool = np.memmap(sub / "pool.f16", np.float16, "w+", shape=(u, D))
    flen = np.zeros(u, np.int16)
    t0 = last = time.time()
    for s in range(0, u, batch):
        t, ln, p = encoder(strings[s:s + batch])
        q, sc = quantize(t)
        ftok[s:s + len(t)] = q.numpy()
        fscale[s:s + len(t)] = sc.numpy()
        fpool[s:s + len(t)] = p.numpy()
        flen[s:s + len(t)] = ln.numpy()
        if time.time() - last > 30:
            last = time.time()
            done = s + len(t)
            log(f"  text cache: {done} of {u} strings, {(u - done) / (done / (last - t0)) / 60:.1f} min left")
    ftok.flush(); fscale.flush(); fpool.flush()
    del ftok, fscale, fpool
    flen.tofile(sub / "len.i16")
    at_limit = int((flen >= L).sum())
    (sub / "meta.json").write_text(json.dumps({"name": TEXT_NAME, "repo": ENCODER_REPO, "kind": "t5gemma",
                                               "shape": [u, L, D], "at_limit": at_limit, "int8": True}))
    _replace(folder / "strings.json", json.dumps(strings))   # written last: a stopped build is rebuilt
    return at_limit


def _replace(path, text):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def missing_strings(folder, strings):
    """The strings of `strings` (in order, once each) that the cache at `folder` lacks; all of them if there is none."""
    f = Path(folder) / "strings.json"
    have = set(json.loads(f.read_text())) if f.exists() else set()
    return [s for s in dict.fromkeys(strings) if s not in have]


def ensure_cache(folder, strings, device="cuda", batch=256, build=True, log=print, shard_dir=""):
    """Make sure every string of `strings` is in the cache at `folder`.

    No cache there: build it (one shard; "" becomes row 0). A cache with strings missing: encode only those into a
    new shard_NNN and append it. Nothing missing: no encoder is loaded. The encoder is unloaded and its memory freed
    before this returns. With build=False a missing string is an error instead (MissingStrings).
    shard_dir: write a NEW shard under this folder instead of inside the cache (e.g. a bigger disk); shards.json then
    lists it by absolute path, which cache_shards() already reads. The cache itself must already exist.
    Returns {"strings", "added", "seconds", "at_limit", "created"}."""
    folder = Path(folder)
    exists = (folder / "strings.json").exists()
    have = json.loads((folder / "strings.json").read_text()) if exists else []
    new = missing_strings(folder, strings)
    if not exists:
        new = [""] + [s for s in new if s != ""]
    assert exists or not shard_dir, "shard_dir only adds to an existing cache"
    info = {"strings": len(have) + len(new), "added": len(new), "seconds": 0.0, "at_limit": 0, "created": not exists}
    if not new:
        return info
    if not build:
        raise MissingStrings(f"{len(new)} caption strings are not in the text cache {folder} ({len(have)} strings), "
                             f"e.g. {new[:3]}: run without --no-cache-build to add them")
    log(f"text cache {folder}: {'building' if not exists else 'adding'} {len(new)} strings "
        f"(about {len(new) * BYTES_PER_STRING / 2**30:.1f} GB on disk)")
    t0 = time.time()
    encoder = load_encoder(device)
    try:
        if not exists:
            info["at_limit"] = write_shard(folder, new, encoder, batch, log)
        else:
            shards = json.loads((folder / "shards.json").read_text()) if (folder / "shards.json").exists() else ["."]
            k = 1
            while (folder / f"shard_{k:03d}").exists() or f"shard_{k:03d}" in shards or any(
                    str(x).endswith(f"{folder.name}_shard_{k:03d}") for x in shards):
                k += 1
            if shard_dir:
                target = (Path(shard_dir) / f"{folder.name}_shard_{k:03d}").resolve()
                assert not target.exists(), f"{target} already exists"
                name = str(target)
            else:
                target, name = folder / f"shard_{k:03d}", f"shard_{k:03d}"
            info["at_limit"] = write_shard(target, new, encoder, batch, log)
            # the shard is complete before the lists name it, so a stopped build leaves the cache as it was
            _replace(folder / "shards.json", json.dumps(shards + [name]))
            _replace(folder / "strings.json", json.dumps(have + new))
    finally:
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    info["seconds"] = time.time() - t0
    if info["at_limit"]:
        log(f"  note: {info['at_limit']} strings fill every token position and may be cut short")
    log(f"text cache: {info['strings']} strings, {info['added']} added in {info['seconds'] / 60:.1f} min; encoder unloaded")
    return info
