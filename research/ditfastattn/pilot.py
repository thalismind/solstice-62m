"""Separate identical-input timing probes from actual compressed trajectories."""

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from attention import Adapter, attend, qkv

import generate as G

OUT = Path("results")


def stop():
    if any(os.path.lexists(p / "STOP") for p in (Path.cwd(), *Path.cwd().parents)):
        raise SystemExit("STOP")


def write(name, data):
    tmp = OUT / "save.tmp"
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(OUT / (name + ".json"))


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


class Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if "attention" in str(func):
            self.ops[str(func) + ":" + str(tuple(args[0].shape))] += 1
        return func(*args, **(kwargs or {}))


def profile(backend, x, c):
    args = (x, 0.5, c, 4.0, torch.zeros_like(x))
    stock = backend.call(*args)
    a = Adapter(backend.model)
    a.reset("fill")
    a.begin(0, "c")
    with Ops() as dispatch:
        check = backend.call(*args)
    assert torch.equal(stock, check) and a.counts["full"] == 38
    print("dispatch", dispatch.ops)
    modes = ["probe", "skip_sdpa", "bypass"]
    times = {k: [] for k in modes}
    for i in range(6):
        stop()
        for mode in modes:
            a.mode = mode
            a.begin(0, "c")
            start = stamp()
            y = backend.call(*args)
            elapsed = stamp() - start
            assert torch.equal(y, stock)
            if i:
                times[mode].append(elapsed)
        modes = modes[1:] + modes[:1]
    go = median(times["bypass"]) < median(times["probe"]) and any(
        ("flash" in op or "efficient" in op or "cudnn" in op) for op in dispatch.ops
    )
    print("probe", times, go)
    write("profile", dict(seconds=times, fused=dispatch.ops, proceed=go, calls=20))
    return a, go


def confirm(backend, x, c, saved):
    report = json.loads(saved.read_text())
    assert not report["proceed"]
    times = report["seconds"]
    assert median(times["bypass"]) < median(times["probe"])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        backend.call(x, 0.625, c, 4.0, None)
        stamp()
    ops = {e.key: e.count for e in trace.key_averages() if "attention" in e.key}
    print("native dispatch", ops)
    fused = sum(
        count
        for key, count in ops.items()
        if "scaled_dot_product" in key and any(k in key for k in ("flash", "efficient", "cudnn"))
    )
    go = fused >= 38
    write("confirm", dict(ops=ops, proceed=go, calls=1))
    return Adapter(backend.model), go


def diagnostic(a):
    rows, stats = [], []
    local = {}
    for (step, branch, site), (x, rope, out) in a.tape.items():

        def compare(method, approx):
            y, z = out.float().flatten(1), approx.float().flatten(1)
            err = (y - z).norm(dim=1) / y.norm(dim=1).clamp_min(1e-8)
            cos = torch.nn.functional.cosine_similarity(y, z, dim=1)
            rows.append([step, branch, site[0], site[1], method])
            stats.append(torch.stack([err.mean(), cos.mean()]))

        prev = (step - 1, branch, site)
        if branch == "u":
            compare("asc", a.tape[step, "c", site][2])
        if prev in a.tape:
            compare("ast", a.tape[prev][2])
        if x.size(1) > 64:
            m = a.modules[site[0]]
            with torch.autocast("cuda", torch.bfloat16):
                w = attend(m, qkv(m, x, rope), 64)
            if prev in a.tape:
                compare("window", w)
                compare("wa", w + local[prev])
            local[step, branch, site] = out - w
    return [r + s for r, s in zip(rows, torch.stack(stats).cpu().tolist(), strict=True)]


@torch.inference_mode()
def run(checkpoint, saved=None):
    stop()
    OUT.mkdir()
    data = json.loads((HERE / "inputs.json").read_text())
    device = torch.device("cuda")
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    backend = G.TorchBackend(checkpoint, device)
    assert backend.self_cond and not backend.guided and not backend.cuda_graph and backend.engine is None
    enc = G.TextEncoder("prism-60m", device, "fp32")
    c, u = enc.encode_many(data["prompts"])
    u = tuple(z.expand(16, *z.shape[1:]) for z in u)
    noise = lambda s: torch.randn(
        (1, 4, 32, 32), generator=torch.Generator(device=device).manual_seed(s), device=device
    ).repeat(16, 1, 1, 1)
    if saved is None:
        adapter, go = profile(backend, noise(1009), c)
    else:
        adapter, go = confirm(backend, noise(1010), c, saved)
    if not go:
        return
    orig = backend.call
    times = torch.linspace(1, 0, 9).tolist()

    def call(x, t, cond, guidance, sc):
        i = times.index(t)
        assert i < 8 and (cond is c or cond is u) and len(x) == 16 and guidance == 4.0
        branch = "c" if cond is c else "u"
        calls.append([i, branch])
        adapter.begin(i, branch)
        y = orig(x, t, cond, guidance, sc)
        assert sum(adapter.seen.values()) == 38
        return y

    backend.call = call
    modes = ["dense", "ast", "asc", "wa"]
    for seed in data["seeds"]:
        x = noise(seed)
        digest = hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
        assert data["starts"][str(seed)] == digest
        for mode in modes:
            stop()
            calls = []
            adapter.reset(mode)
            start = stamp()
            y = G._integrate(backend, x.clone(), times, "euler", c, u, 4.0)
            elapsed = stamp() - start
            assert calls == [[i, b] for i in range(8) for b in ("c" if i < 2 else "cu")]
            assert torch.isfinite(y).all() and adapter.counts["sites"] == 532
            assert adapter.counts["full"] == dict(dense=532, ast=266, asc=304, wa=434)[mode]
            assert adapter.counts["local"] == (196 if mode == "wa" else 0)
            name = f"{seed}-{mode}"
            print(name, elapsed, adapter.counts)
            np.savez(
                OUT / (name + ".npz"),
                x=y.cpu().numpy(),
                initial=x.cpu().numpy(),
                rgba=np.stack([np.asarray(im) for im in G.to_images(y)]),
            )
            write(name, dict(start=digest, seconds=elapsed, calls=calls, counts=adapter.counts))
            if mode == "dense":
                stop()
                write(f"{seed}-drift", diagnostic(adapter))
        modes.reverse()


if __name__ == "__main__":
    assert __debug__ and torch.cuda.device_count() == 1
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--confirm", type=Path, help="Profile JSON from a composite-only stop")
    args = parser.parse_args()
    run(args.checkpoint, args.confirm)
