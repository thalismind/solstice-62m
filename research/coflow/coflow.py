"""Collect each budget once, keeping velocities for offline CoFlow scoring."""

import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generate as G

OUT = Path("results")


def check_stop():
    if any(os.path.lexists(d / "STOP") for d in (Path.cwd(), *Path.cwd().parents)):
        raise SystemExit("STOP")


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


class Trace:
    def __init__(self, backend):
        self.backend = backend
        self.guided, self.self_cond, self.device = backend.guided, backend.self_cond, backend.device
        self.times, self.velocities = [], []

    def call(self, x, t, condition, guidance, sc):
        assert t > 0 and guidance == 4.0 and sc is None
        if not self.times:
            self.initial = x
            self.condition = condition
        velocity = self.backend.call(x, t, condition, guidance, sc)
        self.times.append(t)
        self.velocities.append(velocity)
        return velocity


def groups(i):
    order = [(10, 0), (20, 1), (15, None), (20, 0), (10, 1)]
    return order[i:] + order[:i]


@torch.inference_mode()
def run(weights):
    check_stop()
    OUT.mkdir(mode=0o700)
    manifest = json.loads((HERE / "inputs.json").read_text())
    assert manifest["steps"] == [10, 15, 20] and manifest["seeds"] == [101, 102, 103, 104]
    device = torch.device("cuda")
    backend = G.TorchBackend(weights, device)
    assert (backend.guided, backend.self_cond, backend.sampler, backend.steps, backend.cuda_graph, backend.engine) == (
        True,
        False,
        "euler",
        40,
        False,
        None,
    )
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    encoder = G.TextEncoder("prism-60m", device, "fp32")
    cond, uc = encoder.encode_many(manifest["prompts"])
    assert len(set(manifest["prompts"])) == 16 and all(len(c) == 16 for c in cond)
    row_counts = []
    backend.model.register_forward_pre_hook(lambda _, args: row_counts.append(len(args[0])))
    for n in (8, 16):
        x = torch.randn(n, 4, 32, 32, device=device, generator=torch.Generator(device=device).manual_seed(707))
        backend.call(x, 0.625, tuple(c[:n] for c in cond), 4.0, None)
    stamp()
    assert row_counts == [8, 16]
    print("warmup", row_counts)
    records = []
    for i, seed in enumerate(manifest["seeds"]):
        for steps, parity in groups(i):
            check_stop()
            row_counts.clear()
            tracer = Trace(backend)
            start = stamp()
            ids = list(range(16)) if parity is None else list(range(parity, 16, 2))
            idx = torch.tensor(ids, device=device)
            part = tuple(c.index_select(0, idx) for c in cond)
            y = G.sample(tracer, part, uc, steps, 4.0, seed, batch=len(ids), seeds=[seed] * len(ids))
            merged = torch.empty((16, *y.shape[1:]), device=device, dtype=y.dtype)
            merged.index_copy_(0, idx, y)
            seconds = stamp() - start
            assert row_counts == [len(ids)] * steps
            assert tracer.times == torch.linspace(1, 0, steps + 1).tolist()[:-1]
            assert torch.equal(merged[idx], y) and torch.isfinite(y).all()
            assert all(torch.equal(c[idx], v) for c, v in zip(cond, tracer.condition, strict=True))
            velocity = torch.stack(tracer.velocities)
            assert torch.isfinite(velocity).all()
            name = f"{seed}-{steps}-{ids[0]}"
            dst = OUT / (name + ".npz")
            tmp = dst.with_suffix(".tmp")
            with tmp.open("xb") as f:
                np.savez(
                    f,
                    initial=tracer.initial.cpu().numpy(),
                    x=y.cpu().numpy(),
                    velocity=velocity.cpu().numpy(),
                    rgba=np.stack([np.asarray(im) for im in G.to_images(y)]),
                )
            tmp.replace(dst)
            digest = [
                hashlib.sha256(b"".join(c[j].cpu().numpy().tobytes() for c in part)).hexdigest()
                for j in range(len(ids))
            ]
            records.append(
                dict(
                    name=name,
                    seed=seed,
                    steps=steps,
                    ids=ids,
                    times=tracer.times,
                    seconds=seconds,
                    rows=sum(row_counts),
                    condition=digest,
                )
            )
            tmp.write_text(json.dumps(records, indent=2, allow_nan=False))
            tmp.replace(OUT / "records.json")
            print(name, len(row_counts), sum(row_counts), seconds)
    assert sum(r["rows"] for r in records) == 2880 and sum(len(r["times"]) for r in records) == 300

    # The reported run reused 40-step references. Rebuild them outside the timing loop.
    for seed in manifest["seeds"]:
        check_stop()
        trace = Trace(backend)
        y = G.sample(trace, cond, uc, 40, 4.0, seed, batch=16, seeds=[seed] * 16)
        np.savez(
            OUT / f"full-{seed}.npz",
            initial=trace.initial.cpu().numpy(),
            x=y.cpu().numpy(),
            rgba=np.stack([np.asarray(im) for im in G.to_images(y)]),
        )


if __name__ == "__main__":
    assert __debug__ and torch.cuda.device_count() == 1
    run(Path(sys.argv[1]))
