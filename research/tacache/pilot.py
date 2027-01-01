"""Replay the TACache comparison with the public Guidance 40 model on CUDA."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generate as G
import solstice_hub
from trajectory import Trace, indicators, schedule
from tacache_results import PROMPTS, ARMS, SEEDS

TIMES = torch.linspace(1, 0, 41).tolist()[:-1]
CALIBRATION = (HERE / "calibration.txt").read_text().splitlines()


class Recorder:
    """Record the implied clean endpoint at each full Euler evaluation."""

    def __init__(self, model):
        self.model = model
        self.device, self.guided, self.self_cond = model.device, model.guided, model.self_cond
        self.endpoints = []

    def call(self, x, t, condition, guidance, sc):
        assert t == TIMES[len(self.endpoints)]
        if not self.endpoints:
            self.initial = x.clone()
        v = self.model.call(x, t, condition, guidance, sc)
        self.endpoints.append(x - t * v)
        return v


def recover(initial, endpoints, final):
    """Reconstruct in float64 from float32 endpoints, as for the saved traces."""
    x = initial.astype(np.float64)
    velocities = []
    for a, b, e in zip(TIMES, TIMES[1:] + [0], endpoints, strict=True):
        v = (x - e) / a
        velocities.append(v)
        x = x + (b - a) * v
    assert np.allclose(x, final, atol=1e-7)
    return indicators(np.stack(velocities), TIMES)


def make_table(k, d):
    assert k.shape == d.shape == (39, 64) and np.isfinite(k).all() and np.isfinite(d).all()
    kdt = ((k.mean(1) + k.std(1)) * -np.diff(TIMES)).tolist()
    turns = (d.mean(1) + d.std(1)).tolist()
    return dict(times=TIMES, kdt=kdt, d=turns, anchors=schedule(kdt, turns))


def calibrate(model, encoder, out):
    cond, uc = encoder.encode_many(CALIBRATION)
    packs = []
    for seed in (42, 43):
        for start in (0, 16):
            rec = Recorder(model)
            group = tuple(c[start : start + 16] for c in cond)
            final = G.sample(rec, group, uc, 40, 4.0, seed, batch=16, seeds=[seed] * 16)
            packs.append(
                recover(rec.initial.cpu().numpy(), torch.stack(rec.endpoints).cpu().numpy(), final.cpu().numpy())
            )
    k, d = (np.concatenate(parts, axis=1) for parts in zip(*packs))
    np.savez(out / "indicators.npz", k=k, d=d)
    return make_table(k, d)


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def run(out, recalibrate):
    from tacache_results import measure, report

    out.mkdir(parents=True)
    device = torch.device("cuda")
    path = solstice_hub.checkpoint("pytorch/d62-1224/guidance-40-step.safetensors")
    model = G.make_backend(path, device, engine="torch")
    assert (model.guided, model.self_cond, model.sampler, model.steps, model.engine, model.cuda_graph) == (
        True,
        False,
        "euler",
        40,
        None,
        False,
    )
    encoder = G.TextEncoder("prism-60m", device, "fp32")
    table = calibrate(model, encoder, out) if recalibrate else json.loads((HERE / "table.json").read_text())
    (out / "table.json").write_text(json.dumps(table, indent=2, allow_nan=False))
    n = len(table["anchors"])
    cond, uc = encoder.encode_many(PROMPTS)
    x = torch.zeros((16, 4, 32, 32), device=device)
    for t in TIMES[:2]:
        model.call(x, t, cond, 4.0, None)
        stamp()
    records, arrays = [], {}
    for i, seed in enumerate(SEEDS):
        initial = None
        for arm in ARMS[i:] + ARMS[:i]:
            steps = n if arm == "short" else 40
            trace = Trace(model, steps, table, arm)
            start = stamp()
            y = G.sample(trace, cond, uc, steps, 4.0, seed, batch=16, seeds=[seed] * 16)
            elapsed = stamp() - start
            assert trace.calls == sorted(trace.real) and trace.i == steps and torch.isfinite(y).all()
            if initial is None:
                initial = trace.initial
            assert torch.equal(trace.initial, initial)
            arrays[arm, seed] = y.cpu().numpy(), np.stack(G.to_images(y))
            records.append(dict(arm=arm, seed=seed, seconds=elapsed, indices=trace.calls))
    (out / "calls.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    measure(out, arrays)
    report(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for measurements and sheet")
    parser.add_argument("--recalibrate", action="store_true", help="Rebuild the schedule from four dense packs")
    args = parser.parse_args()
    run(args.out, args.recalibrate)
