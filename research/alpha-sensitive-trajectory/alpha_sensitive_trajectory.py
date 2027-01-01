"""Redraw the alpha-sensitive schedule and its four controls on Guidance 40."""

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
from research.tacache.trajectory import Trace
from calibrate import select
from review import BASELINE, PROMPTS, SEEDS, measure_draws, read, report

TIMES = torch.linspace(1, 0, 41).tolist()[:-1]
CALIBRATION = (BASELINE / "calibration.txt").read_text().splitlines()


class Recorder:
    """Collect unclipped implied endpoints along one full trajectory."""

    def __init__(self, model):
        self.model = model
        self.device, self.guided, self.self_cond = model.device, model.guided, model.self_cond
        self.endpoints = []

    def call(self, x, t, condition, guidance, sc):
        assert t == TIMES[len(self.endpoints)]
        if not self.endpoints:
            self.initial = x.clone()
        velocity = self.model.call(x, t, condition, guidance, sc)
        self.endpoints.append(x - t * velocity)
        return velocity


def dense_packs(model, encoder):
    cond, uc = encoder.encode_many(CALIBRATION)
    for seed in (42, 43):
        for start in (0, 16):
            recorder = Recorder(model)
            group = tuple(c[start : start + 16] for c in cond)
            final = G.sample(recorder, group, uc, 40, 4.0, seed, batch=16, seeds=[seed] * 16)
            yield dict(
                initial=recorder.initial.cpu().numpy(),
                endpoints=torch.stack(recorder.endpoints).cpu().numpy(),
                final=final.cpu().numpy(),
            )


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


def draw(model, cond, uc, seed, arm, table):
    steps = 11 if arm == "short" else 40
    trace = Trace(model, steps, table, "ta" if arm == "alpha" else arm)
    start = stamp()
    y = G.sample(trace, cond, uc, steps, 4.0, seed, batch=16, seeds=[seed] * 16)
    seconds = stamp() - start
    assert trace.calls == sorted(trace.real) and trace.i == steps and torch.isfinite(y).all()
    record = dict(arm=arm, seed=seed, indices=trace.calls, rows=len(y) * len(trace.calls), seconds=seconds)
    return trace.initial, (y.cpu().numpy().astype(float), np.stack(G.to_images(y))), record


@torch.inference_mode()
def run(out, recalibrate):
    out.mkdir(parents=True)
    device = torch.device("cuda")
    path = Path(solstice_hub.DEFAULT_CHECKPOINT).with_name("guidance-40-step.safetensors")
    model = G.make_backend(solstice_hub.checkpoint(path), device, engine="torch")
    assert (model.guided, model.self_cond, model.sampler, model.steps, model.engine, model.cuda_graph) == (
        True,
        False,
        "euler",
        40,
        None,
        False,
    )
    encoder = G.TextEncoder("prism-60m", device, "fp32")
    if recalibrate:
        base, table, search = select(dense_packs(model, encoder), TIMES)
    else:
        base, table, search = read(BASELINE / "table.json"), read(HERE / "table.json"), read(HERE / "search.json")
    for name, obj in [("standard", base), ("table", table), ("search", search)]:
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))

    data, noise, records = {}, {}, []
    cond, uc = encoder.encode_many(PROMPTS)
    # The original controls rotated within seed; the new schedule ran separately.
    for arms in [("full", "ta", "reuse", "short"), ("alpha",)]:
        x = torch.zeros((16, 4, 32, 32), device=device)
        for t in TIMES[:2]:
            model.call(x, t, cond, 4.0, None)
            stamp()
        for i, seed in enumerate(SEEDS):
            for arm in arms[i:] + arms[:i]:
                init, data[arm, seed], record = draw(model, cond, uc, seed, arm, table if arm == "alpha" else base)
                assert torch.equal(init, noise.setdefault(seed, init)) and (init == init[0]).all()
                records.append(record)
    (out / "calls.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    measure_draws(data, out)
    report(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for results and sheets")
    parser.add_argument("--recalibrate", action="store_true", help="Fit both schedules from four dense packs first")
    run(**vars(parser.parse_args()))
