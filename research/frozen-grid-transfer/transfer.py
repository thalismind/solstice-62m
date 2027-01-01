"""Fit eight Euler intervals on Regular and test the frozen grid on Turbo 8."""

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import torch

PAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PAGE.parents[1]))
# Use the public free-grid adapter, not the built-in Regular sampling profiles.
F = import_module("research.optimized-timestep-placement.fit_timesteps")
G = F.G
DEV = json.loads((PAGE / "development.json").read_text())
SHIFTS = (0.8, 0.95, 1.05, 1.25)
LABELS = ("uniform", "fitted", "shifted")


def fit(score):
    return F.fit_grid(score, 8, "euler", False, 4.0, SHIFTS, 2)


def improves(scores):
    return scores["fitted"] < min(scores["uniform"], scores["shifted"])


def subset(pack):
    return slice(16 * pack, 16 * (pack + 1))


def mse(x, target, pack):
    s = subset(pack)
    return float(np.square(x[s].astype(float) - target[s]).mean())


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, indent=2)


def bound_grid(folder, model, label, digest):
    """Keep the two checkpoint identities separate even when the times are identical."""
    record = json.loads((folder / f"{model}-{label}.json").read_text())
    if (record["format"], record["steps"], record["sampler"], record["guidance"], record["checkpoint_sha256"]) != (
        "solstice-timesteps-v1",
        8,
        "euler",
        4.0,
        digest,
    ):
        raise ValueError("wrong checkpoint or sampling settings")
    if model == "turbo":
        parent = (folder / f"regular-{label}.json").read_bytes()
        if (
            record["parent_sha256"] != hashlib.sha256(parent).hexdigest()
            or record["timesteps"] != json.loads(parent)["timesteps"]
        ):
            raise ValueError("wrong parent grid")
    return F.validate_timesteps(record["timesteps"], 8, "euler", model == "turbo", 4.0)


class Audit:
    def __init__(self, backend, groups):
        self.backend, self.groups = backend, groups
        self.trace = []

    def __getattr__(self, key):
        return getattr(self.backend, key)

    def call(self, x, t, group, guidance, sc):
        assert len(x) == 32 and guidance == 4 and t > 0
        if not self.trace:
            assert torch.equal(x, x[:1].expand_as(x)) and sc is None
            self.noise = hashlib.sha256(x[0].cpu().numpy().tobytes()).hexdigest()
        self.trace.append([t, "C" if group[0].data_ptr() == self.groups[0][0].data_ptr() else "U"])
        return self.backend.call(x, t, group, guidance, sc)


def solve(backend, groups, pack, grid=None):
    audit = Audit(backend, groups)
    seed = DEV["seeds"][pack]
    steps, sampler = (30, "heun") if grid is None else (8, "euler")
    raw = (
        F.sample(
            audit,
            *groups,
            steps=steps,
            guidance=4.0,
            seed=seed,
            sampler=sampler,
            batch=32,
            seeds=[seed] * 32,
            timesteps=grid,
        )
        .cpu()
        .numpy()
    )
    if grid is None:
        assert len(audit.trace) == 103
    else:
        expected = [[t, b] for t in grid[:-1] for b in ("C" if backend.guided or t > 0.75001 else "CU")]
        assert audit.trace == expected and len(expected) == (8 if backend.guided else 14)
    assert raw.shape == (32, 4, 32, 32) and raw.dtype == np.float32 and np.isfinite(raw).all()
    return raw, audit


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True)
    device = torch.device("cuda")
    prompts = [row["prompt"] for row in DEV["rows"]]
    groups = G.TextEncoder("prism-60m", device, "fp32").encode_many(prompts)
    models, grids = {}, {}
    for model, name in [("regular", "teacher"), ("turbo", "student-8-step")]:
        path = F.solstice_hub.checkpoint(f"pytorch/d62-1224/{name}.safetensors")
        digest = G.file_sha256(path, cache=None)
        grids[model] = {k: bound_grid(PAGE / "grids", model, k, digest) for k in LABELS}
        models[model] = G.TorchBackend(path, device)
        assert models[model].guided == (model == "turbo")
    targets, noise, files = [], [], {}
    for pack in range(2):
        raw, audit = solve(models["regular"], groups, pack)
        np.save(out / f"reference-{pack}.npy", raw)
        targets.append(raw)
        noise.append(audit.noise)

    def measure(model, pack, grid):
        key = model, pack, tuple(grid)
        if key not in files:
            raw, audit = solve(models[model], groups, pack, grid)
            assert audit.noise == noise[pack]
            name = f"{model}-{pack}-{len(files)}.npy"
            np.save(out / name, raw)
            files[key] = name
        return files[key]

    def score(grid):
        return mse(np.load(out / measure("regular", 0, grid)), targets[0], 0)

    chosen, stats = fit(score)
    save(out / "fit.json", dict(grids=chosen, stats=stats))
    if chosen != grids["regular"]:
        raise ValueError("search differs from recorded grids; see fit.json. Not transferring a different grid.")
    arms, scores = {}, {}
    for model in ("regular", "turbo"):
        if model == "turbo" and not improves(scores["regular"][1]):
            print("Regular did not beat both controls on replay. Stopping before Turbo.")
            break
        arms[model], scores[model] = [], []
        for pack in range(2):
            names = {k: measure(model, pack, g) for k, g in grids[model].items()}
            arms[model].append(names)
            scores[model].append({k: mse(np.load(out / v), targets[pack], pack) for k, v in names.items()})
    save(out / "audit.json", dict(arms=arms, scores=scores))
    print(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for raw outputs and scores")
    run(parser.parse_args().out)
