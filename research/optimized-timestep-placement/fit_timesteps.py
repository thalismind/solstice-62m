"""Fit interior sampling times to frozen, same-noise reference endpoints.

Raw RGBA endpoint MSE measures teacher agreement, not visual quality. See README.md for the two protocols.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G
import solstice_hub

# BNS coefficients are tied to their exact grid and cannot follow a moving knot.
FREE_GRID_SAMPLERS = ("euler", "heun", "fireflow")


def _needs_cfg(t, guided, guidance):
    return not guided and guidance != 1.0 and t <= 0.75 + 1e-5


def evaluation_count(schedule, sampler, guided, guidance):
    """Model forwards per sprite, including Regular's extra CFG calls, on this exact grid."""
    if sampler not in FREE_GRID_SAMPLERS:
        raise ValueError(f"{sampler} is not a free-grid sampler")
    count = 0
    for i, (t0, t1) in enumerate(zip(schedule, schedule[1:])):
        if sampler == "fireflow":
            points = ([t0] if i == 0 else []) + [t0 + (t1 - t0) / 2]
        else:
            points = [t0] + ([t1] if sampler == "heun" and i < len(schedule) - 2 else [])
        count += sum(2 if _needs_cfg(t, guided, guidance) else 1 for t in points)
    return count


def validate_timesteps(times, steps, sampler, guided, guidance):
    """Fitted grids change neither endpoints nor the uniform grid's forward budget."""
    if not isinstance(times, (list, tuple)) or len(times) != steps + 1:
        raise ValueError(f"timesteps must contain {steps + 1} times")
    if (any(type(t) not in (float, int) or not 0 <= t <= 1 for t in times)
            or times[0] != 1 or times[-1] != 0 or not (np.diff(np.asarray(times, dtype=np.float32)) < 0).all()):
        raise ValueError("timesteps must strictly decrease from 1 to 0 in float32")
    uniform = torch.linspace(1, 0, steps + 1).tolist()
    if evaluation_count(times, sampler, guided, guidance) != evaluation_count(uniform, sampler, guided, guidance):
        raise ValueError("timesteps would change the number of CFG calls")
    return list(map(float, times))


@torch.inference_mode()
def sample(backend, condition, uncondition, steps, guidance, seed, sampler, batch=1, seeds=None, timesteps=None):
    """Text to image, PyTorch only. Keep the repository sampler intact, including CFG and self-conditioning."""
    if timesteps is None:
        return G.sample(backend, condition, uncondition, steps, guidance, seed, sampler, batch, seeds=seeds)
    schedule = validate_timesteps(timesteps, steps, sampler, backend.guided, guidance)
    if seeds is None:
        seeds = range(seed, seed + batch)
    if len(seeds) != batch:
        raise ValueError("seeds needs one seed per row")

    # Match generate.sample: a fresh generator per row, even when several prompts share a seed.
    noise = []
    for s in seeds:
        generator = torch.Generator(device=backend.device).manual_seed(s)
        noise.append(torch.randn((1, 4, 32, 32), generator=generator, device=backend.device))

    def rows(c):
        return tuple(v.expand(batch, *v.shape[1:]) for v in c)

    return G._integrate(backend, torch.cat(noise), schedule, sampler, rows(condition), rows(uncondition), guidance)


def fit_grid(score, steps, sampler, guided, guidance, shifts, sweeps):
    """Start at the best equal-cost control, then try moving one knot toward either neighbour.

    Each sweep halves the search radius. Strict improvements only: uniform wins ties.
    """
    uniform = torch.linspace(1, 0, steps + 1).tolist()
    budget = evaluation_count(uniform, sampler, guided, guidance)
    losses = {}

    def loss(grid):
        key = tuple(grid)
        if key not in losses:
            value = score(grid)
            if not math.isfinite(value):
                raise ValueError("non-finite endpoint loss")
            losses[key] = value
        return losses[key]

    def feasible(grid):
        return (all(a > b for a, b in zip(grid, grid[1:]))
                and evaluation_count(grid, sampler, guided, guidance) == budget)

    best = uniform
    loss(uniform)
    shifted = None
    factor = None
    for shift in shifts:
        grid = [1.] + [shift * t / (1 - t + shift * t) for t in uniform[1:-1]] + [0.]
        grid = torch.tensor(grid, dtype=torch.float32).tolist()
        if feasible(grid) and grid != uniform:
            if shifted is None or loss(grid) < loss(shifted):
                shifted, factor = grid, shift
            if loss(grid) < loss(best):
                best = grid

    for sweep in range(sweeps):
        for i in range(1, steps):
            base = best
            for neighbour in (i - 1, i + 1):
                grid = base.copy()
                grid[i] = float(torch.tensor(base[i] + (base[neighbour] - base[i]) * 0.5 ** (sweep + 1)))
                if feasible(grid) and loss(grid) < loss(best):
                    best = grid
    grids = {"uniform": uniform, "fitted": best}
    if shifted is not None:
        grids["shifted"] = shifted
    return grids, {"evaluations_per_sprite": budget, "shift": factor, "candidates": len(losses),
                   "dev_mse": {name: loss(grid) for name, grid in grids.items()}}


def endpoint_metric(backend, reference, encoder, prompts, seeds, pack, steps, sampler, guidance, reference_steps):
    """Cache conditioning and reference endpoints once per split. Every candidate sees the same noise."""
    batches = []
    for start in range(0, len(prompts), pack):
        chunk = prompts[start:start + pack]
        cond, uncond = encoder.encode_many(chunk)
        for seed in seeds:
            kwargs = dict(condition=cond, uncondition=uncond, seed=seed, seeds=[seed] * len(chunk),
                          batch=len(chunk), guidance=guidance)
            target = G.sample(reference, steps=reference_steps, sampler=reference.sampler, **kwargs)
            batches.append((kwargs, target))

    def score(times):
        total = 0
        for kwargs, target in batches:
            result = sample(backend, steps=steps, sampler=sampler, timesteps=times, **kwargs)
            total += (result - target).square().flatten(1).mean(1).sum()
        return total.item() / (len(prompts) * len(seeds))

    return score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=solstice_hub.checkpoint_arg, help="frozen model to fit")
    parser.add_argument("--reference", type=solstice_hub.checkpoint_arg, default="pytorch/d62-1224/teacher.safetensors")
    parser.add_argument("--reference-steps", type=int, help="default: reference checkpoint's own")
    parser.add_argument("--steps", type=int, help="default: fitted checkpoint's own")
    parser.add_argument("--sampler", choices=FREE_GRID_SAMPLERS, help="default: fitted checkpoint's own")
    parser.add_argument("--guidance", type=float, default=4., help="fixed for both models")
    parser.add_argument("--text-encoder", default=G.DEFAULT_TEXT_ENCODER)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--prompts-file", type=Path, required=True, help="development prompts, one per line")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="development seeds per prompt")
    parser.add_argument("--held-out-prompts", type=Path, help="optional: evaluate the frozen grids on unseen prompts")
    parser.add_argument("--held-out-seeds", type=int, nargs="+", help="unseen seeds for --held-out-prompts")
    parser.add_argument("--pack", type=int, default=16, help="prompts per forward pass")
    parser.add_argument("--shifts", type=float, nargs="+", default=[.8, .95, 1.05, 1.25],
                        help="positive shift factors; skip grids that change CFG call count")
    parser.add_argument("--sweeps", type=int, default=2, help="coordinate search passes")
    parser.add_argument("--output", type=Path, required=True, help="fitted grid and metrics JSON")
    args = parser.parse_args(argv)
    if args.pack < 1 or args.sweeps < 1 or not math.isfinite(args.guidance):
        parser.error("need positive pack and sweeps and finite guidance")
    if not all(math.isfinite(s) and s > 0 for s in args.shifts):
        parser.error("shifts must be finite and positive")
    dev = G.read_prompts(args.prompts_file)
    if not dev:
        parser.error("no development prompts")
    held = G.read_prompts(args.held_out_prompts) if args.held_out_prompts else None
    if held is not None or args.held_out_seeds:
        if not held or not args.held_out_seeds:
            parser.error("supply both held-out prompts and seeds")
        if set(held).intersection(dev) or set(args.held_out_seeds).intersection(args.seeds):
            parser.error("held-out prompts and seeds must be disjoint from development")

    device = G.resolve_device(args.device)
    backend = G.make_backend(args.checkpoint, device)
    sampler = args.sampler or backend.sampler
    if sampler not in FREE_GRID_SAMPLERS:
        parser.error(f"{sampler} is not a free-grid sampler; set --sampler explicitly")
    reference = G.make_backend(args.reference, device)
    if backend.device != reference.device:
        parser.error("both models need the same noise device; use --device cpu or matching backends")
    steps = backend.steps if args.steps is None else args.steps
    reference_steps = reference.steps if args.reference_steps is None else args.reference_steps
    if steps < 2 or reference_steps < 1:
        parser.error("need at least two fitted steps and one reference step")
    encoder = G.TextEncoder(args.text_encoder, device)

    def metric(prompts, seeds):
        return endpoint_metric(backend, reference, encoder, prompts, seeds, args.pack, steps, sampler,
                               args.guidance, reference_steps)

    grids, stats = fit_grid(metric(dev, args.seeds), steps, sampler, backend.guided, args.guidance,
                            args.shifts, args.sweeps)
    record = {"format": "solstice-timesteps-v1", "timesteps": grids["fitted"],
              "checkpoint_sha256": G.file_sha256(args.checkpoint), "steps": steps, "sampler": sampler,
              "guidance": args.guidance, "text_encoder": G.text_encoder_name(args.text_encoder),
              "reference_sha256": G.file_sha256(args.reference), "reference_steps": reference_steps,
              "reference_sampler": reference.sampler, "dev_sha256": G.file_sha256(args.prompts_file),
              "seeds": args.seeds, "pack": args.pack, "sweeps": args.sweeps, "shifts": args.shifts,
              "shifted_timesteps": grids.get("shifted"), **stats}
    if held:
        score = metric(held, args.held_out_seeds)
        record.update(held_out_sha256=G.file_sha256(args.held_out_prompts), held_out_seeds=args.held_out_seeds,
                      held_out_mse={name: score(grid) for name, grid in grids.items()})
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.output}: {stats['candidates']} grids, {stats['evaluations_per_sprite']} model calls per sprite")
    print("Development endpoint MSE:", stats["dev_mse"])
    if held:
        print("Held-out endpoint MSE:", record["held_out_mse"])


if __name__ == "__main__":
    main()
