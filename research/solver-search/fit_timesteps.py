"""Fit interior sampling times to frozen, same-noise reference endpoints. No training or solver changes.

For the Regular comparison, use the same teacher as both checkpoints.

Raw RGBA endpoint MSE measures teacher agreement, not visual quality. Use separate prompts and seeds for review.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

# Keep sibling modules visible when running from a Hugging Face cache snapshot.
sys.path.insert(0, str(Path(__file__).absolute().parent))
import generate as G
import solstice_hub


def fit_grid(score, steps, sampler, guided, guidance, shifts, sweeps):
    """Start at the best equal-cost control, then try moving one knot toward either neighbour.

    Each sweep halves the search radius. Strict improvements only: uniform wins ties.
    """
    uniform = torch.linspace(1, 0, steps + 1).tolist()
    budget = G.evaluation_count(uniform, sampler, guided, guidance)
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
                and G.evaluation_count(grid, sampler, guided, guidance) == budget)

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


def reference_batches(reference, encoder, prompts, seeds, pack, guidance, reference_steps, *, for_grad=False):
    """Cache conditioning and reference endpoints once per split. Every candidate sees the same noise."""
    batches = []
    for start in range(0, len(prompts), pack):
        chunk = prompts[start:start + pack]
        cond, uncond = encoder.encode_many(chunk)
        # Inference tensors cannot be saved for backward. Clone once per chunk,
        # outside inference mode, if the short rollout needs input gradients.
        if for_grad:
            cond = tuple(t.clone() for t in cond)
            uncond = tuple(t.clone() for t in uncond)
        for seed in seeds:
            kwargs = dict(condition=cond, uncondition=uncond, seed=seed, seeds=[seed] * len(chunk),
                          batch=len(chunk), guidance=guidance)
            target = G.sample(reference, steps=reference_steps, sampler=reference.sampler, **kwargs)
            batches.append((kwargs, target.clone() if for_grad else target))
    return batches


def endpoint_mse(backend, batches, steps, sampler, times, solver_rows=None):
    total = 0
    count = 0
    for kwargs, target in batches:
        result = G.sample(backend, steps=steps, sampler=sampler, timesteps=times, solver_rows=solver_rows, **kwargs)
        total += (result - target).square().flatten(1).mean(1).sum()
        count += len(target)
    return total.item() / count


def endpoint_metric(backend, reference, encoder, prompts, seeds, pack, steps, sampler, guidance, reference_steps):
    batches = reference_batches(reference, encoder, prompts, seeds, pack, guidance, reference_steps)
    return lambda times: endpoint_mse(backend, batches, steps, sampler, times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=solstice_hub.checkpoint_arg, help="frozen model to fit")
    parser.add_argument("--reference", type=solstice_hub.checkpoint_arg, default="pytorch/d62-1224/teacher.safetensors")
    parser.add_argument("--reference-steps", type=int, help="default: reference checkpoint's own")
    parser.add_argument("--steps", type=int, help="default: fitted checkpoint's own")
    parser.add_argument("--sampler", choices=G.SAMPLERS, help="default: fitted checkpoint's own")
    parser.add_argument("--guidance", type=float, default=4., help="fixed for both models")
    parser.add_argument("--text-encoder", default=G.DEFAULT_TEXT_ENCODER)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--prompts-file", type=Path, required=True, help="development prompts, one per line")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="development seeds per prompt")
    parser.add_argument("--pack", type=int, default=16, help="prompts per forward pass")
    parser.add_argument("--shifts", type=float, nargs="+", default=[.8, .95, 1.05, 1.25],
                        help="positive shift factors; skip grids that change CFG call count")
    parser.add_argument("--sweeps", type=int, default=2, help="coordinate search passes")
    parser.add_argument("--output", type=Path, required=True, help="fitted grid and metrics JSON for generate.py")
    args = parser.parse_args()
    if args.pack < 1 or args.sweeps < 1 or not math.isfinite(args.guidance):
        parser.error("need positive pack and sweeps and finite guidance")
    if not all(math.isfinite(s) and s > 0 for s in args.shifts):
        parser.error("shifts must be finite and positive")
    dev = G.read_prompts(args.prompts_file)
    if not dev:
        parser.error("no calibration prompts")

    device = G.resolve_device(args.device)
    backend = G.make_backend(args.checkpoint, device)
    reference = G.make_backend(args.reference, device)
    if backend.device != reference.device:
        parser.error("both models need the same noise device; use --device cpu or matching backends")
    steps = backend.steps if args.steps is None else args.steps
    sampler = args.sampler or backend.sampler
    reference_steps = reference.steps if args.reference_steps is None else args.reference_steps
    if steps < 2 or reference_steps < 1:
        parser.error("need at least two fitted steps and one reference step")
    encoder = G.TextEncoder(args.text_encoder, device)

    metric = endpoint_metric(backend, reference, encoder, dev, args.seeds, args.pack, steps, sampler,
                             args.guidance, reference_steps)
    grids, stats = fit_grid(metric, steps, sampler, backend.guided, args.guidance, args.shifts, args.sweeps)
    record = {"format": "solstice-timesteps-v1", "timesteps": grids["fitted"],
              "checkpoint_sha256": G.file_sha256(args.checkpoint), "steps": steps, "sampler": sampler,
              "guidance": args.guidance, "text_encoder": G.text_encoder_name(args.text_encoder),
              "reference_sha256": G.file_sha256(args.reference), "reference_steps": reference_steps,
              "reference_sampler": reference.sampler, "dev_sha256": G.file_sha256(args.prompts_file),
              "seeds": args.seeds, "pack": args.pack, "sweeps": args.sweeps, "shifts": args.shifts,
              "shifted_timesteps": grids.get("shifted"), **stats}
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.output}: {stats['candidates']} grids, {stats['evaluations_per_sprite']} model calls per sprite")
    print("Development endpoint MSE:", stats["dev_mse"])


if __name__ == "__main__":
    main()
