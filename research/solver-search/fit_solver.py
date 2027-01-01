"""Fit fixed-grid BNS or search DSS on frozen Regular."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).absolute().parent))
import fit_timesteps as F
import generate as G
import solstice_hub


def euler_rows(times, device):
    """Each absolute row replays all Euler increments so far; no trainable final step."""
    deltas = [end - start for start, end in zip(times, times[1:])]
    return [torch.nn.Parameter(torch.tensor([1., *deltas[:i]], device=device, dtype=torch.float32))
            for i in range(1, len(deltas))]


class DSSGrid(torch.nn.Module):
    """Softmax gaps within each CFG interval; never evaluate at the virtual split."""

    def __init__(self, times, guidance, device):
        super().__init__()
        bounds = [1., 0.] if guidance == 1. else [1., G.CFG_CUTOFF, 0.]
        self.intervals = []
        self.logits = torch.nn.ParameterList()
        for start, end in zip(bounds, bounds[1:]):
            inside = [t for t in times if end < t < start]
            if inside:
                # Recover the exact float32 linspace at initialization, including t=.75.
                knots = torch.tensor([start, *inside, end], dtype=torch.float64, device=device)
                self.logits.append(torch.nn.Parameter((knots[:-1] - knots[1:]).log()))
                self.intervals.append((start, end))

    def forward(self):
        parts = [self.logits[0].new_ones(1)]
        for (start, end), logits in zip(self.intervals, self.logits):
            # Accumulate from the low end: 1 - a near-unit prefix can erase a
            # small, representable final gap (and its time gradient).
            remaining = logits.softmax(0)[1:].flip(0).cumsum(0).flip(0)
            parts.append(end + (start - end) * remaining)
        parts.append(self.logits[0].new_zeros(1))
        return torch.cat(parts).float()


def fit_dss(backend, batches, times, epochs, lr, mode, guidance):
    steps = len(times) - 1
    grid = None if mode == "coefficients" else DSSGrid(times, guidance, backend.device)
    params = [] if grid is None else list(grid.parameters())
    rows = G.DSSRows(torch.zeros(G.DSSRows.width(i, steps), device=backend.device, dtype=torch.float32,
                                 requires_grad=mode != "times" and i > 0) for i in range(steps - 1))
    params.extend(row for row in rows if row.requires_grad)
    optimize(backend, batches, grid if grid is not None else lambda: times, rows, params, epochs, lr)
    final = times if grid is None else grid().detach().tolist()
    # The last optimizer step has not seen a forward yet. Fail closed before scoring or export.
    G.validate_timesteps(final, steps, "euler", False, guidance)
    return final, G.DSSRows(row.detach() for row in rows)


def fit_rows(backend, batches, times, epochs, lr):
    rows = euler_rows(times, backend.device)
    optimize(backend, batches, lambda: times, rows, rows, epochs, lr)
    return [r.detach() for r in rows]


def optimize(backend, batches, schedule, rows, params, epochs, lr):
    optimizer = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * len(batches))
    for _ in range(epochs):
        for inputs, target in batches:
            optimizer.zero_grad(set_to_none=True)
            times = schedule()
            result = G._sample(backend, steps=len(times) - 1, sampler="euler", timesteps=times,
                               solver_rows=rows, **inputs)
            loss = (result - target).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("non-finite development endpoint MSE")
            loss.backward()
            if any(p.grad is None for p in params) or not torch.isfinite(torch.cat([p.grad for p in params])).all():
                raise ValueError("missing or non-finite solver gradient")
            optimizer.step()
            scheduler.step()
    if not torch.isfinite(torch.cat([p.detach() for p in params])).all():
        raise ValueError("non-finite solver parameters")


def matched_heun(budget, steps, guidance):
    for n in range(1, steps + 1):
        grid = torch.linspace(1, 0, n + 1).tolist()
        if G.evaluation_count(grid, "heun", False, guidance) == budget:
            return n
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=solstice_hub.checkpoint_arg)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--reference-steps", type=int, help="default: same teacher's own sampler and steps")
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--timesteps", type=Path, help="freeze a fit_timesteps.py grid instead of uniform for BNS")
    search.add_argument("--dss", choices=G.DSS_MODES, help="DSS ablation starting from uniform Euler instead of BNS")
    parser.add_argument("--guidance", type=float, default=4.)
    parser.add_argument("--text-encoder", choices=G.TEXT_ENCODERS, default=G.DEFAULT_TEXT_ENCODER)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--prompts-file", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--validation-prompts", type=Path, required=True,
                        help="separate validation file for diagnostics only")
    parser.add_argument("--validation-seeds", nargs="+", type=int, required=True,
                        help="validation seeds, distinct from calibration seeds")
    parser.add_argument("--pack", type=int, default=8)
    parser.add_argument("--epochs", type=int, required=True, help="complete passes over the development packs")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--deterministic-checkpoint", action="store_true",
                        help="CUDA: deterministic algorithms and non-reentrant per-forward activation checkpointing")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.steps < 2 or args.pack < 1 or args.epochs < 1 or not math.isfinite(args.guidance)
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("need at least two steps, finite guidance, positive pack, epochs and finite positive lr")
    if args.dss in ("coefficients", "joint") and args.steps < 3:
        parser.error("need at least three steps for nonterminal DSS coefficients")
    if args.output.exists():
        parser.error("choose a new output file")
    dev = G.read_prompts(args.prompts_file)
    validation = G.read_prompts(args.validation_prompts)
    if not dev or not validation or set(dev).intersection(validation) or set(args.seeds).intersection(args.validation_seeds):
        parser.error("use nonempty, disjoint calibration and validation prompts and distinct seeds")
    validation_hash = G.file_sha256(args.validation_prompts)
    if G.pick_engine(args.checkpoint) != "torch":
        parser.error("use a Regular safetensors checkpoint")
    if args.deterministic_checkpoint:
        if args.device != "cuda" or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            parser.error("require --device cuda and CUBLAS_WORKSPACE_CONFIG=:4096:8 at process start")
        torch.use_deterministic_algorithms(True)
    device = G.resolve_device(args.device)
    backend = G.make_backend(args.checkpoint, device)
    if backend.guided:
        parser.error("use Regular, not a guidance-distilled model")
    backend.model.eval().requires_grad_(False)
    if args.deterministic_checkpoint:
        backend.checkpoint_solver = True
        backend.recompute_entries = 0
    steps, guidance = args.steps, args.guidance
    ref_steps = backend.steps if args.reference_steps is None else args.reference_steps
    grid_sha256 = None
    if args.timesteps:
        raw = args.timesteps.read_bytes()
        grid = json.loads(raw)
        times = G.timesteps_from_record(grid, args.checkpoint, steps, "euler", guidance, False)
        grid_sha256 = hashlib.sha256(raw).hexdigest()
    else:
        times = torch.linspace(1, 0, steps + 1).tolist()
    budget = G.evaluation_count(times, "euler", False, guidance)
    if ref_steps < 1:
        parser.error("need positive reference steps")
    reference_calls = G.evaluation_count(torch.linspace(1, 0, ref_steps + 1).tolist(), backend.sampler,
                                         False, guidance)
    if reference_calls <= budget:
        parser.error("reference must use more model calls than the short solver")
    checkpoint_hash = G.file_sha256(args.checkpoint)
    protocol = dict(text_encoder=args.text_encoder, dev_sha256=G.file_sha256(args.prompts_file),
                    seeds=args.seeds, pack=args.pack, reference_sha256=checkpoint_hash,
                    reference_steps=ref_steps, reference_sampler=backend.sampler)
    if args.timesteps:
        for key, value in dict(protocol, evaluations_per_sprite=budget).items():
            if grid.get(key) != value:
                parser.error(f"timesteps {key} does not match fitting protocol")
    encoder = G.TextEncoder(args.text_encoder, device)

    def cache(prompts, seeds, *, for_grad=False):
        return F.reference_batches(backend, encoder, prompts, seeds, args.pack, guidance, ref_steps, for_grad=for_grad)

    batches = cache(dev, args.seeds, for_grad=True)
    if args.dss:
        times, rows = fit_dss(backend, batches, times, args.epochs, args.lr, args.dss, guidance)
        candidate = "dss_" + args.dss
    else:
        rows = fit_rows(backend, batches, times, args.epochs, args.lr)
        candidate = "bns"
    heun_steps = matched_heun(budget, steps, guidance)

    def compare(split):
        fixed = F.endpoint_mse(backend, split, steps, "euler", times)
        scores = {"fixed_euler": fixed, candidate: F.endpoint_mse(backend, split, steps, "euler", times, rows)}
        if args.timesteps or args.dss:
            scores["uniform_euler"] = F.endpoint_mse(backend, split, steps, "euler", None)
        if heun_steps is not None:
            scores["uniform_heun"] = F.endpoint_mse(backend, split, heun_steps, "heun", None)
        if not all(math.isfinite(x) for x in scores.values()):
            raise ValueError("non-finite endpoint MSE")
        return scores

    record = dict(format=G.DSS_FORMAT if args.dss else "solstice-bns-fixed-v1",
                  checkpoint_sha256=checkpoint_hash, steps=steps,
                  sampler="euler", guidance=guidance, encoder_revision=G.TEXT_ENCODERS[args.text_encoder][1],
                  timesteps=times, rows=[r.tolist() for r in rows], evaluations_per_sprite=budget,
                  grid_sha256=grid_sha256,
                  reference_evaluations_per_sprite=reference_calls, matched_heun_steps=heun_steps,
                  optimizer="adam_cosine", objective="endpoint_mse", epochs=args.epochs, lr=args.lr,
                  updates=args.epochs * len(batches), dev_mse=compare(batches), **protocol)
    if args.deterministic_checkpoint:
        record.update(deterministic_checkpoint=True, recompute_entries=backend.recompute_entries)
    if args.dss:
        record.update(mode=args.dss, initialization="uniform_euler", noise_device=str(backend.device))
    del batches
    # Diagnostics after the last iterate only.
    record.update(validation_sha256=validation_hash, validation_seeds=args.validation_seeds,
                  validation_mse=compare(cache(validation, args.validation_seeds)))
    payload = json.dumps(record, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    print(f"{args.output}: {budget} model calls per sprite; validation endpoint MSE: {record['validation_mse']}")


if __name__ == "__main__":
    main()
