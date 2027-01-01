"""Paired Solstice training benchmark. Model weights and data are never downloaded here."""

import argparse
import contextlib
import gc
import json
import statistics
import time
from unittest.mock import patch
from pathlib import Path

import torch
import torch.nn.functional as F

import train_lora as T
from bench_lora_runs import BLACKWELL_OPTIONS

MODES = {
    "base": (False, False, False),
    "cast": (True, False, False),
    "prompt": (False, True, False),
    "sparse": (False, False, True),
    "both": (False, True, True),
    "dense": (True, True, False),
    "all": (True, True, True),
}


DEFAULT_MODES = list(MODES)[1:]
KERNEL_MODES = {
    "qk": "qk",
    "norm": "norm",
    "gate": "gate",
    "triton": "all",
    "triton-graph": "all",
    "stack": "all",
}
KERNEL_MODES["stack-ab"] = "all"
AB_MODES = {"ab", "ab-graph", "stack-ab"}
GRAPH_MODES = {"graph", "triton-graph", "stack", "ab-graph", "stack-ab"}
MODES.update({name: (False, False, False) for name in (*KERNEL_MODES, "graph", "ab", "ab-graph")})
MODES["stack-ab"] = MODES["stack"] = (True, True, False)


COMPILE_MODES = {"compile": "default", "reduce": "reduce-overhead", "reduce-cast": "reduce-overhead"}
COMPILED_FUSIONS = (*BLACKWELL_OPTIONS, "reduce-ab-qk", "reduce-ab", "reduce-qk", "reduce-stack-ab",
                   "reduce-ab-qk-cast", "reduce-ab-cast", "reduce-qk-cast", "reduce-stack-ab-cast")
COMPILE_MODES.update(dict.fromkeys(COMPILED_FUSIONS, "reduce-overhead"))
AB_MODES.update(name for name in COMPILED_FUSIONS if "ab" in name.split("-"))
for name in COMPILED_FUSIONS:
    if "qk" in name:
        KERNEL_MODES[name] = "qk"
    elif "stack" in name:
        KERNEL_MODES[name] = "all"
MODES.update({k: (k.endswith("-cast"), False, False) for k in COMPILE_MODES})
for name, flags in BLACKWELL_OPTIONS.items():
    MODES[name] = True, False, "--sparse-sc" in flags
    KERNEL_MODES[name] = "all"
    AB_MODES.add(name)
for name, cast, prompt in [("graph-dense", True, True), ("graph-cast", True, False),
                           ("graph-prompt", False, True)]:
    MODES[name] = cast, prompt, False
    GRAPH_MODES.add(name)
for omit in ("qk", "norm", "gate", "cast", "prompt", "graph"):
    name = "without-" + omit
    MODES[name] = omit != "cast", omit != "prompt", False
    KERNEL_MODES[name] = tuple(k for k in T.TRITON_FUSIONS if k != omit)
    if omit != "graph":
        GRAPH_MODES.add(name)


@contextlib.contextmanager
def audit_kernels(mode):
    """Count dispatch and actual fused calls during setup only. Graph capture runs multiple forwards."""
    counts = {}
    with contextlib.ExitStack() as stack:
        def spy(module, name):
            fn = getattr(module, name)

            def counted(*args, **kwargs):
                counted.call_count += 1
                return fn(*args, **kwargs)

            counted.call_count = 0
            return stack.enter_context(patch.object(module, name, counted))

        if mode in KERNEL_MODES:
            import lora_triton as L
            for name, fn, op in (("gate", "gate", L._Gate), ("norm", "modulated", L._Norm),
                                 ("qk", "qk", L._QK)):
                if KERNEL_MODES[mode] == "all" or name in KERNEL_MODES[mode]:
                    counts[name] = spy(L, fn), spy(op, "apply")
        if mode in AB_MODES:
            import fused_adapter as A
            counts["ab"] = spy(A, "eligible"), spy(A, "fused")
        result = {}
        yield result
        for name, (attempted, executed) in counts.items():
            result[name] = dict(fused=executed.call_count, fallback=attempted.call_count - executed.call_count)


def reference(m, inputs, amp, use):
    x, t = inputs[:2]
    with torch.no_grad(), torch.autocast(**amp):
        v0 = m(*inputs, sc=torch.zeros_like(x))
    est = (x - t[:, None, None, None] * v0.float()).clamp(-1, 1)
    sc = torch.where(use[:, None, None, None], est, torch.zeros_like(est))
    with torch.autocast(**amp):
        return m(*inputs, sc=sc)


def vector(ts):
    return torch.cat([p.detach().flatten().float() for p in ts])


@torch.no_grad()
def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def run(a):
    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    amp = {"device_type": dev.type, "dtype": torch.bfloat16, "enabled": a.bf16}
    sync = torch.cuda.synchronize if cuda else lambda: None
    T.TEACHER = Path(a.teacher)
    T.G.CONFIG = T.load_config(a.config)
    torch.manual_seed(a.seed)
    if a.inputs:
        data = torch.load(a.inputs, map_location="cpu", weights_only=True)
        x0 = T.to_x0(data["rgba"].numpy(), dev)
        pool, tok, mask = (data[k].to(dev) for k in ("pool", "tokens", "mask"))
    else:
        c = T.G.CONFIG["constructor"]
        x0 = T.to_x0(torch.randint(256, (20, 32, 32, 4), dtype=torch.uint8).numpy(), dev)
        tok = torch.randn(20, c["text_tokens"], c["text_dim"], device=dev)
        mask = torch.arange(c["text_tokens"], device=dev)[None, :] < torch.randint(
            1, c["text_tokens"] + 1, (20, 1), device=dev
        )
        tok = tok * mask.unsqueeze(-1)
        pool = tok.sum(1) / mask.sum(1, keepdim=True)
    assert len(x0) > 4
    # Fixed validation noise on the final four examples, never sampled for training.
    val_noise = torch.randn(
        x0[-4:].shape, device=dev, generator=torch.Generator(device=dev).manual_seed(1234)
    )

    @torch.no_grad()
    def validate(model):
        x = x0[-4:]
        scores = []
        for level in (0.2, 0.5, 0.8):
            times = x.new_full((4,), level)
            with torch.autocast(**amp):
                out = model(
                    (1 - level) * x + level * val_noise,
                    times,
                    pool[-4:],
                    tok[-4:],
                    mask[-4:],
                    sc=torch.zeros_like(x),
                )
            scores.append((T.loss_weights(x) * (out.float() - (val_noise - x)).square()).mean())
        return torch.stack(scores).mean().item()

    meta = {
        "args": vars(a),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "device": torch.cuda.get_device_name() if cuda else "cpu",
    }
    print(json.dumps(meta), flush=True)
    result = {}
    for mode in ["base"] + a.modes:
        cast, prompt, sparse = MODES[mode]
        flags = BLACKWELL_OPTIONS.get(mode, ())
        train_tok, train_mask = T.trim_prompt(tok, mask) if "--trim-prompt" in flags else (tok, mask)
        torch.manual_seed(a.seed)
        model = T.load_teacher(dev)
        adapters = T.add_adapters(model, a.rank, a.rank, "all", "attn+mlp")
        model.to(dev)
        params = [p for m in adapters.values() for p in (m.A, m.B)]
        initial = [p.detach().clone() for p in params]
        if mode == "base":
            meta["initial_validation"] = validate(model)
        precast = T.precast_frozen(model) if cast else 0
        if mode in KERNEL_MODES:
            from lora_triton import install

            install(model, KERNEL_MODES[mode])
        if mode in AB_MODES:
            from fused_adapter import Shadow, install as enable_ab

            shadow = Shadow(adapters) if "--ab-shadow" in flags else None
            enable_ab(adapters, tiles="--ab-tiles" in flags, split="--ab-split" in flags, shadow=shadow)
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
        if mode in AB_MODES and shadow is not None:
            opt.register_step_post_hook(shadow.refresh)
        opt.zero_grad(set_to_none=True)
        captured = None
        if mode in GRAPH_MODES:
            from lora_graph import CapturedStep

            captured = CapturedStep(model, opt, T.lora_prediction, T.loss_weights, amp, prompt)
        run_model = model
        model.share_kv = "--share-kv" in flags
        buckets = T.sc_bucket_sizes(a.batch) if sparse and mode in COMPILE_MODES else ()
        if mode in COMPILE_MODES:
            run_model = torch.compile(model, mode=COMPILE_MODES[mode], fullgraph=mode in COMPILED_FUSIONS,
                                      dynamic=False if buckets else None)
        profile_counts = {}
        events = []
        audit = {}
        pred = None
        rng = torch.Generator(device=dev).manual_seed(a.seed + 1)
        losses, norms, times_ms, selected = [], [], [], []
        if cuda:
            torch.cuda.reset_peak_memory_stats()

        def draw():
            idx = torch.randint(len(x0) - 4, (a.batch,), device=dev, generator=rng)
            t = torch.randn(a.batch, generator=rng, device=dev).sigmoid().clamp(1e-4, 1 - 1e-4)
            eps = torch.randn((a.batch, *x0.shape[1:]), generator=rng, device=dev)
            use = torch.rand(a.batch, generator=rng, device=dev) < 0.5
            return idx, t, eps, use

        pending = []
        for i in range(a.steps):
            if i == a.warmup:
                sync()
                window = time.perf_counter()
            rows = None
            if "--prefetch-sc" in flags:
                if not pending:
                    count = min(50, (a.warmup if i < a.warmup else a.steps) - i)
                    draws = [draw() for _ in range(count)]
                    ids = T.sc_indices([d[3] for d in draws])
                    pending = [(*d, r) for d, r in zip(draws, ids)]
                idx, t, eps, use, rows = pending.pop(0)
            else:
                idx, t, eps, use = draw()
            xb = x0[idx]
            tt = t[:, None, None, None]
            inputs = ((1 - tt) * xb + tt * eps, t, pool[idx], train_tok[idx], train_mask[idx])
            if i == 0 and buckets:
                # Exercise every inference size before timing.
                for size in buckets:
                    with torch.no_grad(), torch.autocast(**amp):
                        for _ in range(3):
                            subset = tuple(v[:size].clone() for v in inputs)
                            run_model(*subset, sc=torch.zeros_like(subset[0]))
                    sync()
                    print(f"self-conditioning shape {size} ready", flush=True)
            if not a.sustained:
                sync()
            profiling = a.profile and i == a.warmup - 1
            profiler = (
                torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                )
                if profiling
                else contextlib.nullcontext()
            )
            # Keep Python instrumentation outside Dynamo. Check eligibility on the same inputs.
            if i == 0 and mode in COMPILED_FUSIONS:
                with audit_kernels(mode) as audit:
                    probe = T.lora_prediction(model, *inputs, amp, use_sc=use)
                    del probe
            checks = audit_kernels(mode) if i == 0 and mode not in COMPILED_FUSIONS else contextlib.nullcontext(audit)
            with profiler as prof, checks as audit:
                if a.sustained:
                    events.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
                    events[-1][0].record()
                start = time.perf_counter()
                if captured is not None:
                    loss = captured(*inputs, use, xb, eps - xb)
                else:
                    if mode == "base":
                        pred = reference(model, inputs, amp, use)
                    else:
                        pred = T.lora_prediction(
                            run_model, *inputs, amp, fast_prompt=prompt, sparse_sc=sparse, use_sc=use,
                            sc_buckets=buckets, sc_rows=rows
                        )
                    loss = (T.loss_weights(xb) * (pred.float() - (eps - xb)).square()).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if a.sustained:
                    events[-1][1].record()
                else:
                    sync()
                    times_ms.append(1000 * (time.perf_counter() - start))
            if profiling:
                trace = Path(a.out).with_suffix("." + mode + ".trace.json")
                prof.export_chrome_trace(str(trace))
                profile_counts = {e.key: e.count for e in prof.key_averages() if "launch" in e.key.lower()}
                del prof, profiler
            losses.append(loss.detach().clone())
            norms.append(norm.detach().clone())
            selected.append(use.sum())
            if i == 0:
                grad = vector([p.grad for p in params]).cpu()
        sync()
        elapsed = time.perf_counter() - window
        if a.sustained:
            times_ms = [start.elapsed_time(end) for start, end in events]
        losses, norms, selected = (torch.stack(seq).tolist() for seq in (losses, norms, selected))
        delta = (vector(params) - vector(initial)).cpu()
        if mode in KERNEL_MODES:
            install(model, "off")
        if mode in AB_MODES:
            enable_ab(adapters, False)
        score = validate(model)
        if mode == "base":
            base_loss, base_grad, base_delta, base_score = torch.tensor(losses), grad, delta, score
        loss_diff = ((torch.tensor(losses) - base_loss).abs() / base_loss.clamp_min(1e-12)).max().item()
        ms = statistics.median(times_ms[a.warmup :])
        rec = {
            "launch_events": profile_counts,
            "dispatch": audit,
            "prompt_width": train_mask.shape[1],
            "sc_buckets": buckets,
            "sprites_per_second": a.batch * (a.steps - a.warmup) / elapsed,
            "mean_ms": 1000 * elapsed / (a.steps - a.warmup),
            "max_loss_absolute": (torch.tensor(losses) - base_loss).abs().max().item(),
            "precast": precast,
            "median_ms": ms,
            "speedup": result["base"]["median_ms"] / ms if result else 1.0,
            "validation": score,
            "val_relative": abs(score - base_score) / max(base_score, 1e-12),
            "max_loss_relative": loss_diff,
            "first_grad_relative": rel(grad, base_grad),
            "first_grad_cosine": F.cosine_similarity(grad, base_grad, dim=0).item(),
            "update_relative": rel(delta, base_delta),
            "peak_MiB": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        }
        finite = all(
            torch.isfinite(x).all().item() for x in (delta, grad, torch.tensor(losses + norms + [score]))
        )
        # Relative L2 thresholds for the *change* from initialization, not the large unchanged A weights.
        rec["pass"] = bool(
            finite
            and all(d["fused"] and not d["fallback"] for d in audit.values())
            and grad.norm() > 0
            and delta.norm() > 0
            and loss_diff <= 0.01
            and rec["val_relative"] <= 0.005
            and rec["first_grad_relative"] <= 0.05
            and rec["first_grad_cosine"] >= 0.999
            and rec["update_relative"] <= 0.10
        )
        print(mode, json.dumps(rec), flush=True)
        result[mode] = dict(rec, losses=losses, norms=norms, sc_rows=selected, ms=times_ms)
        Path(a.out).write_text(json.dumps({"meta": meta, "results": result}, indent=2) + "\n")
        del loss, pred, captured, run_model, model, adapters, params, opt, initial
        gc.collect()
    if not all(r["pass"] for r in result.values()):
        raise SystemExit("Numerical gate failed. Inspect the JSON before enabling any flagged mode.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", default="pytorch/d62-1224/teacher.safetensors")
    p.add_argument("--config", default="configs/d62-1224.json")
    p.add_argument("--inputs", help="Optional tensor fixture. Last 4 rows are held out.")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--sustained", action="store_true", help="time a CUDA window without per-step sync")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5, help="steps omitted from timing only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--modes", nargs="+", choices=list(MODES)[1:], default=None)
    p.add_argument(
        "--profile", action="store_true", help="export trace and launch counts from last warmup step"
    )
    p.add_argument("--out", default="lora_benchmark.json")
    args = p.parse_args()
    if not (0 <= args.warmup < args.steps and args.batch > 0):
        p.error("Need 0 <= warmup < steps and a positive batch")
    if args.modes is None:
        args.modes = DEFAULT_MODES if args.bf16 else ["prompt", "sparse", "both"]
    if not args.bf16 and any(MODES[k][0] for k in args.modes):
        p.error("cast/dense/all modes require --bf16")
    gpu_modes = set(args.modes) & (set(KERNEL_MODES) | GRAPH_MODES | AB_MODES)
    if args.device != "cuda" and (gpu_modes or args.profile or args.sustained):
        p.error("Triton, graphs, sustained timing and profiling require CUDA")
    if args.profile and args.warmup < 2:
        p.error("profiling requires at least two warmup steps")
    if gpu_modes and not args.warmup:
        p.error("use warmup to exclude JIT compilation or capture from timings")
    if AB_MODES.intersection(args.modes) and args.rank not in (8, 16, 32):
        p.error("adapter kernel supports ranks 8/16/32")
    if args.rank != 16 and any("--ab-tiles" in BLACKWELL_OPTIONS.get(k, ()) for k in args.modes):
        p.error("tuned tiles require rank 16")
    if args.batch < 3 and any("--sparse-sc" in BLACKWELL_OPTIONS.get(k, ()) for k in args.modes):
        p.error("compiled sparse selection requires batch 3 or larger")
    run(args)
