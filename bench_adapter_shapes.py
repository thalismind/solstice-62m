"""Shape-level latency and temporary allocation for an ordinary LoRA projection."""

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import train_lora as T
import fused_adapter as L
from bench_lora_fast import rel

# (tokens per example, input, output) in the d62 teacher without pix adapters.
SHAPES = [
    (64, 384, 384),
    (64, 384, 1152),
    (64, 384, 2048),
    (64, 1024, 384),
    (256, 384, 384),
    (256, 384, 1152),
    (256, 384, 2304),
    (256, 1152, 384),
]


def measure(fn, steps):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - initial
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(7):
        start.record()
        for _ in range(steps):
            fn()
        end.record()
        end.synchronize()
        samples.append(1000 * start.elapsed_time(end) / steps)
    return dict(us=statistics.median(samples), peak_extra_bytes=peak)


def trial(args, shape, need_dx):
    t, k, n = shape
    torch.manual_seed(652)
    dev = "cpu" if args.interpret else "cuda"
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    bias = n > 1152 or k > 384
    base = torch.nn.Linear(k, n, bias=bias).requires_grad_(False)
    layer = T.LoRALinear(base, args.rank, args.rank, init_b=0.25).to(dev)
    if args.bf16:
        layer.base.to(dtype)
    x = torch.randn(args.batch, t, k, device=dev, dtype=dtype, requires_grad=need_dx)
    dy = torch.randn(args.batch, t, n, device=dev, dtype=dtype)
    params = (layer.A, layer.B, x) if need_dx else (layer.A, layer.B)
    assert L.eligible(layer, x)

    def train():
        y = layer(x)
        return (y.detach(), *torch.autograd.grad(y, params, dy))

    @torch.no_grad()
    def inference():
        return layer(x)

    rec = dict(shape=shape, dx=need_dx)
    layer.fuse_ab = False
    ref = train()
    layer.fuse_ab = True
    candidate = train()
    assert candidate[0].shape == ref[0].shape
    rec["relative"] = {
        key: rel(a.float(), b.float()) for key, a, b in zip(("y", "dA", "dB", "dx"), candidate, ref)
    }
    rec["passed"] = all(v < (0.015 if args.bf16 else 0.0001) for v in rec["relative"].values())
    del candidate, ref
    if not args.interpret:
        for label, fn in [("no_grad", inference), ("forward_backward", train)]:
            layer.fuse_ab = False
            eager = measure(fn, args.steps)
            layer.fuse_ab = True
            fused = measure(fn, args.steps)
            rec[label] = dict(eager=eager, fused=fused, speedup=eager["us"] / fused["us"])
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--rank", choices=[8, 16, 32], type=int, default=16)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--out", default="adapter-shapes.json")
    a = p.parse_args()
    a.interpret = os.getenv("TRITON_INTERPRET") == "1"
    if a.steps <= 0 or not 1 <= a.batch <= 256:
        p.error("positive steps and batch 1..256 required")
    if not a.interpret and not torch.cuda.is_available():
        p.error("CUDA is required for timing. Set TRITON_INTERPRET=1 for numerical checks only.")
    records = []
    for shape in SHAPES:
        for need_dx in [True, False] if shape == (64, 384, 384) else [True]:
            record = trial(a, shape, need_dx)
            print(json.dumps(record), flush=True)
            records.append(record)
    Path(a.out).write_text(
        json.dumps(
            dict(
                args=vars(a),
                device="interpreter" if a.interpret else torch.cuda.get_device_name(),
                results=records,
            ),
            indent=2,
        )
        + "\n"
    )
    if not all(r["passed"] for r in records):
        raise SystemExit("Numerical guard failed")
