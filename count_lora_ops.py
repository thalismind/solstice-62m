"""Count work removed per pair of forwards. Run separately from timing."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import train_lora as T
from bench_lora_fast import MODES


class CastCounter(TorchDispatchMode):
    def __init__(self, model):
        super().__init__()
        self.weights = {p.data_ptr() for p in model.parameters() if not p.requires_grad}
        self.casts = self.values = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if (
            func == torch.ops.aten._to_copy.default
            and kw.get("dtype") == torch.bfloat16
            and args[0].dtype == torch.float32
            and args[0].data_ptr() in self.weights
        ):
            self.casts += 1
            self.values += args[0].numel()
        return func(*args, **kw)


def count(a):
    T.TEACHER = Path(a.teacher)
    T.G.CONFIG = T.load_config(a.config)
    dev = torch.device(a.device)
    torch.manual_seed(42)
    m = T.load_teacher(dev)
    T.add_adapters(m, 16, 16, "all", "attn+mlp")
    m.to(dev)
    c = T.G.CONFIG["constructor"]

    def rand(*shape):
        return torch.randn(*shape, device=dev)

    x = rand(4, 4, 32, 32)
    inputs = (
        x,
        torch.tensor([0.3, 0.7, 0.3, 0.7], device=dev),
        rand(4, c["pool_dim"]),
        rand(4, c["text_tokens"], c["text_dim"]),
        torch.ones(4, c["text_tokens"], device=dev, dtype=torch.bool),
    )
    amp = {"device_type": dev.type, "dtype": torch.bfloat16, "enabled": True}
    rows = torch.tensor([True, False, True, False], device=dev)
    results = {}
    for mode in ("base", "prompt", "sparse", "cast", "dense", "all"):
        _cast, prompt, sparse = MODES[mode]
        if mode == "cast":
            T.precast_frozen(m)
        rec = {"kv_pairs": 0, "sc_rows": 0, "grad_rows": 0}

        def visit(module, args, rec=rec):
            rec["kv_pairs"] += 1

        def batch(module, args, rec=rec):
            rec["grad_rows" if torch.is_grad_enabled() else "sc_rows"] += len(args[0])

        handles = [b.cross_attn.k.register_forward_pre_hook(visit) for b in m.dit_blocks()]
        handles.append(m.register_forward_pre_hook(batch))
        with CastCounter(m) as counter:
            pred = T.lora_prediction(m, *inputs, amp, fast_prompt=prompt, sparse_sc=sparse, use_sc=rows)
        for h in handles:
            h.remove()
        rec.update(frozen_casts=counter.casts, frozen_cast_values=counter.values)
        if mode == "base":
            base = pred.detach()
        rec["max_abs_velocity_error"] = (pred.detach() - base).abs().max().item()
        del pred
        results[mode] = rec
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--teacher", default="pytorch/d62-1224/teacher.safetensors")
    p.add_argument("--config", default="configs/d62-1224.json")
    count(p.parse_args())
