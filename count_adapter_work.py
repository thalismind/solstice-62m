"""Count adapter call sites with eager autograd. Estimates logical work, not GPU timings."""

import json
from collections import Counter
from pathlib import Path
import torch
import train_lora as T


def count(model, ad, prompt):
    visits = []

    def hook(module, args, out):
        x = args[0]
        visits.append(
            (torch.is_grad_enabled(), x.requires_grad, x.numel() // x.shape[-1], x.shape[-1], out.shape[-1])
        )

    handles = [m.register_forward_hook(hook) for m in ad.values()]
    try:
        inp = (
            torch.randn(1, 4, 32, 32),
            torch.rand(1),
            torch.randn(1, 2304),
            torch.randn(1, 64, 2304),
            torch.ones(1, 64, dtype=torch.bool),
        )
        pred = T.lora_prediction(model, *inp, dict(device_type="cpu", enabled=False), fast_prompt=prompt)
        pred.mean().backward()
        model.zero_grad(set_to_none=True)
    finally:
        for h in handles:
            h.remove()
    grad = sum(g for g, *_ in visits)
    dx = sum(g and req for g, req, *_ in visits)
    return dict(
        forward_calls=len(visits),
        backward_calls=grad,
        with_dx=dx,
        eager_adapter_matmuls=2 * len(visits) + 3 * grad + dx,
        triton_adapter_launches=len(visits) + 2 * grad,
        removed_delta_output_elements_per_example=sum(m * n for _, _, m, k, n in visits),
        removed_delta_dx_elements_per_example=sum(m * k for g, req, m, k, n in visits if g and req),
        by_shape=dict(Counter(f"{m}x{k}x{n}" for _, _, m, k, n in visits)),
    )


if __name__ == "__main__":
    T.TEACHER = Path("pytorch/d62-1224/teacher.safetensors")
    T.G.CONFIG = T.load_config("configs/d62-1224.json")
    torch.manual_seed(42)
    model = T.load_teacher(torch.device("cpu"))
    ad = T.add_adapters(model, 16, 16, "all", "attn+mlp")
    print(
        json.dumps(
            {key: count(model, ad, val) for key, val in [("ordinary", False), ("shared_prompt", True)]},
            indent=2,
        )
    )
