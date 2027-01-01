"""One full teacher F/B parity check, including all 38 block visits. No text encoder needed."""

import argparse
import json
import os
from pathlib import Path

import torch

import train_lora as T
from bench_lora_fast import rel, vector
from lora_triton import install


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ab", action="store_true", help="test only the fused adapter")
    parser.add_argument("--combined", action="store_true", help="include both the block and adapter kernels")
    args = parser.parse_args()
    device = torch.device("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    T.TEACHER = Path("pytorch/d62-1224/teacher.safetensors")
    T.G.CONFIG = T.load_config("configs/d62-1224.json")
    torch.manual_seed(1234)
    model = T.load_teacher(device)
    ad = T.add_adapters(model, 16, 16, "all", "attn+mlp", init_b=0.02)
    model.to(device)
    params = [p for a in ad.values() for p in (a.A, a.B)]
    x = T.to_x0(torch.randint(256, (1, 32, 32, 4), dtype=torch.uint8).numpy(), device)
    t = torch.tensor([0.55], device=device)
    eps = torch.randn_like(x)
    tok = torch.randn(1, 64, 2304, device=device)
    mask = torch.arange(64, device=device)[None, :] < 24
    tok = tok * mask[..., None]
    pool = tok.sum(1) / 24
    xt = (1 - t[:, None, None, None]) * x + t[:, None, None, None] * eps
    sc = torch.randn_like(x).clamp(-1, 1)
    results = {}
    for mode in ("off", "all"):
        if args.ab or args.combined:
            from fused_adapter import install as enable_ab

            enable_ab(ad, mode == "all")
        if not args.ab or args.combined:
            install(model, mode)
        model.zero_grad(set_to_none=True)
        v = model(xt, t, pool, tok, mask, sc=sc)
        loss = (T.loss_weights(x) * (v.float() - (eps - x)) ** 2).mean()
        loss.backward()
        results[mode] = (v.detach(), loss.detach(), vector(p.grad for p in params))
    a, b = results.values()
    pred_err, loss_err, grad_err = [rel(y, x) for x, y in zip(a, b)]
    cos = torch.nn.functional.cosine_similarity(a[-1], b[-1], dim=0).item()
    print(
        json.dumps(
            {
                "device": str(device),
                "reference_loss": a[1].item(),
                "triton_loss": b[1].item(),
                "prediction_relative": pred_err,
                "loss_relative": loss_err,
                "gradient_relative": grad_err,
                "gradient_cosine": cos,
                "trainable_tensors": len(params),
            },
            indent=2,
        )
    )
    if not (pred_err < 0.001 and loss_err < 0.001 and grad_err < 0.005 and cos > 0.999):
        raise SystemExit("Parity check failed")


if __name__ == "__main__":
    main()
