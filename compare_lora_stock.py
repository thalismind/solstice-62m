"""Compare against an unmodified checkout on the small looped model."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("original", type=Path, help="Root of the unmodified Solstice checkout")
original = p.parse_args().original.resolve()
current = Path(__file__).resolve().parent
if current == original:
    p.error("Use two distinct checkouts")
sys.path.insert(0, str(original))


def load(root, name):
    spec = importlib.util.spec_from_file_location(root.name + "_" + name, root / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cfg = json.loads((original / "tests/toy_distill_config.json").read_text())["constructor"]


def example(root, fast):
    m, t = (load(root, key) for key in ("model", "train_lora"))
    torch.manual_seed(1304)
    model = m.SolsticeGenerator(**cfg).eval().requires_grad_(False)
    for p in model.parameters():
        if p.abs().max() == 0:
            p.normal_(0, 0.1)
    ad = t.add_adapters(model, 4, 4, "all+pix", "attn+mlp", init_b=0.25)
    params = [p for layer in ad.values() for p in (layer.A, layer.B)]
    if fast:
        t.precast_frozen(model)
    opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0)
    hist = []
    amp = {"device_type": "cpu", "dtype": torch.bfloat16}
    for i in range(16):
        x = torch.randn(4, 4, 32, 32)
        times = torch.rand(4)
        tt = times[:, None, None, None]
        target = torch.randn_like(x)
        args = (x, times, torch.randn(4, 16), torch.randn(4, 8, 16), torch.rand(4, 8) > 0.5)
        if root == original:
            with torch.no_grad(), torch.autocast(**amp):
                v0 = model(*args, sc=torch.zeros_like(x))
            estimate = (x - tt * v0.float()).clamp(-1, 1)
            use = torch.rand(4) < 0.5
            sc = torch.where(use[:, None, None, None], estimate, torch.zeros_like(estimate))
            with torch.autocast(**amp):
                pred = model(*args, sc=sc)
        else:
            pred = t.lora_prediction(model, *args, amp, fast_prompt=fast)
        loss = (t.loss_weights(x) * (pred.float() - target).square()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append([loss.item(), norm.item()])
    return torch.tensor(hist), torch.cat([p.detach().flatten() for p in params]), torch.get_rng_state()


base = example(original, False)
for fast in (False, True):
    comp = example(current, fast)
    print(
        "loss and norm history, adapter parameters, RNG state match for",
        "dense" if fast else "off",
        [torch.equal(x, y) for x, y in zip(base, comp)],
    )
    assert all(torch.equal(x, y) for x, y in zip(base, comp))
