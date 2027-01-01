"""Measure what each LoRA does on the same noisy sprites, and save how alike they are.

    python research/functional-atlas/capture.py --out runs/atlas                                       # all 59 LoRAs
    python research/functional-atlas/capture.py --out runs/small --loras gold ice film silhouette --subjects 8 --seeds 1

The base model draws every subject (Regular, 30 Heun steps, guidance 4) and its noisy sprites are kept at 6 noise levels.
The base model and every LoRA then predict the finished sprite from those same noisy sprites. LoRAs never steer the
drawing, so all are measured on the same inputs. Predictions run in fp32: at the lowest noise level the rounding of bf16
is about as large as the effect. LoRAs, base model and text encoder download on first use.
"""
import argparse
import json
from pathlib import Path

import atlas
import numpy as np
import torch

import generate as G
import solstice_hub

STEPS, INDICES = 30, (0, 6, 12, 18, 24, 28)
TIMES = [torch.linspace(1, 0, STEPS + 1)[i].item() for i in INDICES]


class Backend(G.TorchBackend):
    """The Regular model in fp32, whose LoRAs can be swapped."""

    def __init__(self, device):
        super().__init__(solstice_hub.checkpoint("pytorch/d62-1224/teacher.safetensors"), device)
        self.clean = {k: v.clone() for k, v in self.model.state_dict().items()}

    def _forward(self, x, tt, pool, tokens, mask, w, sc):
        return self.model(x, tt, pool, tokens, mask, w, sc=sc).float()

    def use(self, *files):
        self.model.load_state_dict(self.clean)
        self.model.cpu()
        for f in files:
            G.merge_lora(self.model, f)
        self.model.to(self.device)


class Recorder:
    """Stands in for the base model while generate.sample() draws, and keeps the inputs of the chosen steps."""
    guided, self_cond = False, True

    def __init__(self, base, condition):
        self.base, self.device, self.condition, self.calls, self.kept = base, base.device, condition, 0, []

    def call(self, x, t, condition, guidance, sc=None):
        v = self.base.call(x, t, condition, guidance, sc)
        if condition[0] is self.condition[0]:   # not the empty prompt of classifier-free guidance
            if self.calls % 2 == 0 and self.calls // 2 in INDICES:   # Heun: the first of a step's two calls
                self.kept.append((x.cpu(), (torch.zeros_like(x) if sc is None else sc).cpu()))
            self.calls += 1
        return v


@torch.inference_mode()
def record(base, plain, empty, subject, seeds, batch=64):
    """(noisy sprites, self-conditioning inputs), each [levels, sprites, 4, 32, 32]."""
    parts = []
    for i in range(0, len(seeds), batch):
        part = seeds[i:i + batch]
        condition = tuple(c[subject[i:i + batch]] for c in plain)
        recorder = Recorder(base, condition)
        G.sample(recorder, condition, tuple(c.expand(len(part), *c.shape[1:]) for c in empty), STEPS, 4.0, 0, "heun",
                 len(part), seeds=part)
        parts.append([torch.stack(z) for z in zip(*recorder.kept)])
    return tuple(torch.cat(z, 1) for z in zip(*parts))


@torch.inference_mode()
def predict(model, states, condition, subject, batch=64):
    """The model's guess at every finished sprite, [levels x sprites, 4, 32, 32]."""
    out = []
    for t, x, sc in zip(TIMES, *states):
        for i in range(0, len(subject), batch):
            a, b = x[i:i + batch].to(model.device), sc[i:i + batch].to(model.device)
            out.append((a - t * model.call(a, t, tuple(c[subject[i:i + batch]] for c in condition), 4.0, b)).cpu())
    return torch.cat(out)


def encode(encoder, prompts):
    parts = [encoder.encode_many(prompts[i:i + 64]) for i in range(0, len(prompts), 64)]
    return tuple(torch.cat(z) for z in zip(*(c for c, _ in parts))), parts[0][1]


def setup(loras, subjects, seeds_each, text_encoder, device):
    """What capture.py and stack.py share: the encoder, the prompts' embeddings, the base model and the noisy sprites."""
    subject = [i for i in range(len(subjects)) for _ in range(seeds_each)]
    seeds = [50000 + 100 * i + j for i in range(len(subjects)) for j in range(seeds_each)]
    encoder = G.TextEncoder(text_encoder, device)
    plain, empty = encode(encoder, subjects)
    triggered = [encode(encoder, [f"{e['trigger']}, {s}" for s in subjects])[0] for e in loras]
    base = Backend(device)
    return encoder, plain, triggered, base, record(base, plain, empty, subject, seeds), subject


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--loras", nargs="+", help="ids from loras.json (default: all)")
    p.add_argument("--subjects", type=int, help="use the first N subjects (default: all 44)")
    p.add_argument("--seeds", type=int, default=2, help="starting noises per subject (default 2)")
    p.add_argument("--text-encoder", default="t5gemma", help="default t5gemma, as in the test; prism-60m is the smaller one")
    p.add_argument("--no-earlier", action="store_true", help="skip the earlier versions of the same LoRAs")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    device, loras = G.resolve_device(a.device), atlas.read_loras(a.loras)
    subjects = (atlas.HERE / "subjects.txt").read_text().splitlines()[:a.subjects]
    files = [atlas.fetch(e) for e in loras]
    earlier = [None if a.no_earlier or "earlier" not in e else atlas.fetch(e, e["earlier"]) for e in loras]
    encoder, plain, triggered, base, states, subject = setup(loras, subjects, a.seeds, a.text_encoder, device)
    del encoder
    adapted = Backend(device)
    y0 = predict(base, states, plain, subject)
    rows = {k: [] for k in ("F", "T", "D", "U")}
    before, sizes = {}, []
    for i, (e, condition) in enumerate(zip(loras, triggered)):
        y1 = predict(base, states, condition, subject)
        adapted.use(files[i])
        y2, u = predict(adapted, states, condition, subject), predict(adapted, states, plain, subject) - y0
        left = atlas.perp(y2 - y1, y1 - y0)
        for k, v in dict(F=left, T=y2 - y0, D=y1 - y0, U=u).items():
            rows[k].append(atlas.unit(v))
        sizes.append([v.square().mean().sqrt().item() for v in (y2 - y0, u)])
        if earlier[i]:
            adapted.use(earlier[i])
            before[i] = atlas.unit(atlas.perp(predict(adapted, states, condition, subject) - y1, y1 - y0))
        print("measured", e["id"], flush=True)
    rows = {k: torch.stack(v) for k, v in rows.items()}
    out = {k: atlas.likeness(v) for k, v in rows.items()}   # F behaviour, T with the prompt's part, D the words, U untriggered
    level = np.repeat(np.arange(len(TIMES)), len(subject))
    odd = np.tile(np.array(subject) % 2, len(TIMES)).astype(bool)
    for name, keep in dict(half_1=~odd, half_2=odd, **{f"level_{k}": level == k for k in range(len(TIMES))}).items():
        if keep.any():
            out[f"F_{name}"] = atlas.likeness(rows["F"], keep)
    parts = [atlas.factors(f) for f in files]
    out["W"] = atlas.weight_likeness(parts)
    out["E"] = atlas.direction_likeness(torch.stack([c[2].cpu() - plain[2].cpu() for c in triggered]))
    out["sizes"] = np.array(sizes)
    versions = []   # LoRA, likeness of its earlier version in behaviour and weights, how many other LoRAs are closer to that
    for i, y in before.items():
        old = atlas.factors(earlier[i])
        size = atlas.weight_dot(old, old) ** 0.5
        f = np.array([(r.float() * y.float()).sum(1).mean().item() for r in rows["F"]])
        w = np.array([atlas.weight_dot(x, old) / (atlas.weight_dot(x, x) ** 0.5 * size) for x in parts])
        versions.append([i, f[i], w[i], (f > f[i]).sum(), (w > w[i]).sum()])
    out["versions"] = np.array(versions).reshape(-1, 5)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "atlas.npz", ids=[e["id"] for e in loras], groups=[e["group"] for e in loras], **out)
    (a.out / "plan.json").write_text(json.dumps(dict(subjects=subjects, seeds=a.seeds, text_encoder=a.text_encoder), indent=1))


if __name__ == "__main__":
    main()
