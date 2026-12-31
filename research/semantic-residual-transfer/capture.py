"""Record what each LoRA changes, on the same noisy sprites.

    python research/semantic-residual-transfer/capture.py --out runs/srt/captures                    # everything
    python research/semantic-residual-transfer/capture.py --out runs/srt/small --subjects 10 --seeds 1 \
        --loras gold ice spectral                                                                    # a quick look

The base model draws every subject (Regular model, 30 Heun steps, guidance 4) and its noisy sprites are kept at 8 noise
levels. The base model and each LoRA then predict the finished sprite from those same noisy sprites. LoRAs never steer
the drawing, so every LoRA is measured on the same inputs. Predictions run in fp32: at the lowest noise level the
rounding of bf16 is about as large as the effect. LoRAs, base model and text encoder download on first use. A stopped
run continues where it was.
"""
import argparse
import json
from pathlib import Path

import srt
import torch

import generate as G
import solstice_hub


class Backend(G.TorchBackend):
    """The Regular model in fp32, whose LoRA can be swapped."""

    def __init__(self, device):
        super().__init__(solstice_hub.checkpoint("pytorch/d62-1224/teacher.safetensors"), device)
        self.clean = {k: v.clone() for k, v in self.model.state_dict().items()}

    def _forward(self, x, tt, pool, tokens, mask, w, sc):
        return self.model(x, tt, pool, tokens, mask, w, sc=sc).float()

    def use(self, lora):
        self.model.load_state_dict(self.clean)
        G.merge_lora(self.model.cpu(), lora)
        self.model.to(self.device)


class Recorder:
    """Stands in for the base model while generate.sample() draws, and keeps the inputs of the chosen steps."""
    guided, self_cond = False, True

    def __init__(self, base, condition):
        self.base, self.device, self.condition = base, base.device, condition
        self.calls, self.kept = 0, []

    def call(self, x, t, condition, guidance, sc=None):
        v = self.base.call(x, t, condition, guidance, sc)
        if condition[0] is self.condition[0]:   # not the empty prompt of classifier-free guidance
            if self.calls % 2 == 0 and self.calls // 2 in srt.INDICES:   # Heun: the first of a step's two calls
                self.kept.append((x.cpu(), (torch.zeros_like(x) if sc is None else sc).cpu(), (x - t * v).cpu()))
            self.calls += 1
        return v


def rows_of(condition, index):
    return tuple(c[index] for c in condition)


@torch.inference_mode()
def capture_states(base, plain, empty, subject, seeds, batch):
    """{x, sc, y0}, each [steps, rows, 4, 32, 32]."""
    parts = []
    for i in range(0, len(seeds), batch):
        condition = rows_of(plain, subject[i:i + batch])
        recorder = Recorder(base, condition)
        n = len(seeds[i:i + batch])
        unconditional = tuple(c.expand(n, *c.shape[1:]) for c in empty)
        G.sample(recorder, condition, unconditional, srt.STEPS, 4.0, 0, "heun", n, seeds=seeds[i:i + batch])
        parts.append([torch.stack(z) for z in zip(*recorder.kept)])
        print(f"drew {i + n} of {len(seeds)} sprites", flush=True)
    return {k: torch.cat(z, 1) for k, z in zip(("x", "sc", "y0"), zip(*parts))}


@torch.inference_mode()
def predict(model, states, k, condition, subject, batch):
    """The model's guess at the finished sprite for every row at INDICES[k]."""
    out, t = [], srt.TIMES[k]
    for i in range(0, len(subject), batch):
        x, sc = (states[key][k][i:i + batch].to(model.device) for key in ("x", "sc"))
        out.append((x - t * model.call(x, t, rows_of(condition, subject[i:i + batch]), 4.0, sc)).cpu())
    return torch.cat(out)


def save(path, obj):
    torch.save(obj, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--loras", nargs="+", help="ids from loras.json (default: all)")
    p.add_argument("--subjects", type=int, help="use the first N subjects (default: all 128)")
    p.add_argument("--seeds", type=int, default=4, help="starting noises per subject (default 4)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--text-encoder", default="prism-60m")
    a = p.parse_args(argv)
    device = G.resolve_device(a.device)
    loras, subjects = srt.read_loras(a.loras), srt.read_subjects(a.subjects)
    subject = [i for i in range(len(subjects)) for _ in range(a.seeds)]
    seeds = [10000 + 1000 * i + j for i in range(len(subjects)) for j in range(a.seeds)]
    plan = dict(loras=loras, subjects=subjects, subject=subject, seeds=seeds, text_encoder=a.text_encoder)
    a.out.mkdir(parents=True, exist_ok=True)
    file = a.out / "plan.json"
    if file.exists() and json.loads(file.read_text()) != json.loads(json.dumps(plan)):
        raise SystemExit(f"{a.out} holds captures with other settings: choose another --out")
    file.write_text(json.dumps(plan, indent=1) + "\n")

    encoder = G.TextEncoder(a.text_encoder, device)

    def encode(prompts):
        parts = [encoder.encode_many(prompts[i:i + 64]) for i in range(0, len(prompts), 64)]
        return tuple(torch.cat(z) for z in zip(*(c for c, _ in parts))), parts[0][1]

    names = [s for s, _ in subjects]
    plain, empty = encode(names)
    edited = [encode([f"{e['trigger']}, {s}" for s in names])[0] for e in loras]
    save(a.out / "text.pt", dict(plain=plain[2].cpu(), change=torch.stack([c[2].cpu() - plain[2].cpu() for c in edited])))
    base = Backend(device)
    if not (a.out / "states.pt").exists():
        save(a.out / "states.pt", capture_states(base, plain, empty, subject, seeds, a.batch))
    states = torch.load(a.out / "states.pt", weights_only=True)
    adapted = Backend(device)
    for entry, condition in zip(loras, edited):
        todo = [k for k, i in enumerate(srt.INDICES) if not (a.out / f"{entry['id']}-{i}.pt").exists()]
        if not todo:
            continue
        adapted.use(srt.fetch(entry))
        for k in todo:
            words = predict(base, states, k, condition, subject, a.batch)
            lora = predict(adapted, states, k, condition, subject, a.batch)
            save(a.out / f"{entry['id']}-{srt.INDICES[k]}.pt",
                 dict(D=(words - states["y0"][k]).half(), R=(lora - words).half()))
        print("captured", entry["id"], flush=True)


if __name__ == "__main__":
    main()
