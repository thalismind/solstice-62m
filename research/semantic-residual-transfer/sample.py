"""Draw a comparison sheet: base prompt, stronger words, a blend of other LoRAs, the network, and the real LoRA.

    python research/semantic-residual-transfer/sample.py --captures runs/srt/captures --nets runs/srt/nets \
        --lora spectral --out spectral.png

Columns are eight test subjects; every row starts from the same noise. The network used for the "SRT" rows is the one
that never saw the LoRA. The last rows are the network that did, and the LoRA itself. --nets can be left out.
"""
import argparse
from pathlib import Path

import baselines
import srt
import torch
from capture import Backend
from network import ResidualNet, correct

import generate as G

SUBJECTS = ("teapot", "dragon", "helmet", "key", "shield", "knight", "crown", "chair")


def at_time(values, t):
    """A per-noise-level value at time t, on a straight line between the captured levels."""
    times = srt.TIMES
    if t <= times[-1]:
        return values[-1]
    k = max(i for i, s in enumerate(times) if s >= t - 1e-9)
    if k == len(times) - 1:
        return values[-1]
    f = (times[k] - t) / (times[k] - times[k + 1])
    return values[k] * (1 - f) + values[k + 1] * f


class Steered:
    """The base model with a correction added to every prediction of the finished sprite. `correction(x, t, y0, d)`."""
    guided, self_cond = False, True

    def __init__(self, base, plain, edited, correction):
        self.base, self.device, self.plain, self.edited, self.correction = base, base.device, plain, edited, correction

    def call(self, x, t, condition, guidance, sc=None):
        v1 = self.base.call(x, t, condition, guidance, sc)
        if condition[0] is not self.edited[0]:   # the empty prompt of classifier-free guidance
            return v1
        v0 = self.base.call(x, t, self.plain, guidance, sc)
        return v1 - self.correction(x, t, x - t * v0, t * (v0 - v1)) / t


def stronger_words(times):
    return lambda x, t, y0, d: (times - 1) * d


def network(path, plain, edited, strength, device):
    saved = torch.load(path, weights_only=True)
    net = ResidualNet(saved["width"], text_dim=saved["text_dim"]).to(device).eval()
    net.load_state_dict(saved["state"])
    change = edited[2] - plain[2]

    def correction(x, t, y0, d):
        def rows(value):
            return at_time(value, t).to(device).expand(len(x))
        inputs = (x, d, y0, torch.full((len(x),), t, device=device), plain[2], change)
        h = correct(net, inputs, rows(saved["residual_size"] * saved["gain"]), rows(saved["d_size"]))
        return strength * h
    return correction


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--nets", type=Path)
    p.add_argument("--lora", required=True, help="an id from loras.json that was captured")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS)
    p.add_argument("--seed", type=int, default=777000)
    p.add_argument("--steps", type=int, default=srt.STEPS)
    p.add_argument("--scale", type=int, default=4, help="enlarge each sprite this many times (default 4)")
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    device, c = G.resolve_device(a.device), srt.Captures(a.captures)
    if a.lora not in c.names:
        p.error(f"--lora {a.lora} is not in {a.captures}")
    index, count = c.names.index(a.lora), len(a.subjects)
    encoder = G.TextEncoder(a.text_encoder, device)
    plain, empty = encoder.encode_many(list(a.subjects))
    edited, _ = encoder.encode_many([f"{c.loras[index]['trigger']}, {s}" for s in a.subjects])
    base, changed = Backend(device), Backend(device)
    rows = {}

    @torch.inference_mode()
    def draw(label, backend):
        rows[label] = G.sample(backend, edited, empty, a.steps, 4.0, 0, "heun", count,
                               seeds=[a.seed + i for i in range(count)])
        print("drew", label, flush=True)

    def steer(label, correction):
        draw(label, Steered(base, plain, edited, correction))

    draw("base prompt", base)
    steer("stronger D x2", stronger_words(2))
    steer("stronger D x4", stronger_words(4))
    others = [i for i, f in enumerate(c.families) if f != c.families[index]]
    if others:   # weights exp(5 cos), overall 0.75: what baselines.py settles on for the weighted average
        weight = torch.softmax(5 * baselines.text_similarity(c)[index, others], 0) * 0.75
        changed.model.load_state_dict(changed.clean)
        changed.model.cpu()
        for i, w in zip(others, weight.tolist()):
            G.merge_lora(changed.model, srt.fetch(c.loras[i]), w)
        changed.model.to(device)
        draw("blend of others", changed)
    for path in sorted(a.nets.glob("net-*.pt")) if a.nets else ():
        if a.lora in torch.load(path, weights_only=True)["held"]:
            for strength in (1, 2):
                steer(f"SRT x{strength}", network(path, plain, edited, strength, device))
    if a.nets and (a.nets / "net-all.pt").exists():
        steer("net trained on it", network(a.nets / "net-all.pt", plain, edited, 1, device))
    changed.use(srt.fetch(c.loras[index]))
    draw("real LoRA", changed)
    sheet(rows, a.subjects, a.scale).save(a.out)
    print("saved", a.out)
    return rows


def sheet(rows, subjects, scale):
    from PIL import Image, ImageDraw
    cell, left, top = 32 * scale + 4, 130, 18
    image = Image.new("RGB", (left + cell * len(subjects), top + cell * len(rows)), (24, 28, 48))
    write = ImageDraw.Draw(image)
    for i, s in enumerate(subjects):
        write.text((left + i * cell + 4, 4), s, fill="white")
    for j, (label, x) in enumerate(rows.items()):
        write.text((6, top + j * cell + cell // 2 - 6), label, fill="white")
        for i, picture in enumerate(x):
            sprite = G.to_image(picture[None]).resize((32 * scale,) * 2, Image.Resampling.NEAREST)
            image.paste(sprite, (left + i * cell, top + j * cell), sprite)
    return image


if __name__ == "__main__":
    main()
