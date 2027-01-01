"""SRT on styles that have no LoRA: draw them, measure them, and make the sheets.

    python research/semantic-residual-transfer/remix.py draw    --net runs/srt/nets/net-all.pt --out runs/srt/remix
    python research/semantic-residual-transfer/remix.py measure --out runs/srt/remix
    python research/semantic-residual-transfer/remix.py sheet   --out runs/srt/remix

The styles, subjects and seeds are in remix.json. None of the subjects is in subjects.txt. Five arms share every prompt
("jade, frog") and starting noise: the plain prompt, the words' own effect two and four times as strong, and the network
at normal and double strength. --model turbo draws with Turbo 20-step instead of Regular. `measure` needs SigLIP
(downloads on first use); everything it reports is explained in the README.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sample as S
import srt
import torch

import generate as G
import solstice_hub

PLAN = json.loads((srt.HERE / "remix.json").read_text())
STYLES, SUBJECTS, SEEDS = PLAN["styles"], PLAN["subjects"], PLAN["seeds"]
ARMS = ("base prompt", "stronger D x2", "stronger D x4", "SRT x1", "SRT x2")
MODELS = {"regular": ("teacher", 30, "heun"), "turbo": ("student-20-step", 20, "euler")}
SIGLIP = "google/siglip-so400m-patch14-384"


def arm_model(name, base, plain, edited, net):
    """The model that draws one arm."""
    if name == "base prompt":
        return base
    kind, times = name.rsplit(" x", 1)
    correction = (S.stronger_words(int(times)) if kind == "stronger D" else
                  S.network(net, plain, edited, int(times), base.device))
    model = S.Steered(base, plain, edited, correction)
    model.guided, model.self_cond = base.guided, base.self_cond   # Turbo has its guidance built in
    return model


def to_array(x):
    return np.stack([np.asarray(i) for i in G.to_images(x)])


@torch.inference_mode()
def draw(a):
    device = G.resolve_device(a.device)
    file, steps, sampler = MODELS[a.model]
    base = G.TorchBackend(solstice_hub.checkpoint(f"pytorch/d62-1224/{file}.safetensors"), device)
    encoder = G.TextEncoder(a.text_encoder, device)
    rows = [(s, i, seed) for s in STYLES for i in SUBJECTS for seed in SEEDS]
    a.out.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        path = a.out / f"{a.model}-{arm.replace(' ', '-')}.npy"
        if path.exists():
            continue
        parts = []
        for at in range(0, len(rows), a.batch):
            part = rows[at:at + a.batch]
            plain, empty = encoder.encode_many([i for _, i, _ in part])
            edited, _ = encoder.encode_many([f"{s['words']}, {i}" for s, i, _ in part])
            model = arm_model(arm, base, plain, edited, a.net)
            parts.append(to_array(G.sample(model, edited, empty, a.steps or steps, 4.0, 0, sampler, len(part),
                                           seeds=[seed for *_, seed in part])))
            print(a.model, arm, at + len(part), "of", len(rows), flush=True)
        np.save(path, np.concatenate(parts).reshape(len(STYLES), len(SUBJECTS), len(SEEDS), 32, 32, 4))


def load(folder, model):
    """{arm: uint8 [styles, subjects, seeds, 32, 32, 4]}"""
    return {arm: np.load(folder / f"{model}-{arm.replace(' ', '-')}.npy") for arm in ARMS}


BORDER = np.ones((32, 32), bool)
BORDER[1:-1, 1:-1] = False


def largest_piece(mask):
    """The share of the opaque pixels that hang together (diagonals count), 0 for an empty sprite."""
    left, best, total = mask.copy(), 0, int(mask.sum())
    while left.any():
        stack, n = [tuple(np.argwhere(left)[0])], 0
        left[stack[0]] = False
        while stack:
            y, x = stack.pop()
            n += 1
            for v in range(max(0, y - 1), min(32, y + 2)):
                for u in range(max(0, x - 1), min(32, x + 2)):
                    if left[v, u]:
                        left[v, u] = False
                        stack.append((v, u))
        best = max(best, n)
    return best / total if total else 0.0


def shape(sprite, plain):
    """How one sprite differs from the plain prompt's sprite of the same seed."""
    a, b = sprite[..., 3] > 0, plain[..., 3] > 0
    both = a & b
    colour = np.sqrt(((sprite[..., :3].astype(float) - plain[..., :3]) ** 2).sum(-1))
    border, pieces = a[BORDER].mean(), largest_piece(a)
    return dict(border=border, filled=border > 0.5,                         # background fill
                outline=both.sum() / max(1, (a | b).sum()),                 # overlap with the plain sprite's outline
                lost=(b & ~a).sum() / max(1, b.sum()), added=(a & ~b).sum() / max(1, (~b).sum()),
                recolour=colour[both].mean() if both.any() else 0.0,        # colour change where both are opaque
                broken=a.mean() < 0.05 or pieces < 0.8)


@torch.inference_mode()
def recognise(sprites, device, batch=64):
    """SigLIP's pick for every sprite: (style right, subject right). The style must beat the other styles and no style
    at all, with the subject given; the subject must beat the other subjects, with the style given."""
    from transformers import AutoModel, AutoProcessor
    processor = AutoProcessor.from_pretrained(SIGLIP)
    model = AutoModel.from_pretrained(SIGLIP, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    model = model.to(device).eval()

    def unit(out):
        out = out if torch.is_tensor(out) else out.pooler_output
        return torch.nn.functional.normalize(out.float(), dim=-1)
    texts = [f"pixel art of a {i}{w}" for w in [*(f", {s['words']}" for s in STYLES), ""] for i in SUBJECTS]
    words = unit(model.get_text_features(**processor(text=texts, padding="max_length", return_tensors="pt").to(device)))
    words = words.reshape(len(STYLES) + 1, len(SUBJECTS), -1)
    flat, scores = torch.from_numpy(sprites.reshape(-1, 32, 32, 4)), []
    for part in flat.split(batch):
        part = part.to(device).float()
        alpha = part[..., 3:] / 255
        picture = ((part[..., :3] * alpha + 255 * (1 - alpha)) / 127.5 - 1).permute(0, 3, 1, 2)   # on white
        picture = picture.repeat_interleave(12, 2).repeat_interleave(12, 3).to(model.dtype)
        scores.append(torch.einsum("bd,wsd->bws", unit(model.get_image_features(pixel_values=picture)), words).cpu())
    scores = torch.cat(scores).reshape(*sprites.shape[:3], len(STYLES) + 1, len(SUBJECTS)).numpy()
    w, s, _ = np.indices(sprites.shape[:3])
    style = np.take_along_axis(scores, s[..., None, None], -1)[..., 0].argmax(-1) == w
    subject = np.take_along_axis(scores, w[..., None, None], -2)[..., 0, :].argmax(-1) == s
    return style, subject


def interval(difference, draws=10000):
    """Mean of [styles, subjects] and its 95% interval, resampling styles and subjects."""
    g = np.random.default_rng(0)
    i = g.integers(0, difference.shape[0], (draws, difference.shape[0]))
    j = g.integers(0, difference.shape[1], (draws, difference.shape[1]))
    means = difference[i[:, :, None], j[:, None, :]].mean((1, 2))
    return [float(difference.mean()), *map(float, np.quantile(means, (0.025, 0.975)))]


KEYS = ("style", "subject", "good", "filled", "border", "outline", "lost", "added", "recolour", "broken")


def measure(a):
    sprites, table = load(a.out, a.model), {}
    for arm in ARMS:
        x, plain = sprites[arm], sprites[ARMS[0]]
        cells = [shape(x[i], plain[i]) for i in np.ndindex(x.shape[:3])]
        m = {k: np.array([float(c[k]) for c in cells]).reshape(x.shape[:3]) for k in cells[0]}
        m["style"], m["subject"] = recognise(x, G.resolve_device(a.device))
        m["good"] = m["style"] & m["subject"] & (m["filled"] == 0) & (m["broken"] == 0)
        table[arm] = {k: np.asarray(m[k], float) for k in KEYS}
    with open(a.out / f"{a.model}-sprites.csv", "w", newline="") as f:
        write = csv.writer(f)
        write.writerow(["style", "subject", "seed", "arm", "style right", "subject right", "good", *KEYS[3:]])
        for arm in ARMS:
            for i, j, k in np.ndindex(*sprites[arm].shape[:3]):
                write.writerow([STYLES[i]["id"], SUBJECTS[j], SEEDS[k], arm,
                                *(round(float(table[arm][key][i, j, k]), 4) for key in KEYS)])
    far = np.array(["near" not in s for s in STYLES])
    out = dict(model=a.model, arms={}, styles={}, against={})
    for arm in ARMS:
        out["arms"][arm] = {k: interval(v[far].mean(2)) for k, v in table[arm].items()}
        out["styles"][arm] = {s["id"]: {k: float(v[i].mean()) for k, v in table[arm].items()} for i, s in enumerate(STYLES)}
    for arm in ARMS[3:]:
        for other in ARMS[:3]:
            out["against"][f"{arm} - {other}"] = {k: interval((table[arm][k] - table[other][k])[far].mean(2)) for k in KEYS}
    (a.out / f"{a.model}-results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{a.model}: the {far.sum()} styles not close to a trained one")
    for arm in ARMS:
        print(f"{arm:14s}", "  ".join(f"{k} {v[0]:.3f}" for k, v in out["arms"][arm].items()))
    for pair, values in out["against"].items():
        print(f"{pair:30s}", "  ".join(f"{k} {values[k][0]:+.3f} ({values[k][1]:+.3f} to {values[k][2]:+.3f})"
                                       for k in ("style", "subject", "good", "filled", "broken")))
    return out


def sheet(a):
    """<model>-sheet.png with the arms named, <model>-blind.png with them shuffled in every column, and its key. With
    --styles, only a small named sheet of those styles and the first seed."""
    from PIL import Image, ImageDraw, ImageFont
    sprites, k, left, head = load(a.out, a.model), a.scale, 150, 44
    chosen = [i for i, s in enumerate(STYLES) if not a.styles or s["id"] in a.styles]
    seeds = SEEDS[:1] if a.styles else SEEDS
    font, cell = ImageFont.load_default(15), 32 * k + 2
    block, columns = head + cell * len(ARMS) + 10, len(SUBJECTS) * len(seeds)
    order = np.random.default_rng(a.shuffle_seed)
    key = [["style", "subject", "seed", *(f"row {c}" for c in "ABCDE")]]
    for blind in (False,) if a.styles else (False, True):
        image = Image.new("RGB", (left + cell * columns, block * len(chosen)), (16, 24, 48))
        write = ImageDraw.Draw(image)
        for place, i in enumerate(chosen):
            style, top = STYLES[i], place * block
            note = f"   (close to a trained style: {style['near']})" if "near" in style else ""
            write.text((6, top + 4), style["words"] + note, font=font, fill="white")
            for r in range(len(ARMS)):
                write.text((6, top + head + r * cell + cell // 2 - 8), "ABCDE"[r] if blind else ARMS[r], font=font,
                           fill="white")
            for c in range(columns):
                j, s = divmod(c, len(seeds))
                if s == 0:
                    write.text((left + c * cell, top + 24), SUBJECTS[j], font=font, fill="white")
                rows = [int(v) for v in order.permutation(len(ARMS))] if blind else range(len(ARMS))
                for r, arm in enumerate(rows):
                    tile = Image.fromarray(sprites[ARMS[arm]][i, j, s], "RGBA").resize((32 * k,) * 2, Image.Resampling.NEAREST)
                    back = Image.new("RGBA", tile.size, (58, 66, 92, 255))
                    back.alpha_composite(tile)
                    image.paste(back.convert("RGB"), (left + c * cell, top + head + r * cell))
                if blind:
                    key.append([style["id"], SUBJECTS[j], SEEDS[s], *(ARMS[v] for v in rows)])
        image.save(a.out / f"{a.model}-{'small' if a.styles else 'blind' if blind else 'sheet'}.png")
    if a.styles:
        return
    with open(a.out / f"{a.model}-blind-key.csv", "w", newline="") as f:
        csv.writer(f).writerows(key)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("draw", "measure", "sheet"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--net", type=Path, help="a network from network.py; net-all.pt is the one trained on every LoRA")
    p.add_argument("--model", choices=MODELS, default="regular")
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--steps", type=int, help="sampling steps (default: the model's own)")
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--styles", nargs="+", choices=[s["id"] for s in STYLES], help="sheet: only these, first seed only")
    p.add_argument("--shuffle-seed", type=int, default=0)
    p.add_argument("--text-encoder", default="prism-60m", help="must be the one the network was trained with")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    if a.step == "draw" and not a.net:
        p.error("draw needs --net")
    return {"draw": draw, "measure": measure, "sheet": sheet}[a.step](a)


if __name__ == "__main__":
    main()
