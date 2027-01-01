"""The tests of the two nets that read something else than a shape: inpaint and palette.

    python research/controlnet/evaluate_inputs.py draw inpaint --control inpaint-1.safetensors inpaint-2.safetensors --out my-test
    python research/controlnet/evaluate_inputs.py score inpaint my-test
    python research/controlnet/evaluate_inputs.py table inpaint my-test
    python research/controlnet/evaluate_inputs.py table inpaint          # our own test, from scores-inputs.npz

The same for palette. `draw --tuning` takes the subjects that the strength is chosen on, and several --strengths. The files
are my-test.npz (drawings), my-test.json (what was asked) and my-test-scores.npz. `score` downloads SigLIP.

  inpaint  14 characters, each with 8 new kinds of headwear and, in place of a sword, 8 new items in its hand. Every method
           gets the same sprite, area, prompt and noise. Free method: RePaint, research/diffedit's redraw
  palette  36 subjects in 8 palettes. Free method: the colours named in the prompt. generate.py's palette lock is shown too
"""
import argparse
import json
import sys
from pathlib import Path

import controlnet as C
import evaluate_controlnet as E
import maps as M
import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / name) for name in ("factorized-diffusion", "diffedit")]
import diffedit as D  # noqa: E402
import generate as G  # noqa: E402
from draw_controlnet import keep_rest  # noqa: E402
from palette import PaletteHook, oklab, parse_palette  # noqa: E402

CHARACTERS = ["knight in silver armour", "farmer in blue overalls", "woman in a red dress", "pirate captain", "ninja in black",
              "skeleton", "green zombie", "old man with a long white beard", "princess in a pink gown", "viking warrior",
              "green goblin", "brown bear", "robot", "monk in a brown robe"]
TUNING_CHARACTERS = ["archer in a green tunic", "blue alien", "vampire", "girl in a yellow raincoat", "orc", "white rabbit",
                     "samurai", "mummy"]
HEADWEAR = ["golden crown", "red top hat", "blue wizard hat", "straw hat", "viking helmet with horns", "green hood",
            "flower crown", "white chef hat"]
ITEMS = ["wooden bow", "golden trident", "battle axe", "burning torch", "blue round shield", "magic staff with a purple crystal",
         "green book", "bouquet of yellow flowers"]
FIXED = ["strawberry, front view", "banana, side view", "pumpkin, front view", "carrot, side view", "frog, side view",
         "lemon, side view", "tomato, front view", "flamingo, side view"]   # subjects with a colour of their own
TUNING_SUBJECTS = ["dragon, side view", "cat, side view", "sword, side view", "teapot, side view", "mushroom, front view", "house, front view",
                   "car, side view", "treasure chest, three-quarter view", "horse, side view", "robot, front view", "tree, front view", "crown, front view"]
PALETTES = {   # the colours, and how the prompt names them
    "four greens": ("#0f380f,#306230,#8bac0f,#9bbc0f", "in shades of green"),
    "ice": ("#0b1d3a,#1f4e8c,#4f9bd9,#a9dcf5,#ffffff", "in dark blue, light blue and white"),
    "greys": ("#0a0a0a,#3c3c3c,#787878,#b9b9b9,#f5f5f5", "in black, grey and white"),
    "fire": ("#1a0a0a,#6b1010,#c42b1c,#f26b21,#f9b233,#fff1b8", "in dark red, orange and yellow"),
    "royal": ("#140a24,#2e1457,#52249a,#8a4fd0,#6b4a10,#b9891f,#f2c84b,#fff3c4", "in purple and gold"),
    "candy": ("#3a2340,#a34a7a,#f07fb0,#ffb8d2,#ffe3ec,#3f8f7c,#7fd1b9,#c4f0e0,#fff6dc,#f4d9a8", "in pink, mint green and cream"),
    "desert": ("#1f1410,#4a2c1a,#7a4a28,#a8713c,#d2a066,#eccf9a,#fbeed0,#0f4a4a,#1f7f7a,#5cb8ab,#8f3b1f,#c9622e", "in brown, tan, teal and rust"),
    "sixteen": ("pico8", "in red, orange, yellow, green, blue, pink, brown and grey"),
}
TUNING_PALETTES = {
    "sepia": ("#1e120a,#5c3a21,#a97c50,#ecd9b0", "in brown and cream"),
    "sea": ("#06202a,#0e4a57,#1b8a8f,#58c9b9,#b9f2dc,#f4fff8", "in dark teal, turquoise and white"),
    "neon": ("#0c0620,#2b0f54,#ff2e97,#ff8ad0,#00e5ff,#8dfcff,#b4ff39,#ffffff", "in hot pink, cyan and lime green"),
    "sunset": ("#1b1030,#3d1e5c,#7a2f74,#b8407a,#e85d6c,#f98b5e,#fdb863,#fedc8c,#fff4cf,#2a4a7f,#5b8fc9,#a8d0ee", "in purple, pink, orange and blue"),
}
SPRITES = 64   # in one pass
SCORES = Path(__file__).with_name("scores-inputs.npz")
STRENGTHS = [0.6, 0.8, 1.0, 1.2]   # tried in our tuning


def everyone(tuning):
    return TUNING_CHARACTERS if tuning else CHARACTERS


def requests(task, tuning=False):
    """What is asked. inpaint: (source prompt, new prompt, character, item, 0 headwear or 1 held item).
    palette: (prompt, prompt with the colours named, subject, palette)."""
    if task == "inpaint":
        out = []
        for c, who in enumerate(everyone(tuning)):
            out += [(f"{who}, front view", f"{who} wearing a {x}, front view", c, i, 0) for i, x in enumerate(HEADWEAR)]
            out += [(f"{who} holding a sword, front view", f"{who} holding a {x}, front view", c, i, 1) for i, x in enumerate(ITEMS)]
        return out
    subjects = TUNING_SUBJECTS if tuning else [f"{s}, {v}" for s, v in E.SUBJECTS] + FIXED
    palettes = TUNING_PALETTES if tuning else PALETTES
    return [(s, "{} {}, {}".format(s.split(", ")[0], words, s.split(", ")[1]), i, j)
            for i, s in enumerate(subjects) for j, (_, words) in enumerate(palettes.values())]


def head_area(sprite):
    """From the top of the canvas to 40% of the sprite's height."""
    area = torch.zeros_like(sprite[:, :1])
    for a, inside in zip(area, M.shape(sprite)[:, 0]):
        rows = inside.any(1).nonzero().flatten()
        top, bottom = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, 32)
        a[:, :top + round(0.4 * (bottom - top))] = 1
    return area


def hand_area(sprite, difference):
    """The left or the right third of the sprite, out to the canvas edge: where the two prompts differ most."""
    area = torch.zeros_like(sprite[:, :1])
    for a, inside, d in zip(area, M.shape(sprite)[:, 0], difference[:, 0]):
        columns = inside.any(0).nonzero().flatten()
        left, right = (int(columns[0]), int(columns[-1]) + 1) if len(columns) else (0, 32)
        third = max(1, round((right - left) / 3))
        if d[:, :left + third].sum() >= d[:, right - third:].sum():
            a[..., :left + third] = 1
        else:
            a[..., right - third:] = 1
    return area


class Drawer:
    def __init__(self, a):
        self.device = G.resolve_device(a.device)
        self.backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), self.device)
        self.steps = self.backend.steps if self.backend.guided else 30
        self.encoder = G.TextEncoder(a.text_encoder, self.device)
        self.nets = [C.load(self.backend.model, f) for f in a.control]
        self.strengths = a.strengths

    def text(self, prompts):
        return self.encoder.encode_many(prompts)

    def sample(self, text, empty, seeds, guide=None):
        return G.sample(self.backend, text, empty, self.steps, 4.0, 0, self.backend.sampler, len(seeds), palette=guide, seeds=seeds)

    def each_net(self, maps):
        """Name of every net at every strength, with its map set."""
        for n, net in enumerate(self.nets, 1):
            for strength in self.strengths:
                net.map, net.strength = maps, strength
                yield f"net-{n}" + (f"@{strength:g}" if len(self.strengths) > 1 else "")
            net.map = None


def draw_inpaint(d, part, noise):
    old, new, who = [r[0] for r, _ in part], [r[1] for r, _ in part], [r[0].split(" holding")[0].split(", ")[0] for r, _ in part]
    (text, empty), (old_text, _), (bare, _) = d.text(new), d.text(old), d.text([f"{w}, front view" for w in who])
    every = tuple(t.expand(len(part), *t.shape[1:]) for t in empty)   # diffedit wants a row for each sprite
    source = D.tidy(d.sample(old_text, empty, [6000 + 100 * r[2] + 10 * r[4] + k for r, k in part]))
    held = torch.tensor([r[4] for r, _ in part], device=d.device).bool()
    area = head_area(source)
    if held.any():
        where = D.difference(d.backend, source, bare, old_text, every, [7000 + 100 * r[2] + k for r, k in part])
        area = torch.where(held[:, None, None, None], hand_area(source, where), area)
    out = {"source": source, "area": area}
    out["repaint"] = D.redraw(d.backend, source, area, text, every, noise, steps=d.steps)
    out["held"] = d.sample(text, empty, noise, keep_rest(source, area))
    out["prompt"] = d.sample(text, empty, noise)
    for name in d.each_net(M.inpaint(source, area)):
        out[name] = d.sample(text, empty, noise, keep_rest(source, area))
        if len(d.strengths) == 1:
            out[name + "-alone"] = d.sample(text, empty, noise)
    for name in out:
        if name not in ("source", "area", "prompt") and not name.endswith("-alone"):
            out[name] = torch.where(area > 0, D.tidy(out[name]), source)
    return out


def draw_palette(d, part, noise, palettes):
    (text, empty), (named, _) = d.text([r[0] for r, _ in part]), d.text([r[1] for r, _ in part])
    colours = [palettes[r[3]] for r, _ in part]
    full = torch.stack([torch.cat([c, c[:1].expand(16 - len(c), -1)]) for c in colours]).to(d.device)   # repeats change nothing
    out = {"prompt": d.sample(text, empty, noise), "named": d.sample(named, empty, noise)}
    for name in d.each_net(M.palette(full)):
        out[name] = d.sample(text, empty, noise)
    locked = torch.zeros_like(out["prompt"])
    for j in sorted({r[3] for r, _ in part}):   # the lock takes one palette at a time
        rows = [n for n, (r, _) in enumerate(part) if r[3] == j]
        some = tuple(t[rows] for t in text)
        locked[rows] = d.sample(some, empty, [noise[n] for n in rows], PaletteHook(palettes[j].to(d.device), t_start=0.5))
    out["lock"] = locked
    return out


@torch.inference_mode()
def draw(a):
    asked, d, done = requests(a.task, a.tuning)[::a.every], Drawer(a), {}
    if {n.kind for n in d.nets} - {a.task}:
        raise SystemExit(f"--control takes nets for {a.task}")
    palettes = [parse_palette(c) for c, _ in (TUNING_PALETTES if a.tuning else PALETTES).values()]
    jobs = [(i, k) for i in range(len(asked)) for k in range(a.seeds)]
    for start in range(0, len(jobs), SPRITES):
        part = [(asked[i], k) for i, k in jobs[start:start + SPRITES]]
        noise = [880021 + 1000 * i + k for i, k in jobs[start:start + SPRITES]]
        found = draw_inpaint(d, part, noise) if a.task == "inpaint" else draw_palette(d, part, noise, palettes)
        for name, x in found.items():
            done.setdefault(name, []).append((x[:, 0] > 0).cpu().numpy() if name == "area" else E.to_bytes(x))
        print(f"{start + len(part)} of {len(jobs)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{a.out}.npz", **{k: np.concatenate(v).reshape(len(asked), a.seeds, *v[0].shape[1:]) for k, v in done.items()})
    Path(f"{a.out}.json").write_text(json.dumps(dict(task=a.task, tuning=a.tuning, every=a.every, strengths=a.strengths, requests=asked)))


def step_across(rgba, area):
    """uint8 [B, 32, 32, 4], bool [B, 32, 32] -> the mean difference (0 to 255, over red, green, blue and transparency) of
    neighbours on the two sides of the area's border, where at least one of them is opaque. 0 if there are none."""
    x, total, count = rgba.astype(np.float32), 0, 0
    for axis in (1, 2):
        n = x.shape[axis] - 1
        a, b = np.take(x, range(n), axis), np.take(x, range(1, n + 1), axis)
        border = np.take(area, range(n), axis) != np.take(area, range(1, n + 1), axis)
        border = border & ((a[..., 3] > 127) | (b[..., 3] > 127))
        total = total + (np.abs(a - b).mean(-1) * border).sum((1, 2))
        count = count + border.sum((1, 2))
    return total / np.maximum(count, 1)


def palette_distance(rgba, colours):
    """OKLab distance of each opaque pixel to the nearest colour, averaged, and the share of the colours that at least 1% of
    the opaque pixels are nearest to."""
    lab, near = oklab(torch.from_numpy(rgba[..., :3].astype(np.float32)) / 255), oklab(colours)
    inside = torch.from_numpy(rgba[..., 3] > 127).flatten(1)
    apart, which = torch.cdist(lab.flatten(1, 2), near[None].expand(len(rgba), -1, -1)).min(-1)
    size = inside.sum(1).clamp(min=1)
    used = (F.one_hot(which, len(colours)) * inside[..., None]).sum(1) >= 0.01 * size[:, None]
    return ((apart * inside).sum(1) / size).numpy(), used.float().mean(1).numpy()


class Judge(E.Judge):
    """SigLIP, with this test's words."""

    def __init__(self, device):
        super().__init__(device)
        self.known = {}

    def best(self, seen, names):
        from transformers import AutoProcessor
        if tuple(names) not in self.known:
            words = AutoProcessor.from_pretrained(E.SIGLIP)(text=[f"pixel art of a {n}" for n in names], padding="max_length", return_tensors="pt")
            self.known[tuple(names)] = self.unit(self.model.get_text_features(**words.to(self.device)))
        return (seen @ self.known[tuple(names)].T).argmax(1).cpu().numpy()

    def look(self, rgba):
        x = torch.from_numpy(np.ascontiguousarray(rgba)).to(self.device).float()
        alpha = x[..., 3:] / 255
        x = ((x[..., :3] * alpha + 255 * (1 - alpha)) / 127.5 - 1).permute(0, 3, 1, 2)
        return self.unit(self.model.get_image_features(pixel_values=x.repeat_interleave(12, 2).repeat_interleave(12, 3).to(self.dtype)))


@torch.inference_mode()
def score(a):
    z, about = dict(np.load(f"{a.out}.npz")), json.loads(Path(f"{a.out}.json").read_text())
    judge, asked, out = Judge(G.resolve_device(a.device)), about["requests"], {}
    seeds = next(iter(z.values())).shape[1]
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in z.items()}
    row = [r for r in asked for _ in range(seeds)]
    for name in [k for k in z if k not in ("source", "area")]:
        x = flat[name]
        seen = torch.cat([judge.look(x[i:i + 64]) for i in range(0, len(x), 64)])
        if a.task == "inpaint":
            who, held = np.array([r[2] for r in row]), np.array([r[4] for r in row]) == 1
            item, people = np.array([r[3] for r in row]), everyone(about["tuning"])
            hats = judge.best(seen, [f"character wearing a {h}" for h in HEADWEAR])
            hands = judge.best(seen, [f"character holding a {h}" for h in ITEMS])
            new = np.where(held, hands, hats) == item
            right = judge.best(seen, people) == who
            old = judge.best(seen, [f"character holding a {h}" for h in [*ITEMS, "sword"]]) == len(ITEMS)
            found = {"success": new & right, "item": new, "character": right, "restored": np.where(held, old, np.nan)}
            kept, inside = ~flat["area"], flat["area"]
            off = np.abs(x.astype(int) - flat["source"].astype(int))
            found["changed"] = (off.mean(-1) * inside).sum((1, 2)) / inside.sum((1, 2)).clip(1)   # of the new part, 0 to 255
            if name.endswith("-alone"):
                found["kept"] = ((off.max(-1) <= 8) & kept).sum((1, 2)) / kept.sum((1, 2)).clip(1)
            elif name != "prompt":
                found["join"] = step_across(x, flat["area"])
        else:
            palettes = [parse_palette(c) for c, _ in (TUNING_PALETTES if about["tuning"] else PALETTES).values()]
            subjects = list(dict.fromkeys(r[0].split(", ")[0] for r in asked))
            which = np.array([subjects.index(r[0].split(", ")[0]) for r in row])
            pairs = [palette_distance(x[i:i + 1], palettes[r[3]]) for i, r in enumerate(row)]
            found = {"distance": np.concatenate([p[0] for p in pairs]), "used": np.concatenate([p[1] for p in pairs]), "subject": judge.best(seen, subjects) == which}
        for what, v in found.items():
            out[f"{name}/{what}"] = np.asarray(v, np.float32).reshape(-1, seeds)
    if a.task == "inpaint":
        out["source/join"] = step_across(flat["source"], flat["area"]).reshape(-1, seeds).astype(np.float32)
    np.savez_compressed(f"{a.out}-scores.npz", **out)
    table(a)


def interval(values, who, rng_seed=0):
    """Mean and 95% bootstrap interval over the subjects; all requests and seeds of a subject move together."""
    per = np.array([np.nanmean(values[who == w]) for w in np.unique(who)])
    picks = np.random.default_rng(rng_seed).integers(0, len(per), (10000, len(per)))
    return per.mean(), *np.percentile(per[picks].mean(1), [2.5, 97.5])


def verdict(task, gains):
    """The rule, fixed before the test. gains: for each training, {score: (mean, low, high) of net minus free method}."""
    above, below = (lambda g: g[1] > 0), (lambda g: g[2] < 0)
    if task == "inpaint":
        if all(above(g["success"]) and not above(g["join"]) for g in gains):
            return "better than the free method"
        if all(below(g["join"]) and not below(g["success"]) for g in gains):
            return "joins better, no clear cost"
    else:
        if all(below(g["distance"]) and above(g["subject"]) for g in gains):
            return "better than naming the colours"
        if all(below(g["distance"]) and not below(g["subject"]) for g in gains):
            return "closer colours, no clear cost"
    return "not better"


def results(task, asked, scores, only=None):
    """{method: {score: interval, score + "_gain": interval}} and the verdict. only: a mask over the requests."""
    who, free, out = np.array([r[2] for r in asked]), {"inpaint": "repaint", "palette": "named"}[task], {}
    rows = np.ones(len(asked), bool) if only is None else np.asarray(only)
    for key, v in scores.items():
        name, what = key.split("/")
        if np.isnan(v[rows]).all():
            continue
        some = rows & ~np.isnan(v).all(1)
        entry = out.setdefault(name, {})
        entry[what] = interval(v[some], who[some])
        if name != free and f"{free}/{what}" in scores and name != "source":
            entry[what + "_gain"] = interval((v - scores[f"{free}/{what}"])[some], who[some])
    nets = [{k[:-5]: v for k, v in e.items() if k.endswith("_gain")} for n, e in out.items() if n.startswith("net-") and not n.endswith("-alone")]
    return out, verdict(task, nets)


def best_strength(task, asked, scores, strengths):
    """inpaint: the highest success. palette: the lowest distance among the strengths whose subjects aren't clearly fewer than
    with the colours named, or else the most right subjects. A tie goes to the strength nearest 1."""
    found, _ = results(task, asked, scores)
    nets = {s: found[f"net-1@{s:g}"] for s in strengths}
    if task == "inpaint":
        return max(strengths, key=lambda s: (nets[s]["success"][0], -abs(s - 1)))
    fine = [s for s in strengths if nets[s]["subject_gain"][2] >= 0]
    if fine:
        return min(fine, key=lambda s: (nets[s]["distance"][0], abs(s - 1)))
    return max(strengths, key=lambda s: (nets[s]["subject"][0], -abs(s - 1)))


def published(task, run):
    """Our scores of one run (turbo, regular, or tuning: the choice of the strength, on Turbo), and what was asked."""
    found = {k.split("/", 2)[2]: v.astype(np.float32) for k, v in np.load(SCORES).items() if k.startswith(f"{run}/{task}/")}
    tuning = run == "tuning"
    return dict(task=task, tuning=tuning, strengths=STRENGTHS if tuning else [1.0], requests=requests(task, tuning)), found


def table(a):
    if a.out:
        return print_table(a.task, json.loads(Path(f"{a.out}.json").read_text()), dict(np.load(f"{a.out}-scores.npz")))
    for run in ("turbo", "regular", "tuning"):
        print(f"\n=== {run} ===")
        print_table(a.task, *published(a.task, run))


def print_table(task, about, scores):
    asked = about["requests"]
    parts = {"all": None}
    if task == "inpaint":
        parts |= {"headwear": [r[4] == 0 for r in asked], "held items": [r[4] == 1 for r in asked]}
    elif not about["tuning"]:
        parts |= {"subjects with a fixed colour": [r[2] >= len(E.SUBJECTS) for r in asked]}
    for part, only in parts.items():
        found, text = results(task, asked, scores, only)
        print(f"\n{task}, {part}" + (f": {text}" if only is None and not about["tuning"] else ""))
        for name, entry in found.items():
            for what, (mean, low, high) in entry.items():
                if not what.endswith("_gain"):
                    gain = entry.get(what + "_gain")
                    print(f"  {name:14s} {what:10s} {mean:8.3f} ({low:.3f} to {high:.3f})" + ("   minus free method {:+.3f} ({:+.3f} to {:+.3f})".format(*gain) if gain else ""))
    if len(about["strengths"]) > 1:
        print("strength:", "%g" % best_strength(task, asked, scores, about["strengths"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw")
    d.add_argument("task", choices=("inpaint", "palette"))
    d.add_argument("--control", nargs="+", required=True, help="one net for each training")
    d.add_argument("--strengths", type=float, nargs="+", default=[1.0])
    d.add_argument("--seeds", type=int, default=4)
    d.add_argument("--tuning", action="store_true", help="the subjects that the strength is chosen on")
    d.add_argument("--every", type=int, default=1, help="only every N-th request, for a quick look")
    d.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    d.add_argument("--text-encoder", default="prism-60m")
    d.add_argument("--out", type=Path, required=True)
    for name in ("score", "table"):
        s = sub.add_parser(name)
        s.add_argument("task", choices=("inpaint", "palette"))
        s.add_argument("out", type=Path, nargs="?" if name == "table" else None, help="without it, table prints our own test" if name == "table" else None)
    for q in sub.choices.values():
        q.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    {"draw": draw, "score": score, "table": table}[a.command](a)


if __name__ == "__main__":
    main()
