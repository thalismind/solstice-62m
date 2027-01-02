"""The test of the rough net: a flat placeholder to a finished sprite.

    python research/controlnet/evaluate_gamedev.py limits --held held.npz --out limits.json      # before any drawing
    python research/controlnet/evaluate_gamedev.py draw rough --tuning --control rough-1.safetensors \\
        --doodle doodle.safetensors --out tune
    python research/controlnet/evaluate_gamedev.py score rough tune --limits limits.json          # writes tune-best.json
    python research/controlnet/evaluate_gamedev.py draw rough --control rough-1.safetensors rough-2.safetensors \\
        --doodle doodle.safetensors --best tune-best.json --held held.npz --out test
    python research/controlnet/evaluate_gamedev.py score rough test --limits limits.json
    python research/controlnet/evaluate_gamedev.py sheets rough test
    python research/controlnet/evaluate_gamedev.py table rough                                    # our own results

--held: sprites with captions that no net was trained on (arrays rgba [N, 32, 32, 4] and captions).
--doodle: the Doodle LoRA, https://huggingface.co/ThalisAI/solstice-doodle-lora. Without it, that free method isn't drawn.

The test: 24 subjects drawn by hand as placeholders (placeholders.py), in their usual and in unusual colours, as they are and
squashed; and the held-out sprites, simplified as in training. With `draw --named`, the prompts also name the placeholder's
colours. Free methods: SDEdit from the placeholder, the same with the Doodle LoRA, and the prompt alone.
"""
import argparse
import json
import sys
from pathlib import Path

import evaluate_controlnet as E
import evaluate_inputs as I
import maps as M
import numpy as np
import placeholders as P
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import generate as G  # the two imports above put the repository on the path
from palette import oklab

STRETCHES = ((1.0, 1.0), (1.15, 0.75))
LEVELS, STRENGTHS = (0.6, 0.7, 0.8, 0.85, 0.9), (0.6, 0.8, 1.0, 1.2)
RIVALS = ("sdedit", "doodle", "prompt")
SPRITES = 64   # in one pass


# --- what is asked -------------------------------------------------------------------------------------------------------

def rough_requests(tuning=False, held=None, named=False):
    """named: the prompts that name the placeholder's colours. [dict]: part, prompt, who (the unit of the intervals), right (the name to recognise), rgba (the placeholder)."""
    out = []
    for n, (prompt, (usual, unusual, shapes)) in enumerate((P.TUNING_ROUGH if tuning else P.ROUGH).items()):
        for c, colours in enumerate((usual, unusual)):
            for s, stretch in enumerate(STRETCHES):
                out.append(dict(part="drawn", prompt=P.NAMED[prompt][c] if named else prompt, who=n, right=prompt.split(", ")[0], colours=c, stretch=s,
                                rgba=P.paint(shapes, colours, stretch)))
    if held is not None:
        given = E.to_bytes(M.rough(E.to_sprites(held["rgba"], "cpu")) * 2 - 1)
        out += [dict(part="held", prompt=str(t), who=1000 + i, right=i, rgba=x) for i, (t, x) in enumerate(zip(held["captions"], given))]
    return out


def names(tuning=False):
    return [p.split(", ")[0] for p in (P.TUNING_ROUGH if tuning else P.ROUGH)]


# --- drawing -------------------------------------------------------------------------------------------------------------

def settings(a):
    """{method: [settings to draw it at]}: all of them for --tuning, else what --best says."""
    if a.tuning:
        return {"net": STRENGTHS, "sdedit": LEVELS, "doodle": LEVELS}
    if not a.best:
        raise SystemExit("--best: give the file that `score` wrote for the --tuning drawings")
    best = {}
    for f in a.best:
        best.update(json.loads(Path(f).read_text()))
    return {k: [v] for k, v in best.items()}


def draw_rough(d, doodle, x, text, empty, noise, chosen, only):
    """Every method on placeholders x [B, 4, 32, 32]. d: an I.Drawer. doodle: a second backend, with the LoRA merged in."""
    sample = lambda backend, **more: G.sample(backend, text, empty, d.steps, 4.0, 0, backend.sampler, len(noise), seeds=noise, **more)
    out = {} if only else {"prompt": sample(d.backend)}
    for name, backend in (("sdedit", d.backend), ("doodle", doodle)):
        for level in chosen[name] if backend is not None else ():
            out[f"{name}@{level:g}"] = sample(backend, init=x, strength=level)
    return out | nets(d, "net", d.nets, M.drawing(x), chosen["net"], sample) if not only else out


def nets(d, name, controls, maps, strengths, sample):
    out = {}
    for n, net in enumerate(controls, 1):
        for strength in strengths:
            net.map, net.strength = maps, strength
            out[(f"{name}-{n}" if name == "net" else name) + f"@{strength:g}"] = sample(d.backend)
        net.map = None
    return out


@torch.inference_mode()
def draw(a):
    held = dict(np.load(a.held)) if a.held else None
    asked = rough_requests(a.tuning, held, a.named)[::a.every]
    d, chosen, done, doodle = I.Drawer(a), settings(a), {}, None
    if {n.kind for n in d.nets} - {"rough"}:
        raise SystemExit("--control takes rough nets")
    if a.doodle:
        doodle = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), d.device, lora=a.doodle, lora_strength=0.6)
    jobs = [(i, k) for i, r in enumerate(asked) for k in range(1 if r["part"] == "held" else a.seeds)]
    for start in range(0, len(jobs), SPRITES):
        part = [(asked[i], k) for i, k in jobs[start:start + SPRITES]]
        noise = [770003 + 1000 * i + k for i, k in jobs[start:start + SPRITES]]   # the same for every method
        text, empty = d.text([r["prompt"] for r, _ in part])
        x = E.to_sprites(np.stack([r["rgba"] for r, _ in part]), d.device)
        found = draw_rough(d, doodle, x, text, empty, noise, chosen, not a.control)
        for name, y in {"given": x, **found}.items():
            done.setdefault(name, []).append(E.to_bytes(y))
        print(f"{start + len(part)} of {len(jobs)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{a.out}.npz", jobs=np.array(jobs), **{k: np.concatenate(v) for k, v in done.items()})
    about = [{k: v for k, v in r.items() if k != "rgba"} for r in asked]
    Path(f"{a.out}.json").write_text(json.dumps(dict(task="rough", tuning=a.tuning, every=a.every, requests=about)))


# --- scores --------------------------------------------------------------------------------------------------------------

def fit(given, drawn):
    """{score: [B]} of two sets of sprites, uint8 [B, 32, 32, 4]: how well the filled shapes agree."""
    a, b = given[..., 3] > 127, drawn[..., 3] > 127
    overlap = (a & b).sum((1, 2)) / np.maximum((a | b).sum((1, 2)), 1)
    box = np.array([np.abs(np.subtract(edges(p), edges(q))).max() for p, q in zip(a, b)])
    return dict(overlap=overlap, outline=E.outline_score(given, drawn), box=box <= 0, box_1=box <= 1)


def edges(inside):
    """Top, bottom, left and right of what is filled: the hitbox."""
    ys, xs = np.nonzero(inside)
    return (ys.min(), ys.max(), xs.min(), xs.max()) if len(ys) else (99, 99, 99, 99)


def colour_distance(given, drawn, cell=4):
    """Mean OKLab distance of the two mean colours in every 4x4 cell that both fill at least a quarter, dark outlines and
    inner lines left out: the right colours in the right places, whatever is drawn inside a cell. [B], 1 if they share no cell."""
    def cells(rgba):
        x = E.to_sprites(rgba, "cpu")
        use = M.shape(x) - M.dark_lines(x)
        lab = oklab(((x[:, :3] + 1) / 2).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        share = F.avg_pool2d(use, cell)
        return F.avg_pool2d(lab * use, cell) / share.clamp(min=1e-6), share >= 0.25
    (p, here), (q, there) = cells(given), cells(drawn)
    both = (here & there).float()[:, 0]
    count = both.sum((1, 2))
    return torch.where(count > 0, ((p - q).norm(dim=1) * both).sum((1, 2)) / count.clamp(min=1), torch.ones(())).numpy()


def detail(rgba, least=0.08):
    """Share of the neighbouring opaque pixels whose colours differ by more than `least` in OKLab. Flat art has little."""
    lab, full = oklab(torch.from_numpy(rgba[..., :3].astype(np.float32)) / 255), torch.from_numpy(rgba[..., 3] > 127)
    total, count = 0, 0
    for dim in (1, 2):
        n = 31
        both = full.narrow(dim, 0, n) & full.narrow(dim, 1, n)
        total = total + (((lab.narrow(dim, 0, n) - lab.narrow(dim, 1, n)).norm(dim=-1) > least) & both).sum((1, 2))
        count = count + both.sum((1, 2))
    return (total / count.clamp(min=1)).numpy()


def dark_edge(rgba):
    """Share of the outline's pixels that are clearly darker than the sprite's own mean (by 0.1 in OKLab lightness)."""
    light = oklab(torch.from_numpy(rgba[..., :3].astype(np.float32)) / 255)[..., 0]
    full = torch.from_numpy((rgba[..., 3] > 127).astype(np.float32))
    ring = M.outline(full[:, None])[:, 0]
    mean = (light * full).sum((1, 2)) / full.sum((1, 2)).clamp(min=1)
    return ((light < mean[:, None, None] - 0.1) * ring).sum((1, 2)).div(ring.sum((1, 2)).clamp(min=1)).numpy()


def limits(a):
    """What counts as kept and as finished, from finished held-out sprites and their own placeholders, before any drawing:
    each limit is the value that 90% of these real pairs reach."""
    held = dict(np.load(a.held))
    real = E.to_bytes(E.to_sprites(held["rgba"], "cpu"))
    flat = E.to_bytes(M.rough(E.to_sprites(real, "cpu")) * 2 - 1)
    other = np.roll(real, 1, 0)
    own = dict(overlap=fit(flat, real)["overlap"], colour=colour_distance(flat, real), detail=detail(real), edge=dark_edge(real))
    found = dict(overlap=np.quantile(own["overlap"], 0.1), colour=np.quantile(own["colour"], 0.9), detail=np.quantile(own["detail"], 0.1), edge=np.quantile(own["edge"], 0.1))
    found = {k: round(float(v), 4) for k, v in found.items()}
    drawn = np.stack([r["rgba"] for r in rough_requests()])
    wrong = dict(overlap=fit(flat, other)["overlap"] >= found["overlap"], colour=colour_distance(flat, other) <= found["colour"],
                 detail=detail(flat) >= found["detail"], edge=dark_edge(flat) >= found["edge"],
                 drawn_detail=detail(drawn) >= found["detail"], drawn_edge=dark_edge(drawn) >= found["edge"])
    wrong["kept"], wrong["finished"] = wrong["overlap"] & wrong["colour"], wrong["detail"] & wrong["edge"]
    wrong["drawn_finished"] = wrong["drawn_detail"] & wrong["drawn_edge"]
    found["wrong"] = {k: round(float(v.mean()), 4) for k, v in wrong.items()}
    found["real"] = {"kept": round(float(((own["overlap"] >= found["overlap"]) & (own["colour"] <= found["colour"])).mean()), 4),
                     "finished": round(float(((own["detail"] >= found["detail"]) & (own["edge"] >= found["edge"])).mean()), 4)}
    a.out.write_text(json.dumps(found, indent=1))
    print(json.dumps(found, indent=1))


def choices(captions, of=16):
    """For each caption, itself and 15 others that start differently, always the same ones."""
    heads, draw = [c.split(",")[0].strip().lower() for c in captions], np.random.default_rng(0)
    out = []
    for i, h in enumerate(heads):
        others = draw.permutation([j for j, o in enumerate(heads) if o != h])
        seen, kept = {h}, []
        for j in others:
            if heads[j] not in seen and len(kept) < of - 1:
                seen.add(heads[j])
                kept.append(int(j))
        out.append([i, *kept])
    return out


@torch.inference_mode()
def score(a):
    z, about = dict(np.load(f"{a.out}.npz")), json.loads(Path(f"{a.out}.json").read_text())
    jobs, asked = z.pop("jobs"), about["requests"]
    judge, out = I.Judge(G.resolve_device(a.device)), {"request": jobs[:, 0], "seed": jobs[:, 1]}
    rows, given = [asked[i] for i in jobs[:, 0]], z["given"]
    limit = json.loads(Path(a.limits).read_text())
    part = np.array([r["part"] for r in rows])
    held = part == "held"
    for name, x in z.items():
        seen = torch.cat([judge.look(x[i:i + 64]) for i in range(0, len(x), 64)])
        right = np.zeros(len(x), bool)
        known = names(about["tuning"])
        right[~held] = judge.best(seen[torch.from_numpy(~held)], known) == np.array([known.index(r["right"]) for r in rows if r["part"] != "held"])
        if held.any():
            right[held] = captions_right(judge, seen[torch.from_numpy(held)], [r["prompt"] for r in rows if r["part"] == "held"])
        found = dict(right=right, **fit(given, x), colour=colour_distance(given, x), detail=detail(x), edge=dark_edge(x),
                     changed=np.abs(x.astype(int) - given.astype(int)).mean((1, 2, 3)))
        found["layout"], found["colours"] = found["overlap"] >= limit["overlap"], found["colour"] <= limit["colour"]
        found["kept"] = found["layout"] & found["colours"]
        found["finished"] = (found["detail"] >= limit["detail"]) & (found["edge"] >= limit["edge"])
        found["success"] = right & found["kept"] & found["finished"]
        for what, v in found.items():
            out[f"{name}/{what}"] = np.asarray(v, np.float32)
    np.savez_compressed(f"{a.out}-scores.npz", **out)
    table(a)


def captions_right(judge, seen, captions):
    from transformers import AutoProcessor
    read, words = AutoProcessor.from_pretrained(E.SIGLIP), []
    for i in range(0, len(captions), 64):
        given = read(text=[f"pixel art of a {c}" for c in captions[i:i + 64]], padding="max_length", truncation=True, return_tensors="pt")
        words.append(judge.unit(judge.model.get_text_features(**given.to(judge.device))))
    near = (seen @ torch.cat(words).T).cpu().numpy()
    return np.array([near[i, c].argmax() == 0 for i, c in enumerate(choices(captions))])


def verdict(gains):
    """The rule, fixed before the test, against one other method. gains: for each training, {score: (mean, low, high)} of net
    minus that method."""
    above, not_below = (lambda g: g[1] > 0), (lambda g: g[2] >= 0)
    if all(above(g["success"]) for g in gains):
        return "better"
    if all(above(g["kept"]) and not_below(g["right"]) and not_below(g["finished"]) for g in gains):
        return "keeps the placeholder better, no clear cost"
    return "not better"


def results(asked, scores, rows):
    """{method: {score: interval}}, {(net, rival): {score: interval of the difference}} and {rival: verdict}."""
    who = np.array([asked[i]["who"] for i in scores["request"]])[rows]
    value, found = {}, {}
    for key, v in scores.items():
        if "/" in key:
            name, what = key.split("/")
            value.setdefault(name, {})[what] = v[rows]
            found.setdefault(name, {})[what] = I.interval(v[rows], who)
    plain = {n.split("@")[0]: n for n in value}
    gains, text = {}, {}
    for rival in [plain[r] for r in RIVALS if r in plain]:
        for net in [n for n in value if n.startswith("net-")]:
            gains[net, rival] = {what: I.interval(v - value[rival][what], who) for what, v in value[net].items()}
        text[rival] = verdict([g for (_, r), g in gains.items() if r == rival])
    return found, gains, text


def best(found):
    """For each method drawn at several settings: the one with the highest success; a tie goes to the one nearest 1."""
    out = {}
    for name in {n.split("@")[0] for n in found if "@" in n}:
        mine = {float(n.split("@")[1]): e["success"][0] for n, e in found.items() if n.split("@")[0] == name}
        out["net" if name.startswith("net-") else name] = max(mine, key=lambda s: (round(mine[s], 6), -abs(s - 1)))
    return out


def published(run):
    """One of our runs in scores-rough.npz -> what was asked, without the prompts, and the scores."""
    with np.load(Path(__file__).with_name("scores-rough.npz")) as z:
        scores = {k.split("|")[1]: z[k] for k in z.files if k.split("|")[0] == run}
    about = json.loads(str(scores.pop("about")))
    return about, {k: v.astype(np.float32) if "/" in k else v for k, v in scores.items()}


def table(a):
    if a.out:
        chosen = print_table(json.loads(Path(f"{a.out}.json").read_text()), dict(np.load(f"{a.out}-scores.npz")))
        if chosen:
            Path(f"{a.out}-best.json").write_text(json.dumps(chosen))
        return
    for run in ("turbo", "turbo, colours named", "regular", "regular, colours named", "tuning", "tuning on regular"):
        print(f"\n\n##### {run}")
        print_table(*published(run))


def print_table(about, scores):
    """Returns the best settings if these are the drawings for choosing them."""
    asked, chosen = about["requests"], None
    part = np.array([asked[i]["part"] for i in scores["request"]])
    parts = {p: part == p for p in dict.fromkeys(part)}
    for c, label in enumerate(("usual colours", "unusual colours")):
        parts[f"drawn, {label}"] = np.array([asked[i].get("colours") == c for i in scores["request"]])
    for n, (label, rows) in enumerate((k, v) for k, v in parts.items() if v.any()):
        found, gains, text = results(asked, scores, rows)
        print(f"\n=== {label}: {rows.sum()} drawings a method" + (" (this part decides)" if n == 0 else ""))
        for name, entry in found.items():
            print(f"  {name:18s}" + "  ".join(f"{what} {v[0]:.3f}" for what, v in entry.items()))
        if about["tuning"]:
            if n == 0:
                chosen = best(found)
                print("best:", json.dumps(chosen))
            continue
        for (net, rival), g in gains.items():
            shown = [w for w in ("success", "right", "kept", "layout", "colours", "finished")]
            print(f"  {net} minus {rival}: " + "  ".join("{} {:+.3f} ({:+.3f} to {:+.3f})".format(w, *g[w]) for w in shown))
        for rival, words in text.items():
            print(f"  against {rival}: {words}")
    return chosen


# --- sheets --------------------------------------------------------------------------------------------------------------

def page(columns, labels, side, scale=4):
    """Rows of sprites with a line of text over each column and the prompt at the side."""
    cell, left, top = 32 * scale + 8, 260, 24
    sheet = Image.new("RGB", (left + cell * len(columns), top + cell * len(side)), (76, 90, 102))
    d = ImageDraw.Draw(sheet)
    for c, (rows, label) in enumerate(zip(columns, labels)):
        d.text((left + c * cell + 4, 6), label, fill="white")
        for r, sprite in enumerate(rows):
            sprite = Image.fromarray(sprite).resize((32 * scale,) * 2, Image.Resampling.NEAREST)
            sheet.paste(sprite, (left + c * cell + 4, top + r * cell + 4), sprite)
    for r, words in enumerate(side):
        for n, line in enumerate(words[i:i + 40] for i in range(0, min(len(words), 200), 40)):
            d.text((8, top + r * cell + 8 + 14 * n), line, fill="white")
    return sheet


def sheets(a):
    """OUT-blind.png: 24 requests picked at random, the methods in a new order in every row (OUT-blind-key.json).
    OUT-example.png: the first drawing of fixed requests, with names."""
    z, about = dict(np.load(f"{a.out}.npz")), json.loads(Path(f"{a.out}.json").read_text())
    jobs, asked, draw = z["jobs"], about["requests"], np.random.default_rng(0)
    full = {n.split("@")[0]: n for n in z}
    main_part = [n for n, (i, _) in enumerate(jobs) if asked[i]["part"] != "held"]
    rows = sorted(draw.choice(main_part, min(24, len(main_part)), replace=False).tolist())
    methods = [full[m] for m in ("sdedit", "doodle", "net-1") if m in full]
    order = [draw.permutation(len(methods)) for _ in rows]
    given = z["given"]
    say = lambda n: asked[jobs[n][0]]["prompt"]
    columns = [given[rows]] + [np.stack([z[methods[o[c]]][n] for n, o in zip(rows, order)]) for c in range(len(methods))]
    page(columns, ["given", *"ABCD"[:len(methods)]], [f"{r + 1}. {say(n)}" for r, n in enumerate(rows)]).save(f"{a.out}-blind.png")
    Path(f"{a.out}-blind-key.json").write_text(json.dumps([{"row": r + 1, "prompt": say(n), **{"ABCD"[c]: methods[k] for c, k in enumerate(o)}} for r, (n, o) in enumerate(zip(rows, order))], indent=1))
    first = [n for n in main_part if jobs[n][1] == 0]
    first = [n for n in first if asked[jobs[n][0]]["stretch"] == 0][::4]
    shown = [full[m] for m in ("prompt", RIVALS[0], "net-1", "net-2") if m in full]
    page([given[first]] + [z[m][first] for m in shown], ["given", *shown], [say(n) for n in first]).save(f"{a.out}-example.png")
    print(f"saved {a.out}-blind.png, {a.out}-example.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw")
    d.add_argument("task", choices=("rough",))
    d.add_argument("--control", nargs="*", default=[], help="one net for each training; --tuning also works without one, for the free methods")
    d.add_argument("--best", nargs="*", help="files of chosen settings, later ones win")
    d.add_argument("--seeds", type=int, default=4)
    d.add_argument("--tuning", action="store_true", help="the subjects that the settings are chosen on")
    d.add_argument("--every", type=int, default=1, help="only every N-th request, for a quick look")
    d.add_argument("--held", help="held-out sprites with captions (.npz)")
    d.add_argument("--named", action="store_true", help="prompts that also name the placeholder's colours")
    d.add_argument("--doodle", help="the Doodle LoRA, https://huggingface.co/ThalisAI/solstice-doodle-lora")
    d.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    d.add_argument("--text-encoder", default="prism-60m")
    d.add_argument("--out", type=Path, required=True)
    d.set_defaults(strengths=[1.0])
    for name in ("score", "table", "sheets"):
        s = sub.add_parser(name)
        s.add_argument("task", choices=("rough",))
        s.add_argument("out", type=Path, nargs="?" if name == "table" else None, help="table: leave it out to print our own results, from scores-rough.npz")
        s.add_argument("--limits", default="limits.json", help="the file `limits` wrote")
    m = sub.add_parser("limits")
    m.add_argument("--held", required=True)
    m.add_argument("--out", type=Path, required=True)
    for q in sub.choices.values():
        q.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    {"draw": draw, "score": score, "table": table, "sheets": sheets, "limits": limits}[a.command](a)


if __name__ == "__main__":
    main()
