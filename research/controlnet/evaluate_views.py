"""The test of the net that draws a character from another side.

    python research/controlnet/evaluate_views.py draw --control view-1.safetensors view-2.safetensors --out my-test
    python research/controlnet/evaluate_views.py score my-test --judge view-judge.safetensors
    python research/controlnet/evaluate_views.py table my-test
    python research/controlnet/evaluate_views.py table          # our own test, from scores-views.npz

Every request has a sprite of a character from the front and asks for its back, its side or a three-quarter view. The
characters are 14 that the base model draws itself, with four fronts each, and those of --sprites, which no net was trained on.
`draw --tuning` takes the characters that the strength is chosen on, and several --strengths. Methods, all with the same prompt
and noise:

  prompt    the prompt alone. For a front that the model drew itself it gets that front's noise, which already helps
  attend    research/reference-attention from noise level 0.6 in the encoder and decoder: the free method
  net-1...  the trained nets
  ...-view  the same, but the prompt is only the view ("back view, facing away"): reported, not part of the rule

--sprites is an .npz: reference and target, uint8 [N, 32, 32, 4]; who, view, prompt, reference_prompt: [N] strings; tuning: [N] bool.
"""
import argparse
import json
import sys
from pathlib import Path

import evaluate_controlnet as E
import evaluate_inputs as I
import maps as M
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference-attention"))
import diffedit as D  # noqa: E402
import generate as G  # noqa: E402
import view_judge as J  # noqa: E402
from palette import oklab  # noqa: E402
from reference import Reference  # noqa: E402

FRONT = "front view, facing the viewer"
ASKED = {"back": "back view, facing away", "sideR": "side view, facing right", "threeR": "three-quarter view, facing front-right"}
FREE = ("prompt", "attend")
SCORES = Path(__file__).with_name("scores-views.npz")
STRENGTHS = [0.6, 0.8, 1.0, 1.2]   # tried in our tuning
SAME = 0.011   # colour distance that 90% of real pairs stay under: two views of one outfit, in the training characters


def own_requests(tuning, fronts=4):
    return [dict(who=w, front=k, view=v, prompt=f"{w}, {words}", reference_prompt=f"{w}, {FRONT}", source="drawn")
            for w in I.everyone(tuning) for k in range(fronts) for v, words in ASKED.items()]


def given_requests(file, tuning):
    """Requests from a file of sprites, with the pictures."""
    if not file:
        return [], None, None
    with np.load(file) as z:
        rows = np.flatnonzero(z["tuning"] == tuning)
        text = {k: z[k][rows].tolist() for k in ("who", "view", "prompt", "reference_prompt")}
        asked = [dict({k: v[i] for k, v in text.items()}, front=None, source="given") for i in range(len(rows))]
        return asked, z["reference"][rows], z["target"][rows]


def methods(d, reference, text, reference_text, short, empty, noise, free=True):
    """{method: sprites}"""
    def attend(prompt):
        looking = Reference(d.backend, reference, reference_text, which=list(range(len(reference))))
        return G.sample(looking, prompt, empty, d.steps, 4.0, 0, d.backend.sampler, len(noise), seeds=noise)
    out = {"prompt": d.sample(text, empty, noise)}
    if free:
        out["attend"] = attend(text)
        out["attend-view"] = attend(short)
    for name in d.each_net(reference):
        out[name] = d.sample(text, empty, noise)
        if free:
            out[name + "-view"] = d.sample(short, empty, noise)
    return out


@torch.inference_mode()
def draw(a):
    d = I.Drawer(a)
    if {n.kind for n in d.nets} - set(M.VIEWS):
        raise SystemExit("--control takes nets for view or view-map")
    given, given_reference, _ = given_requests(a.sprites, a.tuning)
    asked, done = (own_requests(a.tuning) + given)[::a.every], {}
    places = list(range(len(own_requests(a.tuning)) + len(given)))[::a.every]
    own = len(own_requests(a.tuning))
    jobs = [(i, k) for i, r in enumerate(asked) for k in range(a.seeds if r["source"] == "given" else 1)]
    for start in range(0, len(jobs), I.SPRITES):
        part = jobs[start:start + I.SPRITES]
        rows = [asked[i] for i, _ in part]
        noise = [890021 + 1000 * places[i] + k if r["source"] == "given" else 61000 + 100 * I.everyone(a.tuning).index(r["who"]) + r["front"]
                 for r, (i, k) in zip(rows, part)]
        (text, empty), (fronts, _) = d.text([r["prompt"] for r in rows]), d.text([r["reference_prompt"] for r in rows])
        short, _ = d.text([M.view_words(r["prompt"]) for r in rows])
        reference = D.tidy(d.sample(fronts, empty, noise))   # the given ones replace theirs
        for n, (r, (i, _)) in enumerate(zip(rows, part)):
            if r["source"] == "given":
                reference[n] = E.to_sprites(given_reference[places[i] - own][None], d.device)[0]
        found = {"reference": reference, **methods(d, reference, text, fronts, short, empty, noise, free=not a.tuning)}
        for name, x in found.items():
            done.setdefault(name, []).append(E.to_bytes(x))
        print(f"{start + len(part)} of {len(jobs)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{a.out}.npz", **{k: np.concatenate(v) for k, v in done.items()})
    Path(f"{a.out}.json").write_text(json.dumps(dict(tuning=a.tuning, strengths=a.strengths, requests=asked, rows=[i for i, _ in jobs],
                                                     given=[places[i] - own if places[i] >= own else None for i, _ in jobs])))


def colour_distance(a, b):
    """uint8 [B, 32, 32, 4] twice -> per pair, the mean OKLab distance of each opaque pixel to the nearest colour of the other
    sprite, averaged over both directions. It sees which colours there are, not where."""
    lab = [oklab(torch.from_numpy(x[..., :3].astype(np.float32)) / 255).flatten(1, 2) for x in (a, b)]
    inside = [torch.from_numpy(x[..., 3] > 127).flatten(1) for x in (a, b)]
    out = []
    for p, q, i, j in zip(*lab, *inside):
        if not i.any() or not j.any():
            out.append(1.0)   # nothing drawn
            continue
        apart = torch.cdist(p[i], q[j])
        out.append((apart.min(1).values.mean() + apart.min(0).values.mean()).item() / 2)
    return np.array(out, np.float32)


def scores_of(x, reference, view, judge):
    seen = np.array(J.VIEWS)[judge.look(x)]
    colours = colour_distance(x, reference)
    a, b = x[..., 3] > 127, reference[..., 3] > 127
    return {"colours": colours, "view": seen == view, "turned": np.array([s.rstrip("LR") == v.rstrip("LR") for s, v in zip(seen, view)]),
            "both": (seen == view) & (colours <= SAME), "outline": (a & b).sum((1, 2)) / (a | b).sum((1, 2)).clip(1)}


@torch.inference_mode()
def score(a):
    z, about = dict(np.load(f"{a.out}.npz")), json.loads(Path(f"{a.out}.json").read_text())
    judge, out = J.load(a.judge, a.device), {}
    view = np.array([about["requests"][i]["view"] for i in about["rows"]])
    for name in [k for k in z if k != "reference"]:
        for what, v in scores_of(z[name], z["reference"], view, judge).items():
            out[f"{name}/{what}"] = np.asarray(v, np.float32)
    if a.sprites:   # the real view, for the given characters: as good as a drawing can be
        target = given_requests(a.sprites, about["tuning"])[2]
        given = np.array([g is not None for g in about["given"]])
        real = np.stack([target[g] for g in about["given"] if g is not None])
        for what, v in scores_of(real, z["reference"][given], view[given], judge).items():
            out[f"real/{what}"] = np.full(len(given), np.nan, np.float32)
            out[f"real/{what}"][given] = v
    np.savez_compressed(f"{a.out}-scores.npz", **out)
    table(a)


def results(who, scores, only=None):
    """{method: {score: interval, score + "-" + free method: interval of the difference}}, every character counting the same."""
    rows, out = np.ones(len(who), bool) if only is None else np.asarray(only), {}
    for key, v in scores.items():
        name, what = key.split("/")
        some = rows & ~np.isnan(v)
        if not some.any():
            continue
        entry = out.setdefault(name, {})
        entry[what] = I.interval(v[some], who[some])
        for free in FREE:
            if name != free and f"{free}/{what}" in scores:
                entry[f"{what}-{free}"] = I.interval((v - scores[f"{free}/{what}"])[some], who[some])
    return out


def verdict(found, free, names):
    """The rule, fixed before the test: names are the trainings of one net."""
    gains = [(found[n][f"colours-{free}"], found[n][f"view-{free}"]) for n in names]
    closer = all(c[2] < 0 for c, _ in gains)
    if closer and all(v[1] > 0 for _, v in gains):
        return "better"
    return "colours closer, no clear cost" if closer and all(v[2] >= 0 for _, v in gains) else "not better"


def best_strength(found, strengths):
    """The closest colours among the strengths whose views aren't clearly less often right than with the prompt alone, or else the
    most right views. A tie goes to the strength nearest 1."""
    nets = {s: found[f"net-1@{s:g}"] for s in strengths}
    fine = [s for s in strengths if nets[s]["view-prompt"][2] >= 0]
    if fine:
        return min(fine, key=lambda s: (nets[s]["colours"][0], abs(s - 1)))
    return max(strengths, key=lambda s: (nets[s]["view"][0], -abs(s - 1)))


def published(run):
    """Our scores of one run -> who, source and view of each drawing, and the scores. The given characters have numbers only."""
    found = {k.split("/", 1)[1]: v for k, v in np.load(SCORES).items() if k.startswith(f"{run}/")}
    about = [found.pop(k) for k in ("who", "source", "view")]
    return *about, {k: v.astype(np.float32) for k, v in found.items()}


def table(a):
    if a.out:
        about = json.loads(Path(f"{a.out}.json").read_text())
        asked = [about["requests"][i] for i in about["rows"]]
        return print_table(*(np.array([r[k] for r in asked]) for k in ("who", "source", "view")), dict(np.load(f"{a.out}-scores.npz")), about["strengths"])
    for run in ("turbo", "regular", "tuning", "view-map", "view-map-tuning"):
        print(f"\n=== {run} ===")
        print_table(*published(run), STRENGTHS if "tuning" in run else [1.0])


def print_table(who, source, view, scores, strengths):
    side = np.array([v.rstrip("LR") for v in view])
    parts = {"all": None, **{f"{s} characters": source == s for s in ("given", "drawn")},
             **{f"{s} characters, {v}": (source == s) & (side == v) for s in ("given", "drawn") for v in ("back", "side", "three")}}
    for part, only in parts.items():
        found = results(who, scores, only)
        print(f"\n{part}")
        if len(strengths) == 1:
            nets = [n for n in found if n.startswith("net-") and not n.endswith("-view")]
            for free in FREE:
                if free in found:
                    print(f"  against {free}: {verdict(found, free, nets)}" + ("" if only is None else " (not the planned verdict, which is over all)"))
        for name, entry in found.items():
            for what in ("colours", "view", "turned", "both", "outline"):
                if what in entry:
                    gains = "".join("   minus {} {:+.4f} ({:+.4f} to {:+.4f})".format(free, *entry[f"{what}-{free}"]) for free in FREE if f"{what}-{free}" in entry)
                    print("  {:12s} {:8s} {:8.4f} ({:.4f} to {:.4f})".format(name, what, *entry[what]) + gains)
    if len(strengths) > 1:
        print("strength:", "%g" % best_strength(results(who, scores), strengths))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--control", nargs="+", required=True, help="one net for each training")
    d.add_argument("--strengths", type=float, nargs="+", default=[1.0])
    d.add_argument("--seeds", type=int, default=4, help="drawings of each request from --sprites")
    d.add_argument("--tuning", action="store_true", help="the characters that the strength is chosen on")
    d.add_argument("--every", type=int, default=1, help="only every N-th request, for a quick look")
    d.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    d.add_argument("--text-encoder", default="prism-60m")
    d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--judge", required=True, help="a file written by view_judge.py")
    for q in (d, s):
        q.add_argument("--sprites", default="", help="characters with sprites of their own")
        q.add_argument("--device", default="auto" if q is d else "cpu")
    t = sub.add_parser("table")
    t.add_argument("out", type=Path, nargs="?", help="without it, table prints our own test")
    a = p.parse_args(argv)
    {"draw": draw, "score": score, "table": table}[a.command](a)


if __name__ == "__main__":
    main()
