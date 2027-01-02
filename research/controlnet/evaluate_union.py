"""One net for several kinds of map (--kind union) against a net for each kind, and against the sum of two of them.

    python research/controlnet/evaluate_union.py draw --tuning --union union.safetensors --nets controlnet --cases tune/turbo \\
        --case-limits tune/turbo-chosen.json --rough-limits limits.json --out tune
    python research/controlnet/evaluate_union.py score tune                                        # writes tune-strengths.json
    python research/controlnet/evaluate_union.py draw --union union-1.safetensors union-2.safetensors --nets controlnet --cases test/turbo \\
        --strengths tune-strengths.json --case-limits tune/turbo-chosen.json --rough-limits limits.json --out test
    python research/controlnet/evaluate_union.py score test
    python research/controlnet/evaluate_union.py sheets test

--nets: a folder with the published files. --cases: what evaluate_multi.py draw wrote (OUT of its --out OUT), for the pose and
the two-map tasks. --case-limits: what its `score` wrote for the tuning drawings. --rough-limits: the file of evaluate_gamedev.py limits. All methods get the same maps, prompts and noise, in
the same run. The requests and the scores are those of the published tests:

  edge, scribble, depth, segmentation   evaluate_controlnet.py
  inpaint                               evaluate_inputs.py
  rough                                 evaluate_gamedev.py, the hand-drawn placeholders with their colours named
  pose                                  the stick figures of evaluate_multi.py's posed-rough task, alone
  new-pose, new-hat, line-art, depth-parts, posed-rough   evaluate_multi.py

The published nets have their recommended strengths. The union net has one strength for all of its maps, chosen for each task by
success on the tuning subjects. The rule, written down before the training: the union net is clearly worse in a task if the 95%
interval of its difference to the other nets, over the subjects, is on the bad side of zero, for one of the task's scores, in
every training. Clearly better: the same on the good side.

Added after the first results: draw --tuning --grid draws the published nets at four strengths each (two maps: all 16 pairs of
them), and `score` writes the best ones; draw --nets-strengths FILE adds them to the test as "tuned". --curve draws
all methods at all four strengths.
"""
import argparse
import itertools
import json
from pathlib import Path

import controlnet as C
import evaluate_controlnet as E
import evaluate_gamedev as V
import evaluate_inputs as I
import evaluate_multi as W
import maps as M
import numpy as np
import torch
from draw_controlnet import keep_rest

G = C.G
SINGLE = ("edge", "scribble", "depth", "segmentation", "inpaint", "rough", "pose")
PAIRS = ("new-pose", "new-hat", "line-art", "depth-parts", "posed-rough")
SCORES = {**{k: ("map", "success") for k in SINGLE[:4]}, "inpaint": ("success", "join"), "rough": ("success", "kept"), "pose": ("apart", "right"),
          **{t: ("success",) for t in PAIRS}}   # those that decide
LOWER = ("join", "apart")
STRENGTHS = (0.6, 0.8, 1.0, 1.2)
SPRITES = 64   # in one pass


def kinds_of(task):
    return W.TASKS[task] if task in PAIRS else (task,)


def subjects(tuning):
    return [tuple(s.split(", ")) for s in I.TUNING_SUBJECTS] if tuning else E.SUBJECTS


# --- drawing -------------------------------------------------------------------------------------------------------------

def cases(d, task, tuning, seeds, files):
    """What is asked: [dict] of prompt and who (the unit of the intervals), a row for each drawing; the noise of each; and a
    function: rows -> ({kind: map}, kept pixels or None, {name: array to keep for the scores})."""
    if task in PAIRS or task == "pose":
        case = "posed-rough" if task == "pose" else task
        given = {k.split("/")[1]: v for k, v in np.load(f"{files}-{case}.npz").items() if k.startswith("given/")}
        about = json.loads(Path(f"{files}-{case}.json").read_text())
        if about["tuning"] != tuning:
            raise SystemExit(f"{files}-{case}.json: {'not ' * tuning}the tuning subjects")
        rows = [dict(r, noise=660013 + 1000 * i + k) for i, r in enumerate(about["requests"]) for k in range(about["seeds"])]
        mappers = {k: E.Mapper(k, d.device) for k in kinds_of(task) if k in E.KINDS}

        def make(part, where):
            z = {k: v[where] for k, v in given.items()}
            maps = W.make_maps(case, z, part, None, mappers, d.device)
            keep = keep_rest(E.to_sprites(z["source"], d.device), torch.from_numpy(z["area"]).to(d.device).float()[:, None]) if "area" in z else None
            return {k: maps[k] for k in kinds_of(task)}, keep, z
    elif task == "inpaint":
        rows = [dict(prompt=r[1], who=r[2], item=r[3], held=r[4], ask=r, k=k, noise=880021 + 1000 * i + k) for i, r in enumerate(I.requests(task, tuning)) for k in range(seeds)]

        def make(part, where):
            found = I.draw_inpaint(d, [(r["ask"], r["k"]) for r in part], [r["noise"] for r in part])   # d has no nets: only the free methods
            return {task: M.inpaint(found["source"], found["area"])}, keep_rest(found["source"], found["area"]), dict(source=E.to_bytes(found["source"]), area=(found["area"][:, 0] > 0).cpu().numpy())
    elif task == "rough":
        rows = [dict(r, k=k, noise=770003 + 1000 * i + k) for i, r in enumerate(V.rough_requests(tuning, named=True)) for k in range(seeds)]

        def make(part, where):
            x = E.to_sprites(np.stack([r["rgba"] for r in part]), d.device)
            return {task: M.drawing(x)}, None, dict(source=E.to_bytes(x))
    else:
        rows = [dict(prompt=f"{s} made of {m}, {v}", plain=f"{s}, {v}", who=n, material=j, k=k, noise=990017 + 1000 * (n * len(E.MATERIALS) + j) + k)
                for n, (s, v) in enumerate(subjects(tuning)) for j, m in enumerate(E.MATERIALS) for k in range(seeds)]
        mapper = E.Mapper(task, d.device)

        def make(part, where):
            source = E.to_bytes(d.sample(*d.text([r["plain"] for r in part]), [6000 + r["k"] for r in part]))
            return {task: mapper(source)[0]}, None, dict(source=source)
    return rows, make


@torch.inference_mode()
def draw(a):
    chosen = None if a.tuning or a.curve else json.loads(a.strengths.read_text())
    tuned = json.loads(a.nets_strengths.read_text()) if a.nets_strengths else {}
    d = I.Drawer(argparse.Namespace(**vars(a) | dict(control=[], strengths=[1.0])))
    nets = {k: C.load(d.backend.model, a.nets / f"{k}.safetensors") for k in {k for t in a.tasks for k in kinds_of(t)}}
    unions = [C.load(d.backend.model, f) for f in a.union]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for task in a.tasks:
        kinds = kinds_of(task)
        rows, make = cases(d, task, a.tuning, a.seeds, a.cases)
        rows, places = rows[::a.every], list(range(len(rows)))[::a.every]
        done = {}
        for s in range(0, len(rows), SPRITES):
            part = rows[s:s + SPRITES]
            maps, keep, given = make(part, places[s:s + SPRITES])
            text, empty = d.text([r["prompt"] for r in part])

            def one():
                x = d.sample(text, empty, [r["noise"] for r in part], keep)
                if task == "inpaint":   # as in evaluate_inputs.py
                    area = torch.from_numpy(given["area"]).to(x.device)[:, None]
                    x = torch.where(area, I.D.tidy(x), E.to_sprites(given["source"], x.device))
                return E.to_bytes(x)
            found = {f"given/{k}": v for k, v in given.items()}
            for name, strengths in baselines(task, a, tuned).items():
                for k, strength in zip(kinds, strengths):
                    nets[k].map, nets[k].strength = maps[k], strength
                found[name] = one()
                for k in kinds:
                    nets[k].map = None
            for n, union in enumerate(unions, 1):
                for strength in STRENGTHS if a.tuning or a.curve else [chosen[task]]:
                    union.map, union.strength = maps, strength
                    found[f"union-{n}@{strength:g}"] = one()
                union.map = None
            for name, x in found.items():
                done.setdefault(name, []).append(x)
            print(f"{task}: {s + len(part)} of {len(rows)}", flush=True)
        np.savez_compressed(f"{a.out}-{task}.npz", **{k: np.concatenate(v) for k, v in done.items()})
        about = [{k: v for k, v in r.items() if k != "rgba"} for r in rows]
        Path(f"{a.out}-{task}.json").write_text(json.dumps(dict(task=task, tuning=a.tuning, rows=about, limits=limits(task, a))))


def baselines(task, a, tuned):
    """{method: strengths of the published nets}"""
    out = {"nets": [W.STRENGTH[k] for k in kinds_of(task)]}
    if a.grid or a.curve:
        out |= {"nets@" + ",".join(f"{s:g}" for s in each): each for each in itertools.product(STRENGTHS, repeat=len(kinds_of(task)))}
    if task in tuned:
        out["tuned"] = tuned[task]
    return out


def limits(task, a):
    """What counts as kept, from the published tests' own files."""
    if task == "rough":
        return json.loads(a.rough_limits.read_text())
    if task in PAIRS or task == "pose":
        found = json.loads(a.case_limits.read_text())["limits"]
        return found["posed-rough"][:1] if task == "pose" else found[task]
    return None


# --- scores --------------------------------------------------------------------------------------------------------------

def scored(task, about, given, x, judge, mappers, joints):
    """{score: [B]} of a method's drawings x."""
    rows, tuning, limit, kinds = about["rows"], about["tuning"], about["limits"], kinds_of(task)
    who = np.array([r["who"] for r in rows])
    seen = torch.cat([judge.look(x[i:i + 64]) for i in range(0, len(x), 64)])
    if task in SINGLE[:4]:
        asked, found = (torch.cat([mappers[task](v[i:i + 64])[1] for i in range(0, len(v), 64)]) for v in (given["source"], x))
        one, two = given["source"][..., 3] > 127, x[..., 3] > 127
        overlap = (one & two).sum((1, 2)) / np.maximum((one | two).sum((1, 2)), 1)
        right = judge.best(seen, [s for s, _ in subjects(tuning)]) == who
        right &= (seen @ judge.materials.T).argmax(1).cpu().numpy() == np.array([r["material"] for r in rows])
        return dict(map=mappers[task].score(asked, found).cpu().numpy(), success=right & (overlap > 0.9), right=right,
                    success_tolerant=right & (E.outline_score(given["source"], x) > 0.9))
    if task == "inpaint":
        held, item = np.array([r["held"] for r in rows]) == 1, np.array([r["item"] for r in rows])
        new = np.where(held, judge.best(seen, [f"character holding a {h}" for h in I.ITEMS]), judge.best(seen, [f"character wearing a {h}" for h in I.HEADWEAR])) == item
        right = judge.best(seen, I.everyone(tuning)) == who
        return dict(success=new & right, join=I.step_across(x, given["area"]), right=right, item=new)
    if task == "rough":
        names = V.names(tuning)
        right = judge.best(seen, names) == np.array([names.index(r["right"]) for r in rows])
        kept = (V.fit(given["source"], x)["overlap"] >= limit["overlap"]) & (V.colour_distance(given["source"], x) <= limit["colour"])
        finished = (V.detail(x) >= limit["detail"]) & (V.dark_edge(x) >= limit["edge"])
        return dict(success=right & kept & finished, kept=kept, right=right, finished=finished)
    case = "posed-rough" if task == "pose" else task
    right = judge.best(seen, W.subject_names(case, tuning)) == who
    if task == "new-hat":
        right &= judge.best(seen, [f"character wearing a {h}" for h in I.HEADWEAR]) == np.array([r["hat"] for r in rows])
    if task == "depth-parts":
        right &= (seen @ judge.materials.T).argmax(1).cpu().numpy() == np.array([r["material"] for r in rows])
    out, success = dict(right=right), right
    for n, (kind, edge) in enumerate(zip(kinds, limit), 1):
        v = np.concatenate([W.followed(case, kind, {k: g[i:i + 64] for k, g in given.items()}, x[i:i + 64], rows[i:i + 64], None, mappers.get(kind), joints) for i in range(0, len(x), 64)])
        kept = v <= edge if kind in W.LOWER else v >= edge
        success = success & kept
        out |= {"apart": v} if task == "pose" else {f"map{n}": v, f"kept{n}": kept}
    return out | dict(success=success)


@torch.inference_mode()
def score(a):
    device, out, whose = G.resolve_device(a.device), {}, {}
    judge, d = I.Judge(device), W.Drawer.__new__(W.Drawer)
    d.device, d.pose = device, None
    for task in [t for t in a.tasks if Path(f"{a.out}-{t}.npz").exists()]:
        z, about = dict(np.load(f"{a.out}-{task}.npz")), json.loads(Path(f"{a.out}-{task}.json").read_text())
        given = {k.split("/")[1]: z.pop(k) for k in list(z) if k.startswith("given/")}
        mappers = {k: E.Mapper(k, device) for k in kinds_of(task) if k in E.KINDS}
        whose[task], out["tuning"] = [r["who"] for r in about["rows"]], about["tuning"]
        for name, x in z.items():
            for what, v in scored(task, about, given, x, judge, mappers, d.joints).items():
                out[f"{task}|{name}|{what}"] = np.asarray(v, np.float32)
        print("scored", task, flush=True)
    path = Path(f"{a.out}-scores.npz")
    if path.exists():   # with --tasks: keep the others
        before = dict(np.load(path))
        whose = {**json.loads(str(before.pop("whose"))), **whose}
        out = {**{k: v for k, v in before.items() if k.split("|")[0] not in {n.split("|")[0] for n in out}}, **out}
    np.savez_compressed(path, whose=json.dumps(whose), **out)
    table(a)


def less_is_better(task, what):
    return what in LOWER or (what in ("map1", "map2") and kinds_of(task)[int(what[3]) - 1] in W.LOWER)


def verdict(gains, lower=False):
    """gains: (mean, low, high) of union minus nets for one score, one for each training. lower: less is better."""
    good, bad = (all(g[1] > 0 for g in gains), all(g[2] < 0 for g in gains))
    if lower:
        good, bad = bad, good
    return "clearly better" if good else "clearly worse" if bad else "no clear difference"


def best(scores, task, who):
    """The strength with the highest success on the tuning subjects, for training 1; a tie goes to the one nearest 1."""
    if f"{task}|union-1@1|success" not in scores:   # --grid: the published nets'; a tie goes to the nearest to their own
        own = [W.STRENGTH[k] for k in kinds_of(task)]
        every = list(itertools.product(STRENGTHS, repeat=len(own)))
        mean = lambda v: round(float(I.interval(scores[f"{task}|nets@{','.join(f'{s:g}' for s in v)}|success"], who)[0]), 6)
        return max(every, key=lambda v: (mean(v), -round(sum(abs(s - o) for s, o in zip(v, own)), 6)))
    return max(STRENGTHS, key=lambda s: (round(float(I.interval(scores[f"{task}|union-1@{s:g}|success"], who)[0]), 6), -abs(s - 1), s))


def table(a):
    """Every score of every method, the differences, and what the rule says. After the tuning: the strengths."""
    z = dict(np.load(f"{a.out}-scores.npz"))
    whose, tuning, chosen, words = json.loads(str(z.pop("whose"))), bool(z.pop("tuning")), {}, {}
    for task in [t for t in (*SINGLE, *PAIRS) if t in whose]:
        who, names = np.array(whose[task]), list(dict.fromkeys(k.split("|")[1] for k in z if k.startswith(task + "|")))
        whats = list(dict.fromkeys(k.split("|")[2] for k in z if k.startswith(task + "|")))
        print(f"\n{task}: {len(who)} drawings of {len(set(whose[task]))} subjects; decides: {', '.join(SCORES[task])}")
        show = lambda v: "{:.3f} ({:.3f} to {:.3f})".format(*I.interval(v, who))
        for name in names:
            print(f"  {name:14s}" + "  ".join(f"{w} {show(z[f'{task}|{name}|{w}'])}" for w in whats))
        if tuning:
            chosen[task] = best(z, task, who)
            print("  chosen:", chosen[task])
            continue
        if "tuned" in names:
            for what in whats:
                gains = [I.interval(z[f"{task}|{n}|{what}"] - z[f"{task}|tuned|{what}"], who) for n in names if n.startswith("union-")]
                print(f"  union minus tuned, {what:16s}" + "  ".join("{:+.3f} ({:+.3f} to {:+.3f})".format(*g) for g in gains) + f"  {verdict(gains, less_is_better(task, what))}")
        if "nets@1" in names:   # --curve: no verdict
            continue
        for what in whats:
            gains = [I.interval(z[f"{task}|{n}|{what}"] - z[f"{task}|nets|{what}"], who) for n in names if n.startswith("union-")]
            print(f"  union minus nets, {what:17s}" + "  ".join("{:+.3f} ({:+.3f} to {:+.3f})".format(*g) for g in gains) + f"  {verdict(gains, less_is_better(task, what))}" + ("" if what in SCORES[task] else " (not decisive)"))
            if what in SCORES[task]:
                words[task, what] = verdict(gains, less_is_better(task, what))
    if tuning:
        Path(f"{a.out}-strengths.json").write_text(json.dumps(chosen, indent=1))
        return
    if not words:
        return
    worse = sorted({t for (t, _), w in words.items() if w == "clearly worse"})
    print("\nClearly worse in:", ", ".join(worse) or "none", "| clearly better in:", ", ".join(sorted({t for (t, _), w in words.items() if w == "clearly better"})) or "none")
    print("It can replace the nets for one kind:", "no" if worse else "yes")
    pair = [words[t, "success"] for t in PAIRS if (t, "success") in words]
    print("Better than two nets for two maps:", "yes" if "clearly better" in pair and "clearly worse" not in pair else "no")


# --- sheets --------------------------------------------------------------------------------------------------------------

@torch.inference_mode()
def sheets(a):
    """OUT-TASK-example.png: evenly spaced drawings, chosen without looking."""
    for task in [t for t in a.tasks if Path(f"{a.out}-{t}.npz").exists()]:
        z, about = dict(np.load(f"{a.out}-{task}.npz")), json.loads(Path(f"{a.out}-{task}.json").read_text())
        rows = sorted({int(i) for i in np.linspace(0, len(z["nets"]) - 1, 12)})
        given = {k.split("/")[1]: v[rows] for k, v in z.items() if k.startswith("given/")}
        part, device, kinds = [about["rows"][i] for i in rows], torch.device("cpu"), kinds_of(task)
        x = E.to_sprites(given["source"], device)
        if task == "inpaint":
            maps = {task: M.inpaint(x, torch.from_numpy(given["area"]).float()[:, None])}
        elif task == "rough":
            maps = {task: M.drawing(x)}
        elif task in SINGLE[:4]:
            maps = {task: E.Mapper(task, device)(given["source"])[0]}
        else:
            maps = W.make_maps("posed-rough" if task == "pose" else task, given, part, None, {k: E.Mapper(k, device) for k in kinds if k in E.KINDS}, device)
        pictures = [(torch.cat([M.picture(k, maps[k]), torch.ones(len(rows), 1, 32, 32)], 1).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy() for k in kinds]
        names = [n for n in z if not n.startswith("given/")]
        V.page([given["source"], *pictures, *(z[n][rows] for n in names)], ["source", *kinds, *names], [r["prompt"] for r in part]).save(f"{a.out}-{task}-example.png")
        print("saved", task)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--union", nargs="*", default=[], help="the union net, one file for each training")
    d.add_argument("--nets", type=Path, required=True)
    d.add_argument("--cases", required=True)
    d.add_argument("--case-limits", type=Path, required=True, help="what evaluate_multi.py score wrote for its tuning drawings")
    d.add_argument("--rough-limits", type=Path, required=True)
    d.add_argument("--tuning", action="store_true")
    d.add_argument("--strengths", type=Path, help="what `score` wrote for the --tuning drawings")
    d.add_argument("--grid", action="store_true", help="--tuning: the published nets at other strengths too")
    d.add_argument("--curve", action="store_true", help="the test at every strength")
    d.add_argument("--nets-strengths", type=Path, help="what `score` wrote for the --grid drawings")
    d.add_argument("--seeds", type=int, default=4, help="drawings for each request; pose and two maps have those of --cases")
    d.add_argument("--every", type=int, default=1, help="only every N-th drawing, for a quick look")
    d.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    d.add_argument("--text-encoder", default="prism-60m")
    d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    for q in (d, s):
        q.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    for q in (s, sub.add_parser("table"), sub.add_parser("sheets")):
        q.add_argument("out", type=Path)
    for q in sub.choices.values():
        q.add_argument("--tasks", nargs="+", choices=(*SINGLE, *PAIRS), default=[*SINGLE, *PAIRS])
    a = p.parse_args(argv)
    if a.command == "draw" and not a.tuning and not a.curve and not a.strengths:
        p.error("--strengths: give the file that `score` wrote for the --tuning drawings")
    {"draw": draw, "score": score, "table": table, "sheets": sheets}[a.command](a)


if __name__ == "__main__":
    main()
