"""The test of two nets in one drawing.

    python research/controlnet/evaluate_multi.py draw --nets controlnet --tuning --out tune        # the subjects that the weights are chosen on
    python research/controlnet/evaluate_multi.py score tune                                        # writes tune-chosen.json
    python research/controlnet/evaluate_multi.py draw --nets controlnet --chosen tune-chosen.json --out test
    python research/controlnet/evaluate_multi.py score test --chosen tune-chosen.json
    python research/controlnet/evaluate_multi.py sheets test                                       # and picture test, for multi.png
    python research/controlnet/evaluate_multi.py table                                             # our own results, from scores-multi.npz

--nets is a folder with the published files. Every method gets the same maps, prompts and starting noise. Sources are sprites
that Solstice drew; their maps are made from them, and the new drawing starts from other noise.

  new-pose         inpaint + pose          keep a character's head and redraw its body in a pose typed in by hand
  new-hat          inpaint + pose          give a posed character new headwear
  line-art         edge + rough            the lines of a sprite, and its flat colours
  depth-parts      depth + segmentation    another material, as in evaluate_controlnet.py
  posed-rough      pose + rough            a placeholder of a posed character, and its stick figure
  scribble-colours scribble + palette
  outline-colours  edge + palette          the edge net with a map without inner lines: the filled shape and its outline

Methods: each net alone; `sum` and `average` of their features (each net at its recommended strength, or at half of it);
`tuned`, the best of eleven settings on the tuning subjects; with --velocities, the same sum and average of the velocities; MaxFusion's merge;
and `neither`, without a net. For the palette tasks, `named` is the first net with the colours named in the prompt instead of
the second net. In the inpaint tasks every method puts the kept pixels back.

Written down before any drawing:

  kept      a drawing keeps a net's map if its score for that map reaches what 75% of this net's own drawings reach, alone, on
            the tuning subjects
  success   the right subject (and hat, or material), and both maps kept
  better    than either net alone: success is clearly higher than with the first and than with the second. Clearly: the 95%
            interval of the difference, over the subjects, is above zero
"""
import argparse
import json
from pathlib import Path

import combine
import controlnet as C
import evaluate_controlnet as E
import evaluate_gamedev as V
import evaluate_inputs as I
import maps as M
import numpy as np
import placeholders as P
import torch
from draw_controlnet import keep_rest
from palette import parse_palette

G = C.G
TASKS = {"new-pose": ("inpaint", "pose"), "new-hat": ("inpaint", "pose"), "line-art": ("edge", "rough"), "depth-parts": ("depth", "segmentation"),
         "posed-rough": ("pose", "rough"), "scribble-colours": ("scribble", "palette"), "outline-colours": ("edge", "palette")}
STRENGTH = {"inpaint": 0.6, "edge": 0.6, "depth": 0.6, "segmentation": 1.2, "scribble": 1.2, "pose": 1.0, "palette": 1.2, "rough": 1.2}
LOWER = ("inpaint", "pose", "rough", "palette")   # scores where less is better
STEPS = (0.5, 0.75, 1.0)
# name: (part of the first net's strength, of the second's, where the first stops, where the second stops)
SETTINGS = {f"{a:g}+{b:g}": (a, b, 1.0, 1.0) for a in STEPS for b in STEPS} | {"1+1, first to half": (1.0, 1.0, 0.5, 1.0), "1+1, second to half": (1.0, 1.0, 1.0, 0.5)}
SUM, AVERAGE = "1+1", "0.5+0.5"
ACTIONS = ["with both arms raised", "waving with one arm", "running", "sitting"]
SPRITES = 64   # in one pass
J = {name: n for n, name in enumerate(M.JOINTS)}
LIMBS = [J[f"{side}_{part}"] for part in ("elbow", "hand", "knee", "foot") for side in "rl"]
SWAPPED = [J[("l" if n[0] == "r" else "r") + n[1:]] if n[:2] in ("r_", "l_") else i for n, i in J.items()]
# a pose: for the right arm, left arm, right leg and left leg, the direction of its two halves; x counts outwards, y down
DOWN, LEG = ((.2, 1), (.1, 1)), ((0, 1), (0, 1))
POSES = {"arms up": (((.7, -.7), (.1, -1)),) * 2 + (LEG,) * 2, "arms out": (((1, 0), (1, 0)),) * 2 + (LEG,) * 2,
         "right arm up": (((.7, -.7), (.1, -1)), DOWN, LEG, LEG), "hands on hips": (((.9, .5), (-.8, .6)),) * 2 + (LEG,) * 2,
         "star": (((.8, -.6), (.8, -.6)),) * 2 + (((.6, .8), (.6, .8)),) * 2, "left arm out": (DOWN, ((1, 0), (1, 0)), LEG, LEG)}


# --- what is asked -------------------------------------------------------------------------------------------------------

def requests(task, tuning=False):
    """[dict]: source (the prompt of the source sprite), prompt, who (the unit of the intervals), and what the score needs."""
    people, out = I.everyone(tuning), []
    if task == "new-pose":
        return [dict(source=f"{w}, front view", prompt=f"{w}, front view", who=c, pose=p) for c, w in enumerate(people) for p in POSES]
    if task == "new-hat":
        return [dict(source=f"{w} {ACTIONS[(c + i) % 4]}, front view", prompt=f"{w} wearing a {h}, front view", who=c, hat=i)
                for c, w in enumerate(people) for i, h in enumerate(I.HEADWEAR)]
    if task == "posed-rough":
        return [dict(source=f"{w} {a}, front view", prompt=f"{w}, front view", who=c) for c, w in enumerate(people) for a in ACTIONS]
    if task == "line-art":
        names = P.TUNING_ROUGH if tuning else P.ROUGH
        return [dict(source=p, prompt=p, who=n) for n, name in enumerate(names) for p in P.NAMED[name]]
    subjects = [s.split(", ") for s in I.TUNING_SUBJECTS] if tuning else E.SUBJECTS
    if task == "depth-parts":
        return [dict(source=f"{s}, {v}", prompt=f"{s} made of {m}, {v}", who=n, material=i) for n, (s, v) in enumerate(subjects) for i, m in enumerate(E.MATERIALS)]
    for n, (s, v) in enumerate(subjects):
        for i, (_, words) in enumerate((I.TUNING_PALETTES if tuning else I.PALETTES).values()):
            out.append(dict(source=f"{s}, {v}", prompt=f"{s}, {v}", named=f"{s} {words}, {v}", who=n, palette=i))
    return out


def subject_names(task, tuning):
    if task in ("new-pose", "new-hat", "posed-rough"):
        return I.everyone(tuning)
    if task == "line-art":
        return V.names(tuning)
    return [s.split(", ")[0] for s in I.TUNING_SUBJECTS] if tuning else [s for s, _ in E.SUBJECTS]


SEEDS = {"new-pose": 2, "new-hat": 1, "line-art": 4, "depth-parts": 1, "posed-rough": 3, "scribble-colours": 1, "outline-colours": 1}


# --- poses ---------------------------------------------------------------------------------------------------------------

def posed(joints, name):
    """The same head, shoulders and hips, with the arms and legs of a pose typed in above. joints [15, 3]."""
    j = joints.copy()
    body = max(4.0, float(np.abs(j[[J["r_hip"], J["l_hip"]], 1].mean() - j[J["neck"], 1])))
    for limb, halves in zip((("r_shoulder", "r_elbow", "r_hand"), ("l_shoulder", "l_elbow", "l_hand"), ("r_hip", "r_knee", "r_foot"), ("l_hip", "l_knee", "l_foot")), POSES[name]):
        side = "r_hip" if limb[0][0] == "r" else "l_hip"
        out = np.sign(j[J[side], 0] - j[[J["r_hip"], J["l_hip"]], 0].mean()) or (-1 if side[0] == "r" else 1)
        length = 0.55 * body if limb[0].endswith("shoulder") else max(2.0, (30 - j[J[limb[0]], 1]) / 2)
        for a, b, (x, y) in zip(limb, limb[1:], halves):
            j[J[b], :2] = (j[J[a], :2] + np.array([x * out, y]) * length / np.hypot(x, y)).clip(1, 31)
    j[:, 2] = 1
    return j


def body_area(rgba, joints):
    """What new-pose redraws: everything but the head. uint8 [32, 32, 4] -> bool [32, 32]."""
    neck = int(np.clip(round(float(joints[J["neck"], 1])), 3, 28))
    xs = np.nonzero((rgba[:neck, :, 3] > 127).any(0))[0]
    near = xs[np.abs(xs + .5 - joints[J["head"], 0]) <= 7]
    area = np.ones((32, 32), bool)
    if len(near):
        area[:neck, near.min():near.max() + 1] = False
    return area


def apart(asked, found):
    """Mean distance in pixels of the elbows, hands, knees and feet, with the sides as found or swapped, whichever is nearer:
    on a small sprite the detector can't always tell a front from a back."""
    return min(float(np.hypot(*(asked[LIMBS, :2] - f[LIMBS, :2]).T).mean()) for f in (found, found[SWAPPED]))


# --- drawing -------------------------------------------------------------------------------------------------------------

class Drawer:
    def __init__(self, a):
        self.device = G.resolve_device(a.device)
        self.backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), self.device)
        self.steps = self.backend.steps if self.backend.guided else 30
        self.encoder = G.TextEncoder(a.text_encoder, self.device)
        self.nets = {k: C.load(self.backend.model, a.nets / f"{k}.safetensors") for k in {k for t in a.tasks for k in TASKS[t]}}
        self.pose = None

    def sample(self, prompts, seeds, guide=None, backend=None):
        text, empty = self.encoder.encode_many(prompts)
        backend = backend or self.backend
        return G.sample(backend, text, empty, self.steps, 4.0, 0, backend.sampler, len(seeds), palette=guide, seeds=seeds)

    def joints(self, rgba):
        import estimate
        self.pose = self.pose or estimate.Pose(estimate.MODELS["pose"], self.device)
        return [self.pose(p) if (p[..., 3] > 127).sum() > 8 else (np.zeros((15, 3), np.float32), 0.0) for p in rgba]


def sources(d, task, asked, seeds):
    """The source sprites and everything the maps are made from: {name: array}, a row for each drawing."""
    prompts = [r["source"] for r in asked for _ in range(seeds)]
    first = [5000 + 100 * i + k for i in range(len(asked)) for k in range(seeds)]
    if task == "new-pose":   # the same standing character for all of its poses
        first = [5000 + 100 * r["who"] + k for r in asked for k in range(seeds)]
    draw = lambda rows, more: np.concatenate([E.to_bytes(d.sample([prompts[i] for i in rows[s:s + SPRITES]], [first[i] + more for i in rows[s:s + SPRITES]]))
                                              for s in range(0, len(rows), SPRITES)])
    out = {"source": draw(range(len(prompts)), 0)}
    if "pose" in TASKS[task]:   # up to four tries for a figure that the detector is sure of
        found = d.joints(out["source"])
        for n in (1, 2, 3):
            weak = [i for i, f in enumerate(found) if f[1] < 0.7]
            if not weak:
                break
            again = draw(weak, 10 * n)
            for i, sprite, f in zip(weak, again, d.joints(again)):
                if f[1] > found[i][1]:
                    out["source"][i], found[i] = sprite, f
        out["sure"] = np.array([f[1] for f in found], np.float32)
        out["joints"] = np.stack([f[0] for f in found])
    who = [r for r in asked for _ in range(seeds)]
    if task == "new-pose":
        out["area"] = np.stack([body_area(s, j) for s, j in zip(out["source"], out["joints"])])
        out["joints"] = np.stack([posed(j, r["pose"]) for j, r in zip(out["joints"], who)])
    if task == "new-hat":
        out["area"] = I.head_area(E.to_sprites(out["source"], "cpu"))[:, 0].numpy() > 0
    if "rough" in TASKS[task]:
        out["rough"] = E.to_bytes(M.rough(E.to_sprites(out["source"], "cpu"), torch.Generator().manual_seed(7)) * 2 - 1)
    return out


def make_maps(task, z, part, palettes, mappers, device):
    """{kind: map} for a batch of sources."""
    x, out = E.to_sprites(z["source"], device), {}
    for kind in TASKS[task]:
        if kind == "inpaint":
            out[kind] = M.inpaint(x, torch.from_numpy(z["area"]).to(device).float()[:, None])
        elif kind == "pose":
            out[kind] = M.draw_pose(torch.from_numpy(z["joints"])).to(device)
        elif kind == "rough":
            out[kind] = M.drawing(E.to_sprites(z["rough"], device))
        elif kind == "palette":
            colours = [palettes[r["palette"]] for r in part]
            out[kind] = M.palette(torch.stack([torch.cat([c, c[:1].expand(16 - len(c), -1)]) for c in colours]).to(device))
        elif task == "outline-colours":
            inside = M.shape(x)
            out[kind] = torch.cat([M.outline(inside), inside, 0 * inside], 1)
        else:
            out[kind] = mappers[kind](z["source"])[0]
    return out


def methods(d, task, maps, part, noise, guide, chosen, only, velocities=False):
    """{method: sprites}. chosen: the name of the tuned setting, or None for the tuning."""
    first, second = (d.nets[k] for k in TASKS[task])
    prompts = [r["prompt"] for r in part]

    def draw(a=0.0, b=0.0, stop=(1.0, 1.0), backend=None, prompts=prompts):
        for net, kind, share, end in zip((first, second), TASKS[task], (a, b), stop):
            net.map, net.strength, net.end = maps[kind] if share else None, share * STRENGTH[kind], end
        try:
            return d.sample(prompts, noise, guide, backend)
        finally:
            first.map = second.map = None
            first.end = second.end = 1.0

    out = {"first": draw(1, 0), "second": draw(0, 1)}
    if chosen is None:
        out |= {name: draw(a, b, stop) for name, (a, b, *stop) in SETTINGS.items()}
    else:
        out["neither"] = draw()
        for name, setting in (("sum", SUM), ("average", AVERAGE), ("tuned", chosen)):
            a, b, *stop = SETTINGS[setting]
            out[name] = draw(a, b, stop)
    both = [first, second]
    if velocities:
        out["velocity sum"] = draw(1, 1, backend=combine.Velocities(d.backend, both, [1, 1]))
        out["velocity average"] = draw(1, 1, backend=combine.Velocities(d.backend, both, [.5, .5]))
    merged = combine.MaxFusion(d.backend.model, both)
    try:
        out["maxfusion"] = draw(1, 1)
    finally:
        merged.remove(d.backend.model)
    if "named" in part[0]:
        out["named"] = draw(1, 0, prompts=[r["named"] for r in part])
    return {k: v for k, v in out.items() if not only or k in only}


@torch.inference_mode()
def draw(a):
    chosen = None if a.tuning else json.loads(a.chosen.read_text())["setting"]
    d = Drawer(a)
    palettes = [parse_palette(c) for c, _ in (I.TUNING_PALETTES if a.tuning else I.PALETTES).values()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for task in a.tasks:
        asked, seeds = requests(task, a.tuning)[::a.every], a.seeds or SEEDS[task]
        mappers = {k: E.Mapper(k, d.device) for k in TASKS[task] if k in E.KINDS}
        z, done = sources(d, task, asked, seeds), {}
        rows = [(r, i, k) for i, r in enumerate(asked) for k in range(seeds)]
        for s in range(0, len(rows), SPRITES):
            part = [r for r, _, _ in rows[s:s + SPRITES]]
            here = {k: v[s:s + SPRITES] for k, v in z.items()}
            maps = make_maps(task, here, part, palettes, mappers, d.device)
            guide = keep_rest(E.to_sprites(here["source"], d.device), torch.from_numpy(here["area"]).to(d.device).float()[:, None]) if "area" in z else None
            noise = [660013 + 1000 * i + k for _, i, k in rows[s:s + SPRITES]]   # the same for every method, and not the source's
            for name, x in methods(d, task, maps, part, noise, guide, chosen and chosen[task], a.only, a.velocities).items():
                done.setdefault(name, []).append(E.to_bytes(x))
            print(f"{task}: {s + len(part)} of {len(rows)}", flush=True)
        np.savez_compressed(f"{a.out}-{task}.npz", **{f"given/{k}": v for k, v in z.items()}, **{k: np.concatenate(v) for k, v in done.items()})
        Path(f"{a.out}-{task}.json").write_text(json.dumps(dict(task=task, tuning=a.tuning, seeds=seeds, requests=asked)))


# --- scores --------------------------------------------------------------------------------------------------------------

def followed(task, kind, given, x, part, palettes, mapper, joints):
    """How well drawings x keep one net's map [B]. In LOWER, less is better."""
    if kind == "inpaint":
        return I.step_across(x, given["area"])
    if kind == "pose":
        return np.array([apart(a, f) for a, (f, _) in zip(given["joints"], joints(x))])
    if kind == "rough":
        return V.colour_distance(given["rough"], x)
    if kind == "palette":
        return np.concatenate([I.palette_distance(x[i:i + 1], palettes[r["palette"]])[0] for i, r in enumerate(part)])
    if task == "outline-colours":
        return E.outline_score(given["source"], x)
    return mapper.score(mapper(given["source"])[1], mapper(x)[1]).cpu().numpy()


@torch.inference_mode()
def score(a):
    device, out, about = G.resolve_device(a.device), {}, {}
    judge, d = I.Judge(device), Drawer.__new__(Drawer)
    d.device, d.pose = device, None
    for task in a.tasks:
        if not Path(f"{a.out}-{task}.npz").exists():
            continue
        z, about[task] = dict(np.load(f"{a.out}-{task}.npz")), json.loads(Path(f"{a.out}-{task}.json").read_text())
        tuning, rows = about[task]["tuning"], [r for r in about[task]["requests"] for _ in range(about[task]["seeds"])]
        palettes = [parse_palette(c) for c, _ in (I.TUNING_PALETTES if tuning else I.PALETTES).values()]
        given = {k.split("/")[1]: v for k, v in z.items() if k.startswith("given/")}
        mappers, names = {k: E.Mapper(k, device) for k in TASKS[task] if k in E.KINDS}, subject_names(task, tuning)
        who = np.array([r["who"] for r in rows])
        for name in [k for k in z if not k.startswith("given/")]:
            for s in range(0, len(rows), SPRITES):
                j = slice(s, s + SPRITES)
                x, seen = z[name][j], judge.look(z[name][j])
                right = judge.best(seen, names) == who[j]
                if task == "new-hat":
                    right &= judge.best(seen, [f"character wearing a {h}" for h in I.HEADWEAR]) == np.array([r["hat"] for r in rows[j]])
                if task == "depth-parts":
                    right &= (seen @ judge.materials.T).argmax(1).cpu().numpy() == np.array([r["material"] for r in rows[j]])
                found = {"right": right}
                for n, kind in enumerate(TASKS[task]):
                    found[("map1", "map2")[n]] = followed(task, kind, {k: v[j] for k, v in given.items()}, x, rows[j], palettes, mappers.get(kind), d.joints)
                for what, v in found.items():
                    out.setdefault(f"{task}|{name}|{what}", []).append(np.asarray(v, np.float32))
        print("scored", task, flush=True)
    out = {k: np.concatenate(v) for k, v in out.items()}
    small = {t: dict(tuning=v["tuning"], who=[r["who"] for r in v["requests"] for _ in range(v["seeds"])]) for t, v in about.items()}
    if Path(f"{a.out}-scores.npz").exists():   # with --tasks: keep the scores of the others
        before = dict(np.load(f"{a.out}-scores.npz"))
        small = {**json.loads(str(before.pop("about"))), **small}
        out = {**{k: v for k, v in before.items() if k.split("|")[0] not in about}, **out}
    np.savez_compressed(f"{a.out}-scores.npz", about=json.dumps(small), **out)
    table(a)


def limits(scores, task):
    """What counts as kept: the score that 75% of a net's own drawings reach, alone, on the tuning subjects."""
    return [float(np.quantile(scores[f"{task}|{name}|map{n}"], 0.75 if kind in LOWER else 0.25))
            for n, (name, kind) in enumerate(zip(("first", "second"), TASKS[task]), 1)]


def results(scores, task, who, limit):
    """{method: {right, kept1, kept2, success: [B]}}"""
    out = {}
    for name in dict.fromkeys(k.split("|")[1] for k in scores if k.startswith(task + "|")):
        v = {what: scores[f"{task}|{name}|{what}"] for what in ("right", "map1", "map2")}
        kept = [v[f"map{n}"] <= x if kind in LOWER else v[f"map{n}"] >= x for n, (kind, x) in enumerate(zip(TASKS[task], limit), 1)]
        out[name] = dict(right=v["right"] > 0, kept1=kept[0], kept2=kept[1], success=(v["right"] > 0) & kept[0] & kept[1])
    return out


def gain(found, name, other, what, who):
    return I.interval(found[name][what].astype(float) - found[other][what], who)


def verdict(found, name, who):
    """The rule, fixed before the test."""
    above = [gain(found, name, other, "success", who)[1] > 0 for other in ("first", "second")]
    return "better than either alone" if all(above) else "better than the second only" if above[1] else "better than the first only" if above[0] else "not better"


def best(found, who):
    """The setting with the highest success on the tuning subjects; a tie goes to the one nearest the plain sum."""
    return max(SETTINGS, key=lambda s: (round(I.interval(found[s]["success"].astype(float), who)[0], 6), sum(SETTINGS[s])))


def print_task(scores, task, about, limit, names=None):
    who = np.array(about["who"])
    found = results(scores, task, who, limit)
    print(f"\n{task}: first {TASKS[task][0]}, second {TASKS[task][1]}; {len(who)} drawings a method; kept: {limit[0]:.3f}, {limit[1]:.3f}")
    for name, v in found.items():
        show = "  ".join("{} {:5.1f} ({:.1f} to {:.1f})".format(w, *(100 * q for q in I.interval(v[w].astype(float), who))) for w in ("success", "right", "kept1", "kept2"))
        print(f"  {name:20s}{show}")
    if not about["tuning"]:
        for name in [n for n in found if n not in ("first", "second", "neither", "named")]:
            say = ["minus {} {:+.1f} ({:+.1f} to {:+.1f})".format(o, *(100 * q for q in gain(found, name, o, "success", who))) for o in ("first", "second", "named") if o in found]
            print(f"  {name:20s}{verdict(found, name, who):28s}{'  '.join(say)}")
    return found


def table(a):
    if a.command == "score":
        z = dict(np.load(f"{a.out}-scores.npz"))
        about = json.loads(str(z.pop("about")))
        given, setting = json.loads(a.chosen.read_text()) if a.chosen else None, {}
        limit = given["limits"] if given else {t: limits(z, t) for t in about}
        for task, v in about.items():
            found = print_task(z, task, v, limit[task])
            if v["tuning"]:
                setting[task] = best(found, np.array(v["who"]))
                print("  chosen:", setting[task])
        if setting:
            Path(f"{a.out}-chosen.json").write_text(json.dumps(dict(limits=limit, setting=setting), indent=1))
        return
    z = dict(np.load(Path(__file__).with_name("scores-multi.npz")))
    chosen = json.loads(str(z["chosen"]))
    for run in ("turbo", "regular", "tuning"):
        mine = {k.split("/", 1)[1]: v for k, v in z.items() if k.startswith(run + "/")}
        if not mine:
            continue
        about = json.loads(str(mine.pop("about")))
        print(f"\n\n##### {run}")
        for task, v in about.items():
            print_task(mine, task, v, chosen["limits"][task])
            print("  chosen on the tuning subjects:", chosen["setting"][task])


# --- sheets --------------------------------------------------------------------------------------------------------------

def shown_maps(task, z, rows, about):
    """What each net was given, as pictures."""
    given = {k.split("/")[1]: v[rows] for k, v in z.items() if k.startswith("given/")}
    part = [[r for r in about["requests"] for _ in range(about["seeds"])][i] for i in rows]
    palettes = [parse_palette(c) for c, _ in (I.TUNING_PALETTES if about["tuning"] else I.PALETTES).values()]
    mappers = {k: E.Mapper(k, torch.device("cpu")) for k in TASKS[task] if k in E.KINDS}
    maps, out = make_maps(task, given, part, palettes, mappers, torch.device("cpu")), []
    for kind in TASKS[task]:
        if kind == "palette":
            picture = torch.cat([M.swatches(palettes[r["palette"]][None]) for r in part])
        else:
            picture = M.picture(kind, maps[kind]) if kind in ("inpaint", "rough") else maps[kind]
        if picture.shape[1] == 3:
            picture = torch.cat([picture, torch.ones_like(picture[:, :1])], 1)
        out.append((picture.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy())
    return given, part, out


@torch.inference_mode()
def sheets(a):
    """OUT-TASK-example.png: the first drawing of evenly spaced requests. OUT-TASK-blind.png: random ones, the methods in a new
    order in every row (OUT-TASK-blind-key.json)."""
    for task in a.tasks:
        if not Path(f"{a.out}-{task}.npz").exists():
            continue
        z, about = dict(np.load(f"{a.out}-{task}.npz")), json.loads(Path(f"{a.out}-{task}.json").read_text())
        z |= {name: z[k] for name, k in (("sum", SUM), ("average", AVERAGE)) if k in z}   # their names in the tuning files
        count, g = len(z["first"]), np.random.default_rng(0)
        names = [n for n in ("neither", "first", "second", "sum", "average", "tuned", "velocity sum", "velocity average", "maxfusion", "named") if n in z]
        say = dict(zip(("first", "second"), TASKS[task]))
        rows = sorted({int(i) // about["seeds"] * about["seeds"] for i in np.linspace(0, count - 1, 10)})
        given, part, pictures = shown_maps(task, z, rows, about)
        labels = ["source", *TASKS[task], *(f"{say[n]} only" if n in say else n for n in names)]
        V.page([given["source"], *pictures, *(z[n][rows] for n in names)], labels, [r["prompt"] for r in part]).save(f"{a.out}-{task}-example.png")
        rows = sorted(g.choice(count, min(16, count), replace=False).tolist())
        given, part, pictures = shown_maps(task, z, rows, about)
        names = [n for n in ("first", "second", "sum", "average", "tuned", "maxfusion") if n in z]
        order = [g.permutation(len(names)) for _ in rows]
        mixed = [np.stack([z[names[o[c]]][i] for i, o in zip(rows, order)]) for c in range(len(names))]
        V.page([given["source"], *pictures, *mixed], ["source", *TASKS[task], *"ABCDEF"[:len(names)]], [f"{n + 1}. {r['prompt']}" for n, r in enumerate(part)]).save(f"{a.out}-{task}-blind.png")
        Path(f"{a.out}-{task}-blind-key.json").write_text(json.dumps([["ABCDEF"[c] + ": " + names[k] for c, k in enumerate(o)] for o in order], indent=1))
        print("saved", task)


@torch.inference_mode()
def picture(a):
    """multi.png of the page: for every pair the requests a third and two thirds down the list, with their first seed. Chosen
    like this before the test was drawn."""
    from PIL import Image, ImageDraw, ImageFont
    columns = ["source", "first map", "second map", "first net", "second net", "both"]
    side, left, top = 132, 190, 34
    done = [t for t in a.tasks if Path(f"{a.out}-{t}.npz").exists()]
    page = Image.new("RGB", (left + side * len(columns), top + 2 * side * len(done)), (24, 28, 48))
    d, font = ImageDraw.Draw(page), ImageFont.load_default(15)
    for c, name in enumerate(columns):
        d.text((left + side * c + side // 2, 9), name, font=font, fill="white", anchor="ma")
    for n, task in enumerate(done):
        z, about = dict(np.load(f"{a.out}-{task}.npz")), json.loads(Path(f"{a.out}-{task}.json").read_text())
        count = len(about["requests"])
        rows = [count // 3 * about["seeds"], 2 * count // 3 * about["seeds"]]
        given, part, maps = shown_maps(task, z, rows, about)
        for k, r in enumerate(part):
            y = top + side * (2 * n + k)
            words = [" + ".join(TASKS[task])] if k == 0 else []
            for word in r["prompt"].split():   # 24 characters a line
                if len(words) > (k == 0) and len(words[-1]) + len(word) < 24:
                    words[-1] += " " + word
                else:
                    words.append(word)
            for i, line in enumerate(words):
                d.text((8, y + 8 + 19 * i), line, font=font, fill="#ffd166" if k == 0 and i == 0 else "white")
            for c, tile in enumerate((given["source"][k], maps[0][k], maps[1][k], *(z[m][rows[k]] for m in ("first", "second", "sum")))):
                tile = Image.fromarray(tile, "RGBA").resize((128, 128), Image.Resampling.NEAREST)
                page.paste(tile, (left + side * c + 2, y + 2), tile)
    page.save(f"{a.out}-multi.png", optimize=True)
    print(f"saved {a.out}-multi.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--nets", type=Path, required=True, help="the folder with the published nets")
    d.add_argument("--tuning", action="store_true", help="the subjects that the settings are chosen on")
    d.add_argument("--seeds", type=int, help="drawings for each request (default: 1 to 4, by task)")
    d.add_argument("--every", type=int, default=1, help="only every N-th request, for a quick look")
    d.add_argument("--only", nargs="*", help="only these methods")
    d.add_argument("--velocities", action="store_true", help="also the sum and the average of velocities: a model run more for each net, at every step")
    d.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    d.add_argument("--text-encoder", default="prism-60m")
    s = sub.add_parser("score")
    for q in (d, s):
        q.add_argument("--chosen", type=Path, help="the file that `score` wrote for the tuning drawings")
        q.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    d.add_argument("--out", type=Path, required=True)
    for q in (s, sub.add_parser("sheets"), sub.add_parser("picture")):
        q.add_argument("out", type=Path)
    for q in sub.choices.values():
        q.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    sub.add_parser("table")
    a = p.parse_args(argv)
    if a.command == "draw" and not a.tuning and not a.chosen:
        p.error("--chosen: give the file that `score` wrote for the --tuning drawings")
    {"draw": draw, "score": score, "table": table, "sheets": sheets, "picture": picture}[a.command](a)


if __name__ == "__main__":
    main()
