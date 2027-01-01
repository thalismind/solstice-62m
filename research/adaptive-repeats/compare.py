"""Does showing the worst-learned images more often help a LoRA? Trains the arms, measures them and applies the rule.

    python research/adaptive-repeats/compare.py train my-sprites --val-list val.txt --out runs/repeats
    python research/adaptive-repeats/compare.py score my-sprites --val-list val.txt --out runs/repeats --weak "portrait, back"
    python research/adaptive-repeats/compare.py rule runs/repeats/results.json

The folder is one train_lora.py can train on, and val.txt names the PNGs to hold out, one per line. --weak is a regular
expression for the captions of the group you want to improve. train needs a GPU and runs each arm with each seed, one after
another. Without arguments, rule reads the numbers of this page.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))   # the repository's own scripts
import solstice_hub  # noqa: E402
import train_lora as T  # noqa: E402

ARMS = {"even": ["--epoch-shuffle", "--score-images"],
        "loss": ["--adaptive-repeats", "1-3", "--repeat-by", "loss"],
        "detail": ["--adaptive-repeats", "1-3", "--repeat-by", "detail"]}
RECIPE = "--lr 2e-4 --batch 16 --warmup 100 --rank 16 --alpha 16 --blocks all --layers attn+mlp --prior-frac 0.5".split()
LEVELS, DRAWS = [k / 10 for k in range(1, 10)], 4


def command(a, arm, seed):
    return [sys.executable, str(ROOT / "train_lora.py"), "train", "--model", a.model, "--data", a.folder, "--trigger", a.trigger,
            "--val-list", a.val_list, "--seed", str(seed), "--steps", str(a.steps), "--eval-every", str(a.every),
            "--out", str(a.out / f"{arm}-s{seed}"), *RECIPE, *ARMS[arm]]


def nearest(drawn, trained):
    """Mean colour difference (0 to 255) of each drawing to the closest training sprite or its mirror image."""
    def solid(x):
        return np.where(x[..., 3:] > 127, x, 0).astype(np.int16)
    both = solid(np.concatenate([trained, trained[:, :, ::-1]]))
    return np.array([np.abs(both - p).mean((1, 2, 3)).min() for p in solid(drawn)])


def copying(drawn, held, trained):
    """The share of the drawings that lie closer to a training sprite than 95% of the real held-out sprites do."""
    return float((nearest(drawn, trained) < np.quantile(nearest(held, trained), 0.05)).mean())


@torch.no_grad()
def draw(model, text, ids, device, seeds=2):
    jobs, out = [(i, s) for i in range(len(ids)) for s in range(seeds)], []
    for k in range(0, len(jobs), 64):
        part = jobs[k:k + 64]
        x = T.sample_batch(model, text, ids[[i for i, _ in part]], [1000 + s for _, s in part], device)
        out += [np.asarray(p.convert("RGBA")) for p in T.to_images(x)]
    return np.stack(out)


def score(a):
    device = T.G.resolve_device(a.device)
    T.TEACHER, T.G.CONFIG = Path(solstice_hub.checkpoint(f"pytorch/{a.model}/teacher.safetensors")), T.G.load_config(
        str(ROOT / f"configs/{a.model}.json"))
    images, captions, files = T.read_folder(a.folder, names=True)
    held = np.isin(files, Path(a.val_list).read_text().split())
    weak = np.array([bool(re.search(a.weak, c, re.I)) for c in captions])[held]
    if not weak.any() or weak.all():
        raise SystemExit("--weak must match some of the held-out captions, and not all of them")
    front = f"{a.trigger}, " if a.trigger else ""
    names, real = [f for f, h in zip(files, held) if h], images[held]
    texts = [T.template(front + c) for c, h in zip(captions, held) if h]
    text, x0 = T.Texts(texts, device, [a.text_encoder]), T.to_x0(real, device)
    ids, result = text.ids(texts), {}
    for arm in ARMS:
        for run in sorted(a.out.glob(f"{arm}-s*")):
            seed = run.name.split("-s")[1]
            row = result.setdefault(arm, {})[seed] = dict(weak={}, rest={}, copying={})
            for file in sorted(run.glob("lora_0*.safetensors")):
                step = str(int(file.stem[5:]))
                model = T.teacher_with_adapters(device, file)[0].eval()
                loss = np.asarray(T.score_images(model, text, ids, x0, names, LEVELS, DRAWS, device)).mean((1, 2))
                row["weak"][step], row["rest"][step] = float(loss[weak].mean()), float(loss[~weak].mean())
                del model
            model = T.teacher_with_adapters(device, file)[0].eval()
            row["copying"][step] = copying(draw(model, text, ids, device), real, images[~held])
            del model
            (a.out / "results.json").write_text(json.dumps(result, indent=1) + "\n")
            print(run.name, "scored", flush=True)
    return result


def rule(result):
    """{arm: {condition: (change for each seed, seed gap, passed)}}. The gap is the larger difference between the two seeds,
    in the even arm and in the arm compared. A gain must be larger than it in both seeds; a loss may not be."""
    last = max(result["even"]["0"]["weak"], key=int)
    measures = {"weak group, last save": (lambda r: r["weak"][last], True),
                "weak group, best save": (lambda r: min(r["weak"].values()), True),
                "rest, last save": (lambda r: r["rest"][last], False),
                "copying, last save": (lambda r: r["copying"][last], False)}
    out = {}
    for arm in [x for x in result if x != "even"]:
        out[arm] = {}
        for name, (f, gain) in measures.items():
            e, x = ([f(result[k][s]) for s in "01"] for k in ("even", arm))
            gap, change = max(abs(e[0] - e[1]), abs(x[0] - x[1])), [x[0] - e[0], x[1] - e[1]]
            out[arm][name] = change, gap, all(c < -gap if gain else c <= gap for c in change)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "score"):
        q = sub.add_parser(name)
        q.add_argument("folder")
        q.add_argument("--val-list", required=True, help="file with the names of the PNGs to hold out")
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--trigger", default="")
        q.add_argument("--model", default="d62-1224")
        if name == "train":
            q.add_argument("--steps", type=int, default=5000)
            q.add_argument("--every", type=int, default=500, help="steps between scorings and saves")
            q.add_argument("--dry-run", action="store_true", help="print the commands only")
        else:
            q.add_argument("--weak", required=True, help="regular expression for the captions of the weak group")
            q.add_argument("--text-encoder", default="t5gemma-fp8")
            q.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    sub.add_parser("rule").add_argument("results", nargs="?", type=Path, default=HERE / "results/results.json")
    a = p.parse_args(argv)
    if a.cmd == "train":
        for seed in (0, 1):
            for arm in ARMS:
                c = command(a, arm, seed)
                print(" ".join(c), flush=True)
                if not a.dry_run:
                    subprocess.run(c, check=True)
        return None
    found = rule(score(a) if a.cmd == "score" else json.loads(a.results.read_text()))
    for arm, conditions in found.items():
        for name, (change, gap, ok) in conditions.items():
            print(f"{arm:7} {name:22} seed 0 {change[0]:+.4f}  seed 1 {change[1]:+.4f}  gap {gap:.4f}  {'pass' if ok else 'FAIL'}")
        print(f"{arm:7} {'passes' if all(c[2] for c in conditions.values()) else 'does not pass'}\n")
    return found


if __name__ == "__main__":
    main()
