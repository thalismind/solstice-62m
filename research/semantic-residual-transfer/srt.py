"""Shared pieces of the semantic residual transfer experiment: the LoRAs and subjects, the captured predictions, and how
a predictor is scored.

For one noisy sprite x_t, three predictions of the finished sprite are compared:
    y0  base model, plain prompt ("teapot")
    y1  base model, prompt with the LoRA's trigger ("solid gold, teapot")
    y2  base model with the LoRA, the same prompt as y1
D = y1 - y0 is what the words alone do. R = y2 - y1 is what the LoRA adds. The part of R along D could be had by turning
the prompt up or down, so it is taken out of every target and every prediction, row by row (perp). What is left is the
residual, and a predictor h is scored on it: R2 = 1 - |residual - h|^2 / |residual|^2.
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # the repository's own scripts
STEPS = 30                                 # the Regular model's own sampler: 30 Heun steps
INDICES = (0, 4, 8, 12, 16, 20, 24, 28)    # the steps whose noisy sprites are kept
TIMES = [torch.linspace(1, 0, STEPS + 1).tolist()[i] for i in INDICES]


def read_loras(ids=None):
    """[{id, trigger, repo, file, revision}] of loras.json, or the given ids in that file's order."""
    loras = json.loads((HERE / "loras.json").read_text())
    missing = set(ids or ()) - {e["id"] for e in loras}
    if missing:
        raise SystemExit(f"not in loras.json: {', '.join(sorted(missing))}")
    return [e for e in loras if not ids or e["id"] in ids]


def read_subjects(n=None):
    """[(subject, is a test subject)]. Every fifth subject is a test subject."""
    lines = [x.strip() for x in (HERE / "subjects.txt").read_text().splitlines() if x.strip() and x[0] != "#"]
    return [(x.removeprefix("* "), x.startswith("* ")) for x in lines][:n]


def family(name):
    """LoRAs left out together, because they are variants of one thing."""
    return "console-era" if name.startswith("console-era") else "outline" if name in ("outline", "white-outline") else name


def fetch(entry):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(entry["repo"], entry["file"], revision=entry["revision"])


def dot(a, b):
    return (a * b).sum((1, 2, 3), keepdim=True)


def perp(x, d):
    """x without its part along d, row by row."""
    return x - d * (dot(x, d) / dot(d, d).clamp_min(1e-20))


class Captures:
    """A folder written by capture.py. Rows are the same subjects and noise for every LoRA; `test` marks the rows of
    test subjects."""

    def __init__(self, folder):
        self.folder = Path(folder)
        plan = json.loads((self.folder / "plan.json").read_text())
        self.loras, self.subjects = plan["loras"], plan["subjects"]
        self.names = [e["id"] for e in self.loras]
        self.families = [family(n) for n in self.names]
        self.subject = torch.tensor(plan["subject"])
        self.test = torch.tensor([t for _, t in self.subjects])[self.subject]
        self.canvas = [bool(e.get("fills_canvas")) for e in self.loras]

    def pair(self, name, k):
        """(D, R), each [rows, 4, 32, 32], of one LoRA at INDICES[k]."""
        d = torch.load(self.folder / f"{name}-{INDICES[k]}.pt", weights_only=True)
        return d["D"].float(), d["R"].float()

    def states(self):
        """(noisy sprites, base predictions), each [steps, rows, 4, 32, 32]."""
        d = torch.load(self.folder / "states.pt", weights_only=True)
        return d["x"].float(), d["y0"].float()

    def text(self):
        """(pooled text of each subject [S, 2304], its change with each LoRA's trigger [LoRAs, S, 2304])."""
        d = torch.load(self.folder / "text.pt", weights_only=True)
        return d["plain"].float(), d["change"].float()


def summarise(label, scores, captures):
    """Print the average score per LoRA (variants of one thing count once), the median, and the split into LoRAs that
    fill the whole canvas and LoRAs that do not. scores: {LoRA name: R2}."""
    by_family = {}
    for name, value in scores.items():
        by_family.setdefault(family(name), []).append(value)
    mean = sum(sum(v) / len(v) for v in by_family.values()) / len(by_family)
    values = torch.tensor(list(scores.values()), dtype=torch.double)
    print(f"{label:42s} average {mean:+.3f}   median {values.quantile(0.5).item():+.3f}", end="")
    canvas = dict(zip(captures.names, captures.canvas))
    for fills, words in ((True, "fills the canvas"), (False, "other")):
        part = torch.tensor([v for n, v in scores.items() if canvas[n] == fills], dtype=torch.double)
        if len(part):
            print(f"   {words} {part.mean().item():+.3f} (median {part.quantile(0.5).item():+.3f})", end="")
    print(flush=True)
    return mean
