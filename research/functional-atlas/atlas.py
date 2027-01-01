"""The measures of the functional atlas: how alike two LoRAs are in what they do, in their weights and in their trigger
words, and a permutation test of whether one kind of likeness follows another.

For one noisy sprite x_t there are three predictions of the finished sprite:
    y0  base model, plain prompt ("teapot")
    y1  base model, the trigger in front ("solid gold, teapot")
    y2  base model with the LoRA, the same prompt as y1
D = y1 - y0 is what the words alone do and R = y2 - y1 is what the LoRA adds. The part of R along D could be had by
turning the prompt up, so it is taken out, sprite by sprite. Two LoRAs behave alike when what is left points the same
way: the cosine for each noisy sprite, averaged over all of them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # the repository's own scripts


def read_loras(ids=None):
    loras = json.loads((HERE / "loras.json").read_text())
    missing = set(ids or ()) - {e["id"] for e in loras}
    if missing:
        raise SystemExit(f"not in loras.json: {', '.join(sorted(missing))}")
    return [e for e in loras if not ids or e["id"] in ids]


def fetch(entry, revision=None):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(entry["repo"], entry["file"], revision=revision or entry["revision"])


def unit(x):
    """Every row at length 1, in half precision: the rows of 59 LoRAs then fit in memory."""
    return torch.nn.functional.normalize(x.float().flatten(1), dim=1, eps=1e-12).half()


def perp(r, d):
    """r without its part along d, row by row."""
    a, b = r.float().flatten(1), d.float().flatten(1)
    return (a - b * ((a * b).sum(1, keepdim=True) / (b * b).sum(1, keepdim=True).clamp_min(1e-20))).view_as(r)


def likeness(rows, keep=None):
    """[LoRAs, LoRAs]: mean cosine over the noisy sprites. rows: [LoRAs, sprites, values], each at length 1."""
    n, count = rows.shape[0], 0
    total = torch.zeros(n, n)
    for s in range(rows.shape[1]) if keep is None else np.flatnonzero(keep).tolist():
        y = rows[:, s].float()
        total += y @ y.T
        count += 1
    return (total / count).numpy()


def factors(path):
    """{layer: (B with the file's scale, A)} of a LoRA file."""
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
        scale = float(meta.get("alpha", 16)) / float(meta.get("rank", 16))
        return {k[:-2]: (scale * f.get_tensor(k[:-2] + ".B").float(), f.get_tensor(k).float())
                for k in f.keys() if k.endswith(".A")}


def weight_dot(a, b):
    """The inner product of two LoRAs' full weight changes, without building them: <BA, B'A'> = <B'B, A'A>."""
    return sum(((a[k][0].T @ b[k][0]) * (a[k][1] @ b[k][1].T)).sum().item() for k in a if k in b)


def weight_likeness(loras):
    dots = np.array([[weight_dot(a, b) for b in loras] for a in loras])
    size = np.sqrt(np.diag(dots))
    return dots / np.outer(size, size)


def direction_likeness(change):
    """Cosine between trigger directions. change: [LoRAs, subjects, values] = text embedding with minus without it."""
    d = torch.nn.functional.normalize(change.float().mean(1), dim=1)
    return (d @ d.T).numpy()


def ranks(x):
    """Ranks from 0; equal values share their mean rank."""
    _, inverse, count = np.unique(np.asarray(x), return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count + 1) / 2)[inverse]


def spearman(x, y, permutations=0, seed=0):
    """(rank correlation, two-sided p from shuffling one side)."""
    a, b = (r - r.mean() for r in (ranks(x), ranks(y)))
    size, rng = np.linalg.norm(a) * np.linalg.norm(b), np.random.default_rng(seed)
    hits = sum(abs(rng.permutation(a) @ b) >= abs(a @ b) - 1e-9 for _ in range(permutations))
    return float(a @ b / size), (hits + 1) / (permutations + 1)


def pairs(matrix, index=None):
    """The values above the diagonal, for the LoRAs of `index`."""
    index = np.arange(len(matrix)) if index is None else np.asarray(index)
    return matrix[np.ix_(index, index)][np.triu_indices(len(index), 1)]


def mantel(predictor, target, groups=None, permutations=9999, seed=0):
    """(Spearman correlation between the pairs of two likeness matrices, two-sided p from shuffling the LoRAs). With
    `groups`, the mean of every pair of groups is taken out of both, and LoRAs are shuffled inside their group only."""
    n = len(predictor)
    i, j = np.triu_indices(n, 1)
    design = np.ones((len(i), 1))
    if groups is not None:
        label = np.array(["|".join(sorted(x)) for x in zip(np.array(groups)[i], np.array(groups)[j])])
        design = (label[:, None] == np.unique(label)).astype(float)
    basis = np.linalg.qr(design)[0]

    def residual(v):
        v = v - basis @ (basis.T @ v)
        return v / max(np.linalg.norm(v), 1e-12)
    table = np.zeros((n, n))
    table[i, j] = ranks(pairs(predictor))
    table += table.T
    y = residual(ranks(pairs(target)))
    found, rng, hits = residual(table[i, j]) @ y, np.random.default_rng(seed), 0
    for _ in range(permutations):
        p = np.arange(n)
        for g in [None] if groups is None else np.unique(groups):
            members = p.copy() if g is None else np.flatnonzero(np.array(groups) == g)
            p[members] = rng.permutation(members)
        hits += abs(residual(table[p[i], p[j]]) @ y) >= abs(found) - 1e-12
    return float(found), (hits + 1) / (permutations + 1)


def explained_by_groups(target, groups):
    """The share of the variance of the pairs' ranks that the two LoRAs' groups explain."""
    i, j = np.triu_indices(len(target), 1)
    label = np.array(["|".join(sorted(x)) for x in zip(np.array(groups)[i], np.array(groups)[j])])
    y = ranks(pairs(target))
    fit = np.array([y[label == g].mean() for g in label])
    return 1 - (y - fit).var() / y.var()
