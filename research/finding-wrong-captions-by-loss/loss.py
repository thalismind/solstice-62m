"""How badly a caption fits its sprite, by the model's own loss.

The sprite gets noise at a few levels, and the model predicts it back once with its caption and once with a reference: the
LoRA's trigger alone, or an empty prompt. The fit is

    loss with the caption / loss with the reference

averaged over the levels and noise draws before dividing. A caption that helps gives a low number; the highest ones are
the captions to check. The noise depends on the sprite's name, the level and the draw only, so every caption and every
model meets the same noise.
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # the repository's own scripts
import train_lora  # noqa: E402

LEVELS, DRAWS = (0.6, 0.7, 0.8, 0.9), 2


def read_set(folder):
    """(float sprites in the model's range, captions, file names) of a folder train_lora.py could train on."""
    images, captions, files = train_lora.read_folder(folder, names=True)
    return train_lora.to_x0(images, torch.device("cpu")), captions, files


def encode(encoder, texts):
    parts = [encoder.encode_many(texts[i:i + 64])[0] for i in range(0, len(texts), 64)]
    return tuple(torch.cat(z) for z in zip(*parts))


@torch.inference_mode()
def losses(backend, x0, names, condition, levels=LEVELS, draws=DRAWS, batch=128):
    """The training loss of every sprite, [sprites, levels, draws]. condition: a row for each sprite. The weighting is
    the one the model was trained with; self-conditioning is left out."""
    out = torch.zeros(len(x0), len(levels), draws)
    for i in range(0, len(x0), batch):
        x, part = x0[i:i + batch].to(backend.device), names[i:i + batch]
        rows = tuple(c[i:i + batch] for c in condition)
        for j, t in enumerate(levels):
            for d in range(draws):
                noise = torch.stack([torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(
                    zlib.crc32(f"{n}|{t:g}|{d}".encode()))) for n in part]).to(x)
                v = backend.call((1 - t) * x + t * noise, t, rows, 1.0, torch.zeros_like(x)).float()
                out[i:i + len(x), j, d] = (train_lora.loss_weights(x) * (v - (noise - x)) ** 2).mean((1, 2, 3)).cpu()
    return out.numpy()


def fit(own, reference):
    """[sprites]: the higher, the worse the caption."""
    return own.mean((1, 2)) / reference.mean((1, 2))


def auc(wrong, right):
    """The chance that a sprite with a wrong caption is ranked above another one with its own: 0.5 is a guess. wrong[i]
    and right[i] are the same sprite, which is never compared with itself. NaN in wrong: no such caption."""
    above = (wrong[:, None] > right[None]) + 0.5 * (wrong[:, None] == right[None])
    np.fill_diagonal(above, np.nan)
    return float(np.nanmean(above[~np.isnan(wrong)]))


def interval(wrong, right, draws=2000, seed=0):
    """95% bootstrap interval of auc over the sprites."""
    rng, n, found = np.random.default_rng(seed), len(right), []
    above = (wrong[:, None] > right[None]) + 0.5 * (wrong[:, None] == right[None])
    above[np.isnan(wrong)] = np.nan
    np.fill_diagonal(above, np.nan)
    for _ in range(draws):
        k = rng.integers(0, n, n)
        found.append(np.nanmean(above[np.ix_(k, k)]))
    return tuple(np.quantile(found, [0.025, 0.975]).tolist())


def found_in_worst(wrong, right, share=0.1, planted=0.05, draws=200, seed=0):
    """Give a random `planted` share of the sprites their wrong caption and the rest their own: the share of the wrong
    ones that lands in the worst `share` of the list."""
    rng, n = np.random.default_rng(seed), len(right)
    able = np.flatnonzero(~np.isnan(wrong))
    k, top, hits = min(max(1, round(planted * n)), len(able)), max(1, round(share * n)), []
    for _ in range(draws):
        chosen = rng.choice(able, k, replace=False)
        score = right.copy()
        score[chosen] = wrong[chosen]
        hits.append(np.isin(np.argsort(-score, kind="stable")[:top], chosen).sum() / k)
    return float(np.mean(hits))
