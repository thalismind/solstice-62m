"""Score the simple predictors on LoRAs and subjects they were not fitted on. Runs on the CPU.

    python research/semantic-residual-transfer/baselines.py runs/srt/captures

  linear filter      one 3x3 convolution of D per noise level (4x4x3x3 = 144 numbers), fitted on the other LoRAs
  weighted average   the other LoRAs' own corrections for the same noisy sprite, weighted by how similar their triggers
                     are in the text encoder. It needs every other LoRA at run time.
  fixed picture      for LoRAs that fill the canvas: the average correction of the other canvas-filling LoRAs, one
                     picture per noise level

A LoRA is always scored with itself and its variants left out. Settings (ridge, sharpness of the weights, overall
strength) are chosen on the remaining LoRAs, never on the one being scored.
"""
import argparse
import json
from pathlib import Path

import srt
import torch
import torch.nn.functional as F

RIDGES = [10.0 ** (k / 2) for k in range(-10, 9)]
SHARPNESS = (0, 2, 5, 10, 20, 40)   # weight = exp(sharpness * cosine); 0 is a plain average


def add(stats):
    return tuple(sum(z) for z in zip(*stats))


def filter_stats(d, target):
    """What a least-squares fit of the filter needs: normal matrix, right-hand side, and the target's energy. The
    filter's output also has its part along D removed, so that part leaves the normal matrix too."""
    gram, rhs = torch.zeros(144, 144, dtype=torch.double), torch.zeros(144, dtype=torch.double)
    unit = F.normalize(d.flatten(1), dim=1).view_as(d)
    for i in range(0, len(d), 64):
        patches = F.unfold(d[i:i + 64], 3, padding=1).double()          # [n, 36, pixels]
        flat = patches.transpose(1, 2).reshape(-1, 36)
        along = torch.bmm(unit[i:i + 64].double().flatten(2), patches.transpose(1, 2)).flatten(1)
        gram += torch.kron(torch.eye(4, dtype=torch.double), flat.T @ flat) - along.T @ along
        rhs += torch.bmm(target[i:i + 64].double().flatten(2), patches.transpose(1, 2)).sum(0).flatten()
    return gram, rhs, target.double().square().sum()


def fit(stats):
    """The filter for every ridge at once [144, ridges]."""
    values, vectors = torch.linalg.eigh(stats[0])
    along = vectors.T @ stats[1]
    size = stats[0].diagonal().mean()
    return torch.stack([vectors @ (along / (values.clamp_min(0) + r * size)) for r in RIDGES], 1)


def filter_error(weights, stats):
    return (weights * (stats[0] @ weights)).sum(0) - 2 * (stats[1][:, None] * weights).sum(0) + stats[2]


def linear_filter(train, test, families):
    """Squared error on each LoRA's test rows. The ridge is the one that does best on each other family in turn."""
    groups = sorted(set(families))
    total = {g: add([s for s, f in zip(train, families) if f == g]) for g in groups}
    everything, errors = add(list(total.values())), {}

    def without(stats, group):
        return tuple(a - b for a, b in zip(stats, total[group]))

    for g in groups:
        rest = without(everything, g)
        inner = sum(filter_error(fit(without(rest, h)), total[h]) for h in groups if h != g)
        best = int(inner.argmin())
        weights = fit(rest)[:, best:best + 1]
        for i, f in enumerate(families):
            if f == g:
                errors[i] = filter_error(weights, test[i]).item()
    return [errors[i] for i in range(len(families))]


def mixing_stats(target, corrections, unit):
    """For mixes of the LoRAs' corrections R_i as a prediction of LoRA k's target, both without their part along D_k:
    A[i, k] = <R_i, target_k> and K[k, i, j] = <R_i, R_j>, summed over rows."""
    a = torch.einsum("ird,krd->ik", corrections, target).double()
    along = torch.einsum("ird,krd->ikr", corrections, unit).double()
    k = torch.einsum("ird,jrd->ij", corrections, corrections).double() - torch.einsum("ikr,jkr->kij", along, along)
    return a, k


def weighted_average(train, test, energy, similarity, families):
    """Squared error on each LoRA's test rows. energy: each target's energy on the training rows."""
    (a, k), (a_test, k_test, energy_test) = train, test
    n, errors = len(families), {}

    def weights(i, sharpness, also_out=None):
        ok = torch.tensor([f not in (families[i], also_out) for f in families])
        w = torch.exp(similarity[i] * sharpness) * ok
        return w / w.sum()

    for g in sorted(set(families)):
        best = None
        for sharpness in SHARPNESS:
            top = bottom = 0.0
            for i in range(n):
                if families[i] != g:
                    w = weights(i, sharpness, g)
                    top += (w @ a[:, i] / energy[i]).item()
                    bottom += (w @ k[i] @ w / energy[i]).item()
            gain = max(0.0, top / bottom)
            explained = 2 * gain * top - gain ** 2 * bottom
            if best is None or explained > best[0]:
                best = (explained, sharpness, gain)
        _, sharpness, gain = best
        for i in range(n):
            if families[i] == g:
                w = weights(i, sharpness)
                errors[i] = (energy_test[i] - 2 * gain * (w @ a_test[:, i]) + gain ** 2 * (w @ k_test[i] @ w)).item()
    return [errors[i] for i in range(n)]


def text_similarity(captures):
    """Cosine between the triggers' average effect on the pooled text, with the average trigger taken out."""
    e = F.normalize(captures.text()[1].mean(1), dim=1)
    e = F.normalize(e - e.mean(0), dim=1)
    return (e @ e.T).double()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("captures", type=Path)
    p.add_argument("--out", type=Path, help="write every score as JSON")
    a = p.parse_args(argv)
    c = srt.Captures(a.captures)
    if len(set(c.families)) < 3:
        raise SystemExit("needs at least three unrelated LoRAs: one to score, two to fit and choose settings on")
    names, canvas = c.names, [i for i, fills in enumerate(c.canvas) if fills]
    similarity = text_similarity(c)
    methods = ["linear filter", "weighted average"] + (["fixed picture"] if len(canvas) > 1 else [])
    error, energy = {m: torch.zeros(len(names), dtype=torch.double) for m in methods}, torch.zeros(len(names), dtype=torch.double)
    for step in range(len(srt.INDICES)):
        filters, targets, corrections, units = ([], []), [], [], []
        for name in names:
            d, r = c.pair(name, step)
            target = srt.perp(r, d)
            for part, rows in zip(filters, (~c.test, c.test)):
                part.append(filter_stats(d[rows], target[rows]))
            targets.append(target.flatten(1))
            corrections.append(r.flatten(1))
            units.append(F.normalize(d.flatten(1), dim=1))
        targets, corrections, units = (torch.stack(z) for z in (targets, corrections, units))
        train_energy, test_energy = (torch.stack([s[2] for s in part]) for part in filters)
        energy += test_energy
        error["linear filter"] += torch.tensor(linear_filter(*filters, c.families))
        mixes = [mixing_stats(targets[:, rows], corrections[:, rows], units[:, rows]) for rows in (~c.test, c.test)]
        error["weighted average"] += torch.tensor(
            weighted_average(mixes[0], (*mixes[1], test_energy), train_energy, similarity, c.families))
        for i in canvas if len(canvas) > 1 else ():
            picture = torch.stack([targets[j][~c.test].mean(0) for j in canvas if j != i]).mean(0)
            unit = units[i][c.test]
            guess = picture - unit * (unit @ picture)[:, None]
            error["fixed picture"][i] += (targets[i][c.test] - guess).double().square().sum()
        print(f"noise level t = {srt.TIMES[step]:.2f} done", flush=True)
    scores = {m: {n: (1 - error[m][i] / energy[i]).item() for i, n in enumerate(names)
                  if m != "fixed picture" or i in canvas} for m in methods}
    print()
    for m in methods:
        srt.summarise(m, scores[m], c)
    if a.out:
        a.out.write_text(json.dumps(scores, indent=1) + "\n")
    return scores


if __name__ == "__main__":
    main()
