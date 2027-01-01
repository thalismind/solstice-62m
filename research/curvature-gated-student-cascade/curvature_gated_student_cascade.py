"""Recompute equal-budget allocations from the saved Turbo draws, or capture them again."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generate as G

STEPS = (2, 4, 8, 20)
SEEDS = (42, 43)


def cases():
    with (HERE / 'prompts.tsv').open() as f:
        prompts = list(csv.DictReader(f, delimiter='\t'))
    return [dict(**row, seed=seed, id=f'dev-{i:02d}-{seed}')
            for i, row in enumerate(prompts) for seed in SEEDS]


def acceleration(times, velocities):
    """Last finite difference, over all four channels. Times are evaluation times, excluding zero."""
    return ((velocities[-1] - velocities[-2]).norm() / abs(times[-1] - times[-2])).item()


@torch.inference_mode()
def draw(model, condition, initial):
    # Guided Euler only. Restart each checkpoint from the stored row, not the preview endpoint.
    x = initial.to(model.device, copy=True)
    times = torch.linspace(1, 0, model.steps + 1).tolist()
    velocities = []
    for t, end in zip(times, times[1:]):
        v = model.call(x, t, condition, 4.)
        if model.steps in (2, 4):
            velocities.append(v[0])
        x = x + (end - t) * v
    return x, acceleration(times[:-1], velocities) if velocities else None


def rank(ids, scores, quota):
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite acceleration')
    tie = [hashlib.sha256(name.encode()).digest() for name in ids]
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], tie[i]))
    return np.isin(np.arange(len(ids)), order[:quota])


def disagreement(x, y):
    a, b = x[..., 3] != 0, y[..., 3] != 0
    joint = a & b
    rgb = np.abs(x[joint, :3].astype(float) - y[joint, :3]).mean() if joint.any() else 0.
    return [float((a ^ b).sum()), float(rgb)]


def allocate(ids, scores, frames):
    """Each restart replaces one preview with its own reference, so its two differences vanish."""
    results = {}
    for p in (8, 4, 2):
        diff = np.array([disagreement(a, b) for a, b in zip(frames[p], frames[20])])
        stats = dict(all=diff.mean(0).tolist(), per_case=dict(zip(ids, diff.tolist())))
        if p != 8:
            quota, remainder = divmod((8 - p) * len(ids), 20)
            if remainder:
                raise ValueError('cannot spend this budget exactly')
            mask = rank(ids, [scores[i][str(p)] for i in ids], quota)
            stats.update(restarted=np.array(ids)[mask].tolist(), gated=(diff * (~mask[:, None])).mean(0).tolist(),
                         expected_random=(diff.mean(0) * (1 - quota / len(ids))).tolist())
        results[p] = stats
    return results


def save(folder, scores, frames):
    # One prompt per row. For each of the two seeds, store the four RGBA endpoints side by side.
    tiles = np.stack([frames[p] for p in STEPS], axis=1).reshape(-1, 8, 32, 32, 4)
    atlas = tiles.transpose(0, 2, 1, 3, 4).reshape(-1, 256, 4)
    Image.fromarray(atlas).save(folder / 'endpoints.png')
    (folder / 'acceleration.json').write_text(json.dumps(scores, indent=2, allow_nan=False) + '\n')
    im = Image.fromarray(np.concatenate([tiles[i, :4].transpose(1, 0, 2, 3).reshape(32, 128, 4)
                                         for i in (0, 5, 10, 15)]))
    bg = Image.new('RGB', im.size, '#dddddd')
    bg.paste(im, mask=im)
    bg.resize((512, 512), Image.Resampling.NEAREST).save(folder / 'examples.png')


def read_draws(folder):
    ids = [row['id'] for row in cases()]
    scores = json.loads((folder / 'acceleration.json').read_text())
    with Image.open(folder / 'endpoints.png') as im:
        if im.mode != 'RGBA' or im.size != (256, 32 * len(ids) // 2) or list(scores) != ids:
            raise ValueError('case layout mismatch')
        tiles = np.asarray(im).reshape(-1, 32, 8, 32, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 4, 32, 32, 4)
    return ids, scores, {p: tiles[:, j] for j, p in enumerate(STEPS)}


def replay(folder):
    return allocate(*read_draws(folder))


def load_students(device):
    root = Path(G.solstice_hub.DEFAULT_CHECKPOINT).parent
    models = {p: G.make_backend(root / f'student-{p}-step.safetensors', device, engine='torch') for p in STEPS}
    for p, model in models.items():
        if (model.steps, model.sampler, model.guided, model.self_cond) != (p, 'euler', True, False):
            raise ValueError(f'not Turbo {p}')
    return models, G.TextEncoder('prism-60m', device, 'fp32')


def noise_bank(rows, device):
    return torch.cat([torch.randn((1, 4, 32, 32), device=device, dtype=torch.float32,
                                   generator=torch.Generator(device=device).manual_seed(row['seed'])) for row in rows])


@torch.inference_mode()
def capture(folder):
    folder.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    models, encoder = load_students(device)
    rows = cases()
    cond, _ = encoder.encode_many([r['prompt'] for r in rows[::2]])
    noise = noise_bank(rows, device)
    np.save(folder / 'noise.npy', noise.cpu().numpy(), allow_pickle=False)
    initial = torch.from_numpy(np.load(folder / 'noise.npy', allow_pickle=False))
    scores, frames = {}, {p: [] for p in STEPS}
    for i, row in enumerate(rows):
        scores[row['id']] = {}
        condition = tuple(c[i//2:i//2 + 1] for c in cond)
        for p, model in models.items():
            x, score = draw(model, condition, initial[i:i+1])
            frames[p].append(np.asarray(G.to_image(x)))
            if score is not None:
                scores[row['id']][str(p)] = score
    save(folder, scores, frames)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, help='draw with CUDA and write to a new directory')
    args = parser.parse_args()
    if args.capture:
        capture(args.capture)
    for steps, row in replay(args.capture or HERE).items():
        print(steps, {key: val for key, val in row.items() if key != 'per_case'})
