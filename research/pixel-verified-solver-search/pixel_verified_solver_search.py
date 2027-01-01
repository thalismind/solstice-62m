"""Matched Turbo 8 coordinate fits. Replay saved measurements by default, without models."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / 'optimized-timestep-placement')]
import fit_timesteps as fitter
import generate as G

SHIFTS = (.8, .95, 1.05, 1.25)
SPLIT = json.loads((HERE / 'development.json').read_text())


def fit(measure):
    """Cache paired rows by exact grid. Only the controls set the two population scales."""
    rows = {}
    controls = []

    def control(grid):
        controls.append(tuple(grid))
        rows[tuple(grid)] = measure(grid)
        return 0.

    fitter.fit_grid(control, 8, 'euler', True, 4., SHIFTS, 0)
    pooled = np.ascontiguousarray(np.concatenate(list(rows.values()))[:, 1:].T)
    centre, scale = pooled.mean(axis=1), pooled.std(axis=1)
    if not np.all(scale > 0):
        raise ValueError('constant or invalid control feature')
    scores, selected = {}, {}
    for objective in ('mse', 'pixel'):
        def score(grid):
            key = tuple(grid)
            if key not in rows:
                rows[key] = measure(grid)
            mse, structure, alignment = np.ascontiguousarray(np.asarray(rows[key], dtype=float).T).mean(axis=1)
            z_structure, z_alignment = (np.array([structure, alignment]) - centre) / scale
            scores[key] = dict(mse=mse, pixel=z_structure-z_alignment, structure=structure, alignment=alignment)
            return scores[key][objective]

        result, _ = fitter.fit_grid(score, 8, 'euler', True, 4., SHIFTS, 2)
        selected[objective] = tuple(result['fitted'])
    return controls, selected, scores, rows


def save(path, rows):
    with path.open('w') as f:
        for grid, data in rows.items():
            print(json.dumps(dict(times=grid, rows=data), allow_nan=False), file=f)


def replay():
    records = [json.loads(line) for line in (HERE / 'scores.jsonl').read_text().splitlines()]
    data = {tuple(r['times']): r['rows'] for r in records}
    n = len(SPLIT['rows']) * len(SPLIT['seeds'])
    if any(np.shape(r) != (n, 3) or not np.isfinite(r).all() for r in data.values()):
        raise ValueError('invalid score rows')
    result = fit(lambda grid: data[tuple(grid)])
    if list(result[3]) != [tuple(r['times']) for r in records]:
        raise ValueError('search path changed')
    return result


def structure(x):
    from scipy import ndimage as ndi
    from distill import outline

    op = x[..., 3] > 127
    lab, count = ndi.label(op, np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    n = int(op.sum())
    fragments = n - int(sizes.max()) if count else 0
    neighbours = ndi.convolve(op.astype(int), np.ones((3, 3)), mode='constant') - op
    stray = int((op & (neighbours <= 1)).sum())
    cov, breaks, _ = outline(x)
    return 10 * (n < 8) + max(0, count - 1) + .15 * fragments + .3 * stray - 2 * cov + 3 * breaks


def unit(output):
    x = output if torch.is_tensor(output) else output.pooler_output
    return (x / x.norm(dim=-1, keepdim=True)).float()


class Siglip:
    """google/siglip-so400m-patch14-384; local frozen snapshot only."""
    def __init__(self, folder, device):
        from transformers import AutoModel, AutoProcessor
        self.device = device
        self.proc = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                               torch_dtype=torch.float16).to(device).eval()

    @torch.inference_mode()
    def encode(self, designs):
        prompts = ['pixel art of ' + d[k] for d in designs for k in ('prompt', 'foil')]
        inputs = self.proc(text=prompts, padding='max_length', return_tensors='pt').to(self.device)
        self.text = unit(self.model.get_text_features(**inputs)).view(len(designs), 2, -1)

    @torch.inference_mode()
    def score(self, images, indices):
        out = []
        for i in range(0, len(images), 32):
            pil = []
            for rgba in images[i:i + 32]:
                bg = Image.new('RGBA', (32, 32), 'white')
                bg.alpha_composite(Image.fromarray(rgba))
                pil.append(bg.convert('RGB').resize((384, 384), Image.Resampling.NEAREST))
            pixels = self.proc(images=pil, return_tensors='pt')['pixel_values'].to(self.device).half()
            encoded = unit(self.model.get_image_features(pixel_values=pixels))
            sims = (encoded[:, None, :] * self.text[indices[i:i + 32]]).sum(-1)
            out.extend(sims.cpu().tolist())
        return out


def examples(columns):
    sheet = Image.new('RGB', (4 * 32, 4 * 32), '#dddddd')
    for j, column in enumerate(columns):
        for i, x in enumerate(column[:4]):
            im = Image.fromarray(x)
            sheet.paste(im, (32*j, 32*i), im)
    return sheet.resize((512, 512), Image.Resampling.NEAREST)


@torch.inference_mode()
def refit(out):
    from huggingface_hub import snapshot_download
    from solstice_hub import DEFAULT_CHECKPOINT, checkpoint

    out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    root = Path(DEFAULT_CHECKPOINT).parent
    student = G.TorchBackend(checkpoint(root / 'student-8-step.safetensors'), device)
    teacher = G.TorchBackend(checkpoint(root / 'teacher.safetensors'), device)
    encoder = G.TextEncoder('prism-60m', device, 'fp32')
    folder = snapshot_download('google/siglip-so400m-patch14-384', revision='9fdffc58afc957d1a03a25b10dba0329ab15c2a3',
                               allow_patterns=['*.json', 'spiece.model', 'model.safetensors'])
    sig = Siglip(folder, device)
    designs, seeds = SPLIT['rows'], SPLIT['seeds']
    sig.encode(designs)
    cond, uncond = encoder.encode_many([d['prompt'] for d in designs])
    n = len(designs)

    def draw(model, times=None):
        return torch.cat([fitter.sample(model, cond, uncond, model.steps, 4., seed, model.sampler,
                                        batch=n, seeds=[seed]*n, timesteps=times) for seed in seeds])

    target = draw(teacher)
    previews = {}

    def measure(grid):
        raw = draw(student, grid)
        errors = (raw - target).square().flatten(1).mean(1).cpu().tolist()
        images = np.stack(G.to_images(raw))
        previews[tuple(grid)] = images[:4].copy()
        sims = sig.score(images, list(range(n)) * len(seeds))
        return [[err, structure(x), sim] for err, x, (sim, _) in zip(errors, images, sims)]

    controls, selected, scores, rows = fit(measure)
    save(out / 'scores.jsonl', rows)
    columns = [previews[key] for key in (controls[0], selected['mse'], selected['pixel'])]
    examples(columns + [np.stack(G.to_images(target[:4]))]).save(out / 'examples.png')
    return controls, selected, scores, rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', type=Path, help='draw with CUDA and write to a new directory')
    args = parser.parse_args()
    controls, selected, scores, rows = refit(args.refit) if args.refit else replay()
    print(len(rows), 'distinct schedules')
    print('schedule   MSE       pixel      structure  alignment')
    for label, key in [*zip(('uniform', *SHIFTS), controls), *selected.items()]:
        print(f'{label!s:10}', ' '.join(f'{x:10.6f}' for x in scores[key].values()))
    for label, key in selected.items():
        print(label, key)
