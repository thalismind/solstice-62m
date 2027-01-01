"""Regenerate the candidates, remeasure them, and save a sheet of selected outputs."""

from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from output_guided_noise_search import ARMS, COST, DESIGNS, RHO, bases, parents, proxy, random_pick, replay

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G
from solstice_hub import DEFAULT_CHECKPOINT

GRID = torch.linspace(1, 0, 21).tolist()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def features(x, raw_alpha):
    """uint8 decoded RGBA; rerank structure subset, no symmetry, centre or border priors."""
    from scipy import ndimage as ndi
    from distill import n_colours, outline

    op = x[..., 3] > 127
    lab, count = ndi.label(op, np.ones((3, 3)))
    count = int(count)
    sizes = np.bincount(lab.ravel())[1:]
    n = int(op.sum())
    fragments = n - int(sizes.max()) if count else 0
    neighbours = ndi.convolve(op.astype(int), np.ones((3, 3)), mode='constant') - op
    stray = int((op & (neighbours <= 1)).sum())
    holes = int((ndi.binary_fill_holes(op) & ~op).sum())
    cov, breaks, _ = outline(x)
    empty = int(n < 8)
    structure = 10 * empty + max(0, count - 1) + 0.15 * fragments + 0.3 * stray - 2 * cov + 3 * breaks
    lightness = chroma = 0.0
    if n:
        rgb = x[op, :3].astype(float) / 255
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        lms = np.cbrt(
            linear
            @ np.array(
                [
                    [0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005],
                ]
            ).T
        )
        L, a, b = (
            lms
            @ np.array(
                [
                    [0.2104542553, 0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660],
                ]
            ).T
        ).T
        lightness, chroma = float(L.mean()), float(np.hypot(a, b).mean())
    return dict(
        components=count,
        fragment_px=fragments,
        stray=stray,
        holes=holes,
        outline_cov=cov,
        outline_brk=breaks,
        empty=empty,
        structure=structure,
        occupancy=n / op.size,
        softness=float(np.maximum(0, 1 - np.abs(raw_alpha)).mean()),
        colours=n_colours(x),
        lightness=lightness,
        chroma=chroma,
    )


def diversity(images):
    pairs = []
    for x, y in combinations(images, 2):
        a, b = x[..., 3] > 127, y[..., 3] > 127
        union = (a | b).sum()
        # Two empty silhouettes aren't diverse.
        pairs.append((np.abs(x.astype(float) - y).mean() / 255, (a ^ b).sum() / max(1, union)))
    rgba, mask = np.mean(pairs, axis=0)
    return dict(rgba_diversity=float(rgba), mask_diversity=float(mask))


def unit(output):
    x = output if torch.is_tensor(output) else output.pooler_output
    return (x / x.norm(dim=-1, keepdim=True)).float()


class Siglip:
    """google/siglip-so400m-patch14-384; local frozen snapshot only."""

    def __init__(self, folder, device):
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.proc = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True, torch_dtype=torch.float16)
            .to(device)
            .eval()
        )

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
            for rgba in images[i : i + 32]:
                bg = Image.new('RGBA', (32, 32), 'white')
                bg.alpha_composite(Image.fromarray(rgba))
                pil.append(bg.convert('RGB').resize((384, 384), Image.Resampling.NEAREST))
            pixels = self.proc(images=pil, return_tensors='pt')['pixel_values'].to(self.device).half()
            encoded = unit(self.model.get_image_features(pixel_values=pixels))
            sims = (encoded[:, None, :] * self.text[indices[i : i + 32]]).sum(-1)
            out.extend(sims.cpu().tolist())
        return out


class Counted:
    """Charge row-forwards, not pack launches; observe both CFG branches at the public seam."""

    def __init__(self, model, costs, key):
        self.model, self.costs, self.key = model, costs, key

    def __getattr__(self, name):
        return getattr(self.model, name)

    def call(self, x, *args, **kwargs):
        self.costs[self.key] += len(x)
        return self.model.call(x, *args, **kwargs)


@torch.inference_mode()
def self_loss(teacher, images, condition):
    # Re-encode decoded RGBA. Six conditional-only passes; no CFG, prior estimate or feedback.
    x = torch.as_tensor(images, device=teacher.device).float().permute(0, 3, 1, 2)
    alpha = x[:, 3:] > 127
    x = torch.cat(((x[:, :3] / 127.5 - 1) * alpha, alpha.float() * 2 - 1), dim=1)
    total = torch.zeros(len(x), device=teacher.device)
    for seed in (10000, 10001):
        rng = torch.Generator(device=teacher.device).manual_seed(seed)
        noise = torch.randn(x.shape, device=teacher.device, generator=rng)
        for t in (0.3, 0.5, 0.7):
            xt = (1 - t) * x + t * noise
            v = teacher.call(xt, t, condition, 1.0, None)
            total += (xt - t * v - x).square().flatten(1).mean(1)
    return (total / 6).cpu().tolist()


def innovations(device, seeds, slot):
    return torch.stack(
        [
            torch.randn(
                (4, 32, 32),
                device=device,
                dtype=torch.float32,
                generator=torch.Generator(device=device).manual_seed(base + slot),
            )
            for base in seeds
        ]
    )


def render(model, z, cond, uncond):
    return G._integrate(model, z, GRID, 'euler', cond, uncond, 4.0)


@torch.inference_mode()
def arm_run(arm, rep, student, teacher, sig, groups):
    seeds = bases(rep)
    start = student.costs.copy()
    priors, images, scores, records = [], [], [], []
    for slot in range(8):
        pivot = parents(arm, seeds, scores)
        z = innovations(student.device, seeds, slot)
        if pivot is not None:
            z = RHO * torch.stack([priors[j][i] for i, j in enumerate(pivot)]) + (1 - RHO**2) ** 0.5 * z
        x = render(student, z, *groups)
        require(torch.isfinite(x).all().item(), 'invalid endpoint')
        rgba = np.stack(G.to_images(x))
        sims = sig.score(rgba, list(range(32)))
        student.costs['images'] += len(sims)
        require(len(sims) == 32, 'missing verifier row')
        batch = []
        for i, (sim, foil) in enumerate(sims):
            f = features(rgba[i], x[i, 3].cpu().numpy())
            f.update(alignment=sim, contrast=sim - foil)
            batch.append(
                dict(
                    design=DESIGNS[i]['design'],
                    seed=seeds[i] + slot,
                    slot=slot,
                    parent=None if pivot is None else pivot[i],
                    score=proxy(f),
                    rgba_sha256=hashlib.sha256(rgba[i].tobytes()).hexdigest(),
                    **f,
                )
            )
        scores.append([r['score'] for r in batch])
        require(np.isfinite(scores).all(), 'nonfinite score')
        priors.append(z)
        images.append(rgba)
        records.append(batch)
    winners = np.argmax(scores, axis=0).tolist()
    # Independent audit only after selection. Reuse exactly the same audit noise across slots and arms.
    for batch, rgba in zip(records, images):
        values = self_loss(teacher, rgba, groups[0])
        for row, v in zip(batch, values):
            row['self_loss'] = v
    cost = dict(student.costs - start)
    require(cost == COST, 'unexpected work')
    return winners, records, np.stack(images)


@torch.inference_mode()
def redraw(out):
    from huggingface_hub import snapshot_download

    out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    encoder = G.TextEncoder('prism-60m', device, 'fp32')
    groups = encoder.encode_many([d['prompt'] for d in DESIGNS])
    del encoder
    costs = Counter()
    root = Path(DEFAULT_CHECKPOINT).parent
    student = Counted(G.make_backend(root / 'student-20-step.safetensors', device, engine='torch'), costs, 'student')
    teacher = Counted(G.make_backend(root / 'teacher.safetensors', device, engine='torch'), costs, 'audit')
    require(
        (student.steps, student.guided, student.sampler, student.self_cond, teacher.guided)
        == (20, True, 'euler', False, False),
        'model mismatch',
    )
    folder = snapshot_download(
        'google/siglip-so400m-patch14-384',
        revision='9fdffc58afc957d1a03a25b10dba0329ab15c2a3',
        allow_patterns=['*.json', 'spiece.model', 'model.safetensors'],
    )
    sig = Siglip(folder, device)
    sig.encode(DESIGNS)
    selected = defaultdict(list)
    path = out / 'candidates.jsonl'
    with path.open('w') as f:
        for rep, order in enumerate((ARMS, ARMS[::-1])):
            blocks = {arm: arm_run(arm, rep, student, teacher, sig, groups) for arm in order}
            for arm in ARMS:
                winners, records, images = blocks[arm]
                print(json.dumps(dict(repeat=rep, arm=arm, winners=winners, cost=COST)), file=f)
                for batch in records:
                    for row in batch:
                        print(json.dumps(row, separators=(',', ':'), allow_nan=False), file=f)
                for i, winner in enumerate(winners):
                    selected[arm].append(images[winner, i])
                    if arm == 'independent':
                        selected['random_pick'].append(images[random_pick(rep, i), i])
    report = replay(path)
    sheet = Image.new('RGB', (128, 128), '#dddddd')
    for j, name in enumerate(('random_pick', 'independent', 'random_pivot', 'local')):
        frames = selected[name]
        div = [diversity(pair) for pair in zip(frames[:32], frames[32:])]
        report['summary'][name].update({k: float(np.mean([r[k] for r in div])) for k in div[0]})
        for i, rgba in enumerate(frames[:4]):
            im = Image.fromarray(rgba)
            sheet.paste(im, (32 * j, 32 * i), im)
    sheet.resize((512, 512), Image.Resampling.NEAREST).save(out / 'examples.png')
    (out / 'diagnostics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report
