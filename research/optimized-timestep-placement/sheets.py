"""Replay the two-sweep comparison. No fitting or selection on held-out scores."""
import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from fit_timesteps import G, sample, solstice_hub, validate_timesteps
from reporting import arms, comparison_plan, page, report


PROTOCOL = dict(format='solstice-timesteps-v1', steps=8, sampler='euler', evaluations_per_sprite=8,
                guidance=4., text_encoder='prism-60m', reference_sampler='heun', reference_steps=30,
                seeds=[1, 2, 3, 4], held_out_seeds=[11, 12, 13, 14], pack=32, sweeps=2,
                shifts=[0.8, 0.95, 1.05, 1.25],
                checkpoint_sha256='45fadbfab8d53c2dec34d99941b18e192469dc31ff11b6f3967e9bf06b7d8d1e',
                reference_sha256='cef2731f5db023e5be5b1e8d8e72ba494abaa4b709bbb14e1bee16dc442514ef')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', required=True, type=Path)
    parser.add_argument('--inputs', required=True, type=Path, help='folder with calibration.txt, holdout.txt, groups.txt')
    parser.add_argument('--out', required=True, type=Path, help='new folder for scores and sheets')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args(argv)
    out = args.out

    def write_json(name, data):
        (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    f = json.loads(args.fit.read_text(encoding='utf-8'))
    for key, value in PROTOCOL.items():
        if f.get(key) != value:
            parser.error(f'fit does not match the two-sweep protocol: {key}')
    grids = {'uniform': None, 'fitted': validate_timesteps(f['timesteps'], 8, 'euler', True, 4.),
             'shifted': validate_timesteps(f['shifted_timesteps'], 8, 'euler', True, 4.)}
    plan = comparison_plan(f['dev_mse'], grids)
    groups = G.read_prompts(args.inputs / 'groups.txt')
    if len(groups) != 8 or len(set(groups)) != 8:
        parser.error('expected eight distinct groups in order')
    splits = {}
    for split, prefix, count in [('calibration', 'dev', 32), ('holdout', 'held_out', 64)]:
        path = args.inputs / (split + '.txt')
        prompts = G.read_prompts(path)
        if len(prompts) != count or G.file_sha256(path) != f[prefix + '_sha256']:
            parser.error(f'{split} prompts do not match the fit')
        splits[split] = (prefix, prompts)
    if set(splits['calibration'][1]).intersection(splits['holdout'][1]):
        parser.error('calibration and holdout must be disjoint')

    device = G.resolve_device(args.device)
    student = solstice_hub.checkpoint('pytorch/d62-1224/student-8-step.safetensors')
    teacher = solstice_hub.checkpoint('pytorch/d62-1224/teacher.safetensors')
    if f['checkpoint_sha256'] != G.file_sha256(student) or f['reference_sha256'] != G.file_sha256(teacher):
        parser.error('checkpoint files do not match the fit')
    turbo = G.make_backend(student, device)
    regular = G.make_backend(teacher, device)
    if not turbo.guided or regular.guided:
        parser.error('expected Turbo and Regular, respectively')
    enc = G.TextEncoder('prism-60m', device)
    out.mkdir(parents=True)
    write_json('environment.json', dict(python=platform.python_version(), device=str(device),
        gpu=torch.cuda.get_device_name() if device.type == 'cuda' else None,
        cuda=torch.version.cuda, encoder=G.TEXT_ENCODERS['prism-60m'], groups_sha256=G.file_sha256(args.inputs / 'groups.txt'),
        packages={p: version(p) for p in ['torch','numpy','safetensors','transformers','pillow','tokenizers','huggingface_hub']}))
    write_json('shifted.json', {k: (f['shifted_timesteps'] if k == 'timesteps' else f[k]) for k in
        ['format', 'timesteps', 'steps', 'sampler', 'guidance', 'checkpoint_sha256', 'text_encoder']})
    summary, rows, key = {'comparison_plan': plan}, [], []
    for folder in ['sheets', 'blind']:
        (out / folder).mkdir()
    for split, (prefix, prompts) in splits.items():
        seeds = f['seeds' if prefix == 'dev' else 'held_out_seeds']
        loss = np.full((len(prompts), len(seeds), len(arms)), np.nan)
        sprites = {}
        for start in range(0, len(prompts), f['pack']):
            chunk = prompts[start:start+f['pack']]
            cond, uncond = enc.encode_many(chunk)
            for i, seed in enumerate(seeds):
                kwargs = dict(condition=cond, uncondition=uncond, seed=seed, seeds=[seed]*len(chunk),
                              batch=len(chunk), guidance=4.)
                ref = G.sample(regular, steps=30, sampler='heun', **kwargs)
                images = {'reference': G.to_images(ref)}
                batch_loss = loss[start:start+len(chunk), i]
                for k, arm in enumerate(arms):
                    if arm in plan['identical_grid_aliases']:
                        continue
                    pred = sample(turbo, steps=8, sampler='euler', timesteps=grids[arm], **kwargs)
                    batch_loss[:, k] = (pred-ref).square().flatten(1).mean(1).cpu().numpy()
                    images[arm] = G.to_images(pred)
                for alias, original in plan['identical_grid_aliases'].items():
                    batch_loss[:, arms.index(alias)] = batch_loss[:, arms.index(original)]
                    images[alias] = images[original]
                for j, p in enumerate(chunk, start):
                    for a in images:
                        sprites[j, seed, a] = images[a][j-start]
                    rows.append([split, j+1, groups[j*len(groups)//len(prompts)], p, seed, *loss[j, i]])
                print(split, start, seed, 'replayed', flush=True)
        if not np.isfinite(loss).all():
            raise ValueError(f'non-finite endpoint loss on {split}')
        stats = summary[split] = report(loss, seeds, groups, plan)
        for arm in arms:
            np.testing.assert_allclose(stats['overall'][arm], f[prefix + '_mse'][arm], rtol=1e-5, atol=1e-7)
        print(split, stats, flush=True)
        for start in range(0, len(prompts), 8):
            sheet = out, split, start, prompts[start:start+8], sprites, seeds, plan
            page(*sheet)
            if split == 'holdout' and plan['blind_arms']:
                key.extend(page(*sheet, blind=True))
    with (out / 'scores.csv').open('w', encoding='utf-8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['split', 'prompt_id','group','prompt','seed',*arms])
        writer.writerows(rows)
    write_json('blind-key.json', key)
    write_json('summary.json', summary)


if __name__ == '__main__':
    main()
