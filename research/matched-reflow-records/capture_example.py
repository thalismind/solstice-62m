"""Make a small CPU capture using the public solver and a toy velocity, then audit it."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from matched_reflow_records import SEEDS, encode, project, require, sha, verify

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G


class ToyVelocity:
    guided, self_cond = False, True

    def __init__(self):
        self.calls = []

    def call(self, x, t, condition, guidance, sc):
        if not self.calls:
            self.start = sha(x.numpy().tobytes())
        self.calls.append(['u' if condition is None else 'c', t, len(x)])
        return x * .5 + (0 if condition is None else condition) + (0 if sc is None else sc * .125)


def capture(source):
    source.mkdir()
    prompts = ['negative offset', 'positive offset']
    offsets = [-.125, .125]
    condition = torch.tensor(offsets).view(-1, 1, 1, 1)
    times = torch.linspace(1, 0, 28).tolist()
    for seed in SEEDS:
        z = torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(seed)).repeat(len(prompts), 1, 1, 1)
        toy = ToyVelocity()
        x = G._integrate(toy, z.clone(), times, 'euler', condition, None, 4.)
        rgba = np.stack([np.asarray(image) for image in G.to_images(x)])
        np.savez(source / f'{seed}.npz', noise=z.numpy(), euler=x.numpy(), euler_rgba=rgba)
        trace = dict(start=toy.start, times=times, calls=toy.calls)
        (source / f'{seed}.json').write_bytes(encode({'euler': trace}))
    campaign = encode(dict(origin='cpu_toy_velocity', split='development',
                           prompts=prompts, offsets=offsets, seeds=SEEDS, solver='euler', times=times,
                           guidance=4, self_conditioning=True,
                           sha256={p.name: sha(p.read_bytes()) for p in source.iterdir()}))
    (source / 'campaign.json').write_bytes(campaign)
    return sha(campaign)


def run(root):
    root.mkdir(parents=True)
    source = root / 'source'
    campaign_id = capture(source)
    for name, pairs in [('baseline', False), ('paired', True)]:
        folder = root / name
        folder.mkdir()
        for path, data in project(source, campaign_id, pairs).items():
            (folder / path).write_bytes(data)
        verify(folder, source, campaign_id, pairs)
    baseline = (root / 'baseline/unselected.jsonl').read_bytes()
    require(baseline == (root / 'paired/unselected.jsonl').read_bytes(), 'baseline changed')
    records = [json.loads(line) for line in baseline.splitlines()]
    print('Campaign SHA-256:', campaign_id)
    print('Records:', len(records), 'Distinct starts:', len({r['z']['sha256'] for r in records}))
    print('Unlabeled pairs:', len((root / 'paired/pairs.jsonl').read_bytes().splitlines()))
    print('Both unselected files SHA-256:', sha(baseline))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='new output directory')
    run(parser.parse_args().directory)
