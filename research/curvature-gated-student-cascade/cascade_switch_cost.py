"""Audit saved warm timings on CPU. Only --measure loads the four CUDA students."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

import curvature_gated_student_cascade as cascade

ARMS = (8, 4, 2)
QUOTA = {8: 0, 4: 8, 2: 12}
ORDERS = (ARMS, *itertools.permutations(ARMS))  # Block zero warms each policy.
CELLS = cascade.HERE / 'switch_cells.jsonl'
NOISE_SHA256 = {
    42: '3a733136eefbb8bacb345d91357599d411e72fa36eb6517aea4d5952db9b617a',
    43: '9de4a8fb6b196585857e891a3b57ab4ed7aff190cc969cdf0eb46c684f8581cb',
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode_conditions(encoder, rows):
    prompts = list(dict.fromkeys(r['prompt'] for r in rows))
    cond, _ = encoder.encode_many(prompts)
    table = {name: tuple(c[i:i + 1] for c in cond) for i, name in enumerate(prompts)}
    return [table[r['prompt']] for r in rows]


class Counted:
    def __init__(self, backend):
        self.backend = backend
        self.device, self.steps = backend.device, backend.steps
        self.calls = 0

    def call(self, x, t, condition, guidance):
        self.calls += 1
        require(len(x) == 1 and all(len(c) == 1 for c in condition), 'not actual B1')
        return self.backend.call(x, t, condition, guidance)


@torch.inference_mode()
def cohort(p, rows, students, encoder, bank, sync):
    """No saved scores or decisions enter this path. All arms start at the CPU bank."""
    require(p in ARMS and len(rows) == len(bank) == 40, 'wrong cohort')
    models = {k: Counted(m) for k, m in students.items()}
    sync()
    start = perf_counter_ns()
    conditions = encode_conditions(encoder, rows)
    jobs = [(i, c, bank[i:i+1]) for i, c in enumerate(conditions)]
    sync()
    packed = perf_counter_ns()
    outputs, scores = [], []
    for _, cond, initial in jobs:
        x, score = cascade.draw(models[p], cond, initial)
        outputs.append(x)
        if p != 8:
            scores.append(score)
    sync()
    first = perf_counter_ns()
    selected = []
    if p != 8:
        ids = [r['id'] for r in rows]
        selected = np.flatnonzero(cascade.rank(ids, scores, QUOTA[p])).tolist()
    restart_jobs = [jobs[i] for i in selected]
    decided = perf_counter_ns()
    for i, cond, initial in restart_jobs:
        outputs[i], _ = cascade.draw(models[20], cond, initial)
    if restart_jobs:
        sync()
    restarted = perf_counter_ns()
    images = cascade.G.to_images(torch.cat(outputs))
    sync()
    end = perf_counter_ns()
    calls = {k: m.calls for k, m in models.items() if m.calls}
    expected = {p: 40*p}
    if p != 8:
        expected[20] = 20*QUOTA[p]
    require(calls == expected and sum(calls.values()) == 320 and len(images) == 40, 'call audit')
    record = dict(arm=p, batch=1, calls=calls, restarts=len(selected), total_ns=end-start,
                  stages_ns=dict(encode_pack=packed-start, first_pass_score=first-packed,
                                 decide_pack=decided-first, restart=restarted-decided, rgba=end-restarted))
    return images, selected, record


def verify_replay(p, images, selected, ids, routes, frames):
    restarted = [ids[i] for i in selected]
    require(restarted == routes[p].get('restarted', []), 'live routing changed')
    require(len(images) == len(ids), 'incomplete outputs')
    for i, image in enumerate(images):
        expected = frames[20 if i in selected else p][i]
        require(np.array_equal(image, expected), f'output changed: {ids[i]}')


@torch.inference_mode()
def measure(path):
    rows = cascade.cases()
    ids, scores, frames = cascade.read_draws(cascade.HERE)
    routes = cascade.allocate(ids, scores, frames)
    device = torch.device('cuda')
    bank = cascade.noise_bank(rows, device).cpu()
    for row, x in zip(rows, bank):
        require(hashlib.sha256(x.numpy().tobytes()).hexdigest() == NOISE_SHA256[row['seed']], 'noise changed')
    students, encoder = cascade.load_students(device)
    require(not any(m.cuda_graph or m.compiled or m.engine is not None for m in students.values()), 'not eager')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as journal:
        for block, order in enumerate(ORDERS):
            for p in order:
                images, selected, cell = cohort(p, rows, students, encoder, bank, torch.cuda.synchronize)
                verify_replay(p, images, selected, ids, routes, frames)
                print(json.dumps(dict(block=block, **cell)), file=journal, flush=True)


def summary(cells):
    require([(c['block'], c['arm']) for c in cells] == [(i, p) for i, order in enumerate(ORDERS) for p in order],
            'incomplete or reordered blocks')
    for c in cells:
        p = c['arm']
        counts = {str(p): p*40}
        if p != 8:
            counts['20'] = 20*QUOTA[p]
        require(c['calls'] == counts and c['batch'] == 1 and c['restarts'] == QUOTA[p], 'wrong workload')
        stages = c['stages_ns']
        require(set(stages) == {'encode_pack', 'first_pass_score', 'decide_pack', 'restart', 'rgba'}
                and min(stages.values()) >= 0 and sum(stages.values()) == c['total_ns'] > 0, 'timing mismatch')
    measured = {p: [c for c in cells if c['arm'] == p and c['block']] for p in ARMS}
    times = {p: [c['total_ns']/1e6 for c in measured[p]] for p in ARMS}
    out = {}
    for p in ARMS:
        diff = [a-b for a, b in zip(times[p], times[8])]
        out[p] = dict(median_ms_40=median(times[p]), median_ms_row=median(times[p])/40,
                      paired_delta_ms_40=diff, median_delta_ms_row=median(diff)/40,
                      median_pct_vs_8=median(100*d/b for d, b in zip(diff, times[8])))
        if p != 8:
            out[p]['faster_blocks'] = sum(d < 0 for d in diff)
            out[p]['median_decide_pack_ms'] = median(c['stages_ns']['decide_pack'] for c in measured[p])/1e6
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure', type=Path, help='time on idle CUDA, writing a new JSONL file')
    args = parser.parse_args()
    if args.measure:
        measure(args.measure)
    records = [json.loads(line) for line in (args.measure or CELLS).read_text().splitlines()]
    print(json.dumps(summary(records), indent=2))
