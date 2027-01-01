"""BOSS frozen-grid stage. Fit once from archived x - t*v traces; no training."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import generate as G
from bellman import edge_costs, shortest_path

OUT = Path('results')


def stop():
    if any(os.path.lexists(d / 'STOP') for d in (Path.cwd(), *Path.cwd().parents)):
        raise SystemExit('STOP')


def read(p):
    return json.loads(p.read_text())


def write(file, data):
    tmp = OUT / 'writing.tmp'
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(OUT / file)


def fit(root, inputs):
    start = perf_counter()
    meta = read(root/'traces/manifest.json')
    times = meta['times']+[0.]
    assert times == torch.linspace(1, 0, 41).tolist()
    fit_prompts = [r['prompt'] for r in read(root/'development.json')['rows']]
    assert len(set(fit_prompts)) == 32 and set(fit_prompts).isdisjoint(inputs['prompts'])
    assert [(p['seed'], p['start']) for p in meta['packs']] == [(42,0),(42,16),(43,0),(43,16)]
    costs = []
    for pack in meta['packs']:
        stop()
        path = root/'traces'/pack['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pack['sha']
        with np.load(path) as z:
            assert z['initial'].shape == (16,4,32,32)
            costs.append(edge_costs(times, z['initial'], z['endpoints'], z['final']))
    edges = np.mean(costs, axis=0)
    path, value = shortest_path(edges, inputs['steps'])
    uniform = list(range(0, 41, 4))
    grid = [times[i] for i in path]
    assert [times[i] for i in uniform] == torch.linspace(1,0,11).tolist()
    info = dict(times=times, path=path, grid=grid, cost=value, uniform=uniform,
                uniform_cost=sum(edges[i,j] for i,j in zip(uniform,uniform[1:])),
                grid_sha256=hashlib.sha256(np.asarray(grid,dtype='<f4').tobytes()).hexdigest(),
                fit_seconds=perf_counter()-start)
    np.savez(OUT/'costs.npz', edges=edges, packs=costs)
    write('grid.json', info)
    print('frozen', info)
    return grid


def replay(backend, x, c, u, times):
    if len(times)!=11 or times[0]!=1 or times[-1]!=0 or not (np.diff(np.array(times,'f'))<0).all():
        raise ValueError('expected ten strictly decreasing intervals')
    return G._integrate(backend, x, times, 'euler', c, u, 4.)


@torch.inference_mode()
def run(weights, traces, controls, reference):
    stop()
    OUT.mkdir()
    inputs = read(Path(__file__).with_name('inputs.json'))
    assert inputs['seeds']==[101,102,103,104] and len(inputs['prompts'])==16 and inputs['steps']==10
    grid = fit(traces, inputs)
    records = [r for r in read(controls/'records.json') if r['steps']==10]
    assert sorted((r['seed'],r['ids'][0]) for r in records)==[(s,i) for s in inputs['seeds'] for i in (0,1)]
    for r in records:
        assert r['times']==torch.linspace(1,0,11).tolist()[:-1]
    if grid[:-1]==records[0]['times']:
        print('same as uniform; reuse existing endpoints')
        return
    stop()
    device = torch.device('cuda')
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    backend = G.TorchBackend(weights,device)
    assert (backend.guided,backend.self_cond,backend.sampler,backend.steps,backend.cuda_graph,backend.engine)==(True,False,'euler',40,False,None)
    encoder = G.TextEncoder('prism-60m',device,'fp32')
    cond,u = encoder.encode_many(inputs['prompts'])
    u = tuple(z.expand(8,*z.shape[1:]) for z in u)
    raw_call = backend.call
    entries, times, velocities, log = [], [], [], []
    backend.model.register_forward_pre_hook(lambda _, args: entries.append(len(args[0])))
    def record(x, t, condition, guidance, sc):
        assert condition is c and t==grid[len(times)] and t>0 and guidance==4. and sc is None
        v = raw_call(x,t,condition,guidance,sc)
        times.append(t)
        velocities.append(v)
        return v
    backend.call = record
    for r in records:
        stop()
        entries.clear(); times.clear(); velocities.clear()
        ids, seed, name = r['ids'], r['seed'], r['name']
        assert ids==list(range(ids[0],16,2)) and r['rows']==80 and name==f'{seed}-10-{ids[0]}'
        with np.load(controls/(name+'.npz')) as z, np.load(reference/f'full-{seed}.npz') as ref:
            initial = z['initial']
            assert np.array_equal(initial,ref['initial'][ids])
        x = torch.from_numpy(initial).to(device)
        idx = torch.tensor(ids,device=device)
        c = tuple(z.index_select(0,idx) for z in cond)
        hashes = [hashlib.sha256(b''.join(z[j].cpu().numpy().tobytes() for z in c)).hexdigest() for j in range(8)]
        assert hashes == r['condition']
        torch.cuda.synchronize()
        start = perf_counter()
        y = replay(backend,x,c,u,grid)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        assert times==grid[:-1] and entries==[8]*10 and torch.isfinite(y).all()
        tmp = OUT/'pack.tmp'
        with tmp.open('xb') as f:
            np.savez(f,initial=initial,x=y.cpu().numpy(),velocity=torch.stack(velocities).cpu().numpy(),
                     rgba=np.stack([np.asarray(im) for im in G.to_images(y)]))
        tmp.replace(OUT/(name+'.npz'))
        log.append(dict(name=name,seed=seed,ids=ids,times=times.copy(),entries=entries.copy(),
                        condition=hashes,seconds=elapsed))
        write('records.json',log)
        print(name,len(entries),sum(entries),elapsed)


if __name__=='__main__':
    assert __debug__
    run(*(Path(v) for v in sys.argv[1:]))
