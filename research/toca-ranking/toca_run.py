"""Run only the new selector. No dense, rotating or protected control solves."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from toca_rank import RankedSites, refresh

TIMES = torch.linspace(1, 0, 41).tolist()


def sample(m, sites, cond, seed, out):
    traces, roles = [], []
    torch.cuda.synchronize()
    start = perf_counter()
    gen = torch.Generator(device=m.device).manual_seed(seed)
    x = initial = torch.randn(1, 4, 32, 32, device=m.device, generator=gen).repeat(16, 1, 1, 1)
    for step, t in enumerate(TIMES[:-1]):
        sites.use('sparse' if step in refresh.STEPS else 'dense')
        roles.append(sites.role)
        v = m.call(x, t, cond, 4., None)
        if sites.role == 'sparse':
            traces.append(sites.record.clone())
        x = x + (TIMES[step+1]-t)*v if step < 39 else x-t*v
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    trace = torch.stack(traces)
    assert trace.shape == (19, 12, 16, 512 + refresh.K)
    assert torch.isfinite(trace).all() and torch.isfinite(x).all()
    tmp = out / 'pending.npz'
    np.savez(tmp, initial=initial.cpu().numpy(), x=x.cpu().numpy(), trace=trace.cpu().numpy())
    tmp.rename(out / f'{seed}-ranked.npz')
    print(seed, elapsed, flush=True)
    return dict(seed=seed, roles=roles, seconds=elapsed)


@torch.inference_mode()
def main(out):
    import generate as G
    assert __debug__ and torch.get_default_dtype() == torch.float32
    out.mkdir(parents=True)
    root = Path(G.solstice_hub.DEFAULT_CHECKPOINT).parent
    weights = G.solstice_hub.checkpoint(root / 'guidance-40-step.safetensors')
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert digest == 'bd31bb89eacd85b76a842ebdaf0add7eca70e2c68907a2e81d63fbfe44f60296'
    m = G.TorchBackend(weights, torch.device('cuda'), cuda_graph=True)
    assert (m.guided, m.self_cond, m.steps, m.sampler, m.engine) == (True, False, 40, 'euler', None)
    prompts = json.loads(Path(refresh.__file__).with_name('prompts.json').read_text())
    assert len(set(prompts)) == len(prompts) == 16
    encoder = G.TextEncoder('prism-60m', m.device, 'fp32')
    cond, _ = encoder.encode_many(prompts)
    assert cond[1].dtype == torch.bool
    sites = RankedSites(m, 16)
    x = torch.zeros(16, 4, 32, 32, device=m.device)
    for role, width in [('dense', 256), ('sparse', refresh.K)]:
        sites.use(role)
        m.call(x, 1., cond, 4., None)
        assert len({v.data_ptr() for v in sites.cache.values()}) == 12
        assert sites.counts[-3:] == [(role, [16*width]*12)]*3
    rows = [sample(m, sites, cond, seed, out) for seed in range(211, 215)]
    assert len(sites.counts) == 6
    data = dict(weights=digest, torch=str(torch.__version__), cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(), times=TIMES, k=refresh.K, steps=refresh.STEPS,
                captures=sites.counts, rows=rows, prompts=prompts)
    (out/'manifest.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
