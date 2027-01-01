"""Profile native refresh, then gate full sparse solves on the removable cost."""

import json
import argparse
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G
from solstice_hub import checkpoint
from refresh import Sites, K, STEPS, choose, refresh

TIMES = torch.linspace(1, 0, 41).tolist()


def save(out, name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, allow_nan=False))


def now():
    torch.cuda.synchronize()
    return perf_counter()


def time_fn(fn, repeats, loops=1):
    rows = []
    for _ in range(repeats):
        start = now()
        for _ in range(loops):
            fn()
        rows.append((now() - start) * 1000 / loops)
    return rows


def micro(block, x, alpha):
    n = len(x)
    ids = choose(alpha, 2, True)[0]
    idx = (ids + 256 * torch.arange(n, device=x.device)[:, None]).flatten()
    src = x.flatten(0, 1)
    out = {}
    with torch.autocast("cuda", torch.bfloat16):
        dst = block(x)
        small = src.index_select(0, idx)
        update = block(small)
        operations = dict(
            dense=lambda: block(x),
            small=lambda: block(small),
            gather=lambda: src.index_select(0, idx),
            scatter=lambda: dst.view(-1, 384).index_copy_(0, idx, update),
            sparse=lambda: refresh(block, x, idx, dst),
            select=lambda: choose(alpha, 2, True),
        )
        for name, fn in operations.items():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = fn()
            graph.replay()
            out[name] = dict(eager=time_fn(fn, 7, 10), graph=time_fn(graph.replay, 7, 10))
    return out


def baseline(m, cond, n):
    c = tuple(t[:n] for t in cond)
    x = torch.randn(n, 4, 32, 32, device=m.device, generator=torch.Generator(device=m.device).manual_seed(210))

    def fn():
        return m.call(x, 1.0, c, 4.0, None)

    inputs = []
    hook = m.model.outer_encoder[0].mlp.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach()))
    m.cuda_graph = False
    v = fn()
    hook.remove()
    eager = time_fn(fn, 5)
    m.cuda_graph = True
    g = fn()
    graph = time_fn(fn, 5)
    assert torch.equal(v, g)
    return dict(
        eager=eager,
        graph=graph,
        mlp_input=str(inputs[0].dtype),
        mlp=micro(m.model.outer_encoder[0].mlp, inputs[0], (x - v)[:, 3]),
    )


def sample(out, m, sites, cond, seed, arm, length, fallback):
    # Same Euler leg and starting tensor per arm; keep the last full x0 estimate only.
    selections, roles = [], []
    start = now()
    x = torch.randn(1, 4, 32, 32, device=m.device, generator=torch.Generator(device=m.device).manual_seed(seed)).repeat(
        16, 1, 1, 1
    )
    initial = x
    alpha = None  # set by the dense call preceding each sparse step
    for i, t in enumerate(TIMES[:length]):
        if arm != "full" and i in STEPS:
            ids, marks, overflow = sites.select(alpha, i, arm == "protect", fallback.get(i))
            selections.append((i, ids, marks, overflow))
        else:
            sites.use("dense" if arm != "full" and i + 1 in STEPS else "full")
        roles.append(sites.role)
        v = m.call(x, t, cond, 4.0, None)
        if sites.role == "dense":
            alpha = x[:, 3] - t * v[:, 3]
        x = x + (TIMES[i + 1] - t) * v if i + 1 < length else x - t * v
    elapsed = now() - start
    assert torch.isfinite(x).all() and len(roles) == length
    name = f"{seed}-{arm}.npz"
    arrays = {}
    if selections:
        arrays["ids"] = torch.stack([s[1] for s in selections]).cpu().numpy()
        arrays["marks"] = torch.stack([s[2] for s in selections]).cpu().numpy()
    np.savez(out / name, initial=initial.cpu().numpy(), x=x.cpu().numpy(), **arrays)
    skipped = roles.count("sparse") * 16 * (256 - K) * 12
    row = dict(seed=seed, arm=arm, roles=roles, file=name, skipped=skipped, seconds=elapsed)
    print(seed, arm, length, skipped, elapsed)
    return row, {i: overflow for i, _, _, overflow in selections}


@torch.inference_mode()
def run(out):
    assert torch.get_default_dtype() == torch.float32
    out.mkdir(parents=True)
    weights = checkpoint("pytorch/d62-1224/guidance-40-step.safetensors")
    if G.file_sha256(weights, cache=None) != "bd31bb89eacd85b76a842ebdaf0add7eca70e2c68907a2e81d63fbfe44f60296":
        raise ValueError("expected the release Guidance 40 checkpoint")
    device = torch.device("cuda")
    m = G.TorchBackend(weights, device)
    assert (m.guided, m.self_cond, m.steps, m.sampler, m.engine) == (True, False, 40, "euler", None)
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    assert len(set(prompts)) == len(prompts) == 16
    encoder = G.TextEncoder("prism-60m", device, "fp32")
    cond, _ = encoder.encode_many(prompts)
    profile = {n: baseline(m, cond, n) for n in (1, 16)}
    costs = {k: median(v["graph"]) for k, v in profile[16]["mlp"].items()}
    proceed = 12 * (costs["dense"] - costs["sparse"]) > costs["select"]
    save(
        out,
        "profile.json",
        dict(ms=profile, graph16=costs, proceed=proceed, torch=str(torch.__version__), cuda=torch.version.cuda),
    )
    print("micro", costs, proceed)
    sites = Sites(m, 16)
    x = torch.zeros(16, 4, 32, 32, device=device)
    for mode in ["dense", "sparse"]:
        sites.use(mode)
        m.call(x, 1.0, cond, 4.0, None)
        assert len(sites.cache) == 12 and len({v.data_ptr() for v in sites.cache.values()}) == 12
        assert sites.counts[-3:] == [(mode, [16 * (K if mode == "sparse" else 256)] * 12)] * 3
    rows = []
    for seed in range(210, 215 if proceed else 211):
        length = 3 if seed == 210 else 40
        fallback = {}
        order = ["protect", "plain"]
        order.insert(seed % 3, "full")
        for arm in order:
            row, policy = sample(out, m, sites, cond, seed, arm, length, fallback)
            if arm == "protect":
                fallback = policy
            if arm == "plain":
                assert fallback == policy
            rows.append(row)
    assert len(sites.counts) == 6  # no recaptures; each replay uses its observed linear shape
    assert [len(sites.graphs[k]) for k in ("full", "dense", "sparse")] == [2, 1, 1]
    save(
        out,
        "manifest.json",
        dict(
            k=K,
            steps=STEPS,
            times=TIMES,
            captures=sites.counts,
            rows=rows,
            baseline_calls={"1": 14, "16": 14},
            cache_warmup_calls=6,
            packed=sum(len(r["roles"]) for r in rows) + 34,
            row_calls=sum(len(r["roles"]) for r in rows) * 16 + 14 + 20 * 16,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for arrays, timings and manifest")
    run(parser.parse_args().out)
