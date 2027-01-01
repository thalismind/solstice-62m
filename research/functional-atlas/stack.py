"""Merge two LoRAs, put both triggers in the prompt, and measure how much of each is left.

    python research/functional-atlas/stack.py runs/atlas                         # 70 pairs drawn at random
    python research/functional-atlas/stack.py runs/atlas --pairs city/night-sky spectral/city

Needs the folder capture.py wrote. The change both make together is fitted as a x (the first one's change) + b x (the
second one's), each measured alone; the smaller of a and b is how much of the weaker one is left.
"""
import argparse
import json
from pathlib import Path

import atlas
import capture
import numpy as np
import torch

import generate as G


def shares(both, first, second):
    """(a, b) of the least-squares fit both = a first + b second."""
    x = torch.stack([first.flatten(), second.flatten()]).double()
    return torch.linalg.solve(x @ x.T, x @ both.flatten().double()).tolist()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--pairs", nargs="+", help="first/second, by id; default: pairs drawn at random")
    p.add_argument("--random", type=int, default=70)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    d, plan = dict(np.load(a.folder / "atlas.npz")), json.loads((a.folder / "plan.json").read_text())
    ids = d["ids"].tolist()
    if a.pairs:
        chosen = [tuple(ids.index(x) for x in q.split("/")) for q in a.pairs]
    else:
        every = [(i, j) for i in range(len(ids)) for j in range(i + 1, len(ids))]
        chosen = [every[k] for k in np.random.default_rng(0).choice(len(every), min(a.random, len(every)), False)]
    used = sorted({i for q in chosen for i in q})
    loras = atlas.read_loras(ids)
    device = G.resolve_device(a.device)
    encoder, plain, triggered, base, states, subject = capture.setup([loras[i] for i in used], plan["subjects"], 1,
                                                                     plan["text_encoder"], device)
    adapted = capture.Backend(device)
    y0, alone = capture.predict(base, states, plain, subject), {}
    for i, condition in zip(used, triggered):
        adapted.use(atlas.fetch(loras[i]))
        alone[i] = capture.predict(adapted, states, condition, subject) - y0
    rows = []
    for i, j in chosen:
        adapted.use(atlas.fetch(loras[i]), atlas.fetch(loras[j]))
        both = f"{loras[i]['trigger']}, {loras[j]['trigger']}"
        condition = capture.encode(encoder, [f"{both}, {s}" for s in plan["subjects"]])[0]
        first, second = shares(capture.predict(adapted, states, condition, subject) - y0, alone[i], alone[j])
        rows.append(dict(first=ids[i], second=ids[j], kept_first=first, kept_second=second,
                         **{k: float(d[k][i, j]) for k in "TFEW"}))
        print(f"{ids[i]} + {ids[j]}: {first:.2f} and {second:.2f} left", flush=True)
    (a.folder / "stack.json").write_text(json.dumps(rows, indent=1))
    if len(rows) > 3:
        weaker = [min(r["kept_first"], r["kept_second"]) for r in rows]
        print(f"\nleft of the weaker one: {np.mean(weaker):.2f} on average. Correlation with")
        for k, name in dict(T="the triggered change", F="behaviour", E="trigger words", W="weights").items():
            r, q = atlas.spearman([x[k] for x in rows], weaker, 9999)
            print(f"  {name}: {r:.2f} (p = {q:.4f})")


if __name__ == "__main__":
    main()
