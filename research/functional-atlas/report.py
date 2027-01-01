"""Print the tables of the README from a folder written by capture.py.

    python research/functional-atlas/report.py runs/atlas
"""
import argparse
from pathlib import Path

import atlas
import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--permutations", type=int, default=9999)
    a = p.parse_args(argv)
    d = dict(np.load(a.folder / "atlas.npz"))
    ids, groups, f = d["ids"], d["groups"], d["F"]
    i, j = np.triu_indices(len(ids), 1)
    v, same = f[i, j], groups[i] == groups[j]
    print(f"{len(ids)} LoRAs. Likeness of behaviour: mean {v.mean():.2f}, sd {v.std():.2f}, {v.min():.2f} to {v.max():.2f}")
    if same.any() and not same.all():
        print(f"same group {v[same].mean():.2f}, different group {v[~same].mean():.2f}")
    if "F_half_2" in d:
        r = np.corrcoef(d["F_half_1"][i, j], d["F_half_2"][i, j])[0, 1]
        print(f"one half of the subjects against the other: r = {r:.3f}")
    w = d["versions"]
    if len(w):
        print(f"{len(w)} earlier versions: behaviour {w[:, 1].mean():.2f} (median {np.median(w[:, 1]):.2f}, {w[:, 1].min():.2f} to "
              f"{w[:, 1].max():.2f}), weights {w[:, 2].mean():.2f}; another LoRA is closer for {(w[:, 3] > 0).sum()} by "
              f"behaviour, {(w[:, 4] > 0).sum()} by weights")
    print(f"groups explain {atlas.explained_by_groups(f, groups):.0%} of the rank variance")
    people = groups == "characters"
    print(f"\n{'':22}{'all':>16}{'within group':>16}{'no characters':>16}{'within group':>16}{'characters':>16}")
    for name, k in (("trigger words", "E"), ("weights", "W"), ("the words' own effect", "D")):
        cells = []
        for index, grouped in ((people | True, False), (people | True, True), (~people, False), (~people, True), (people, False)):
            ix = np.flatnonzero(index)
            if len(ix) < 4:
                cells.append("-")
                continue
            r, q = atlas.mantel(d[k][np.ix_(ix, ix)], f[np.ix_(ix, ix)], groups[ix] if grouped else None, a.permutations)
            cells.append(f"{r:.2f} ({q:.4f})")
        print(f"{name:22}" + "".join(f"{c:>16}" for c in cells))
    print(f"\nweights against the change without the trigger: {atlas.spearman(d['W'][i, j], d['U'][i, j])[0]:.2f}")
    for title, order in (("most alike", np.argsort(-v)), ("least alike", np.argsort(v))):
        print(f"\n{title}: behaviour, weights, trigger words")
        for q in order[:12]:
            print(f"  {ids[i[q]]} / {ids[j[q]]}: {v[q]:.2f}, {d['W'][i[q], j[q]]:.2f}, {d['E'][i[q], j[q]]:.2f}")


if __name__ == "__main__":
    main()
