"""Turn a folder of captioned sprites into a pack: the compact form train_model.py loads fastest.

    python build_pack.py my-sprites data/my-pack [--holdout 0.02] [--seed 0]
    python train_model.py --data data/my-pack --out runs/my-run

The folder is the one train_model.py reads directly (32x32 RGBA PNGs with <name>.txt captions or a captions.jsonl,
optional "design", "row", "source", "flip", "split" per line). A pack is worth it from some tens of thousands of
sprites: one compressed array instead of one file per sprite (the d62 set of 424,000 sprites is 172 MB).

  pack_32.npz     index [N, 32, 32] uint8 (0 = transparent, k = palette[k - 1]) and palette [N, 255, 3]
  sprites.jsonl   line n describes sprite n: row, cell (the caption), design, split, flip, source, native
  report.json     counts per split and what the leak check removed

Splits. Without splits in the data, whole designs are held out (holdout_design) and, where designs have three or
more sprites, single sprites of a few more designs (holdout_sprite); the choice depends only on --seed and the ids.
Leak check: a held-out sprite whose pixels equal a training sprite's, as drawn or mirrored, is removed.
"""
import argparse
import json

import numpy as np

import solstice_data as D


def canonical(a):
    """Binary alpha, zero RGB under transparency: the pixels the model sees."""
    vis = a[..., 3] > 127
    out = np.zeros_like(a)
    out[vis, :3] = a[vis, :3]
    out[vis, 3] = 255
    return out


def leaks(records, rgba):
    """Indices of held-out sprites that equal a training sprite pixel for pixel, as drawn or mirrored."""
    train = set()
    for r, a in zip(records, rgba):
        if r["split"] == "train":
            c = canonical(a)
            train.add(c.tobytes())
            train.add(c[:, ::-1].tobytes())
    return [i for i, (r, a) in enumerate(zip(records, rgba)) if r["split"] != "train" and canonical(a).tobytes() in train]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("out")
    p.add_argument("--holdout", type=float, default=0.02, help="share of designs held out (0 = none)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    records, rgba = D.read_sprite_folder(a.folder)
    D.assign_splits(records, a.seed, a.holdout)
    drop = set(leaks(records, rgba))
    keep = [i for i in range(len(records)) if i not in drop]
    records, rgba = [records[i] for i in keep], rgba[keep]
    D.write_pack(a.out, records, rgba)
    counts = {k: sum(r["split"] == k for r in records) for k in D.SPLITS}
    report = {"sprites": len(records), "splits": counts, "designs": len({r["design"] for r in records}),
              "held_out_leaks_removed": len(drop), "seed": a.seed, "holdout": a.holdout}
    with open(f"{a.out}/report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
