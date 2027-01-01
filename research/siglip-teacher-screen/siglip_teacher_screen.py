"""Rebuild the SigLIP teacher screen from the public RF-Edit sprites."""

import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT.parent / "rf-edit"
INPUTS = json.loads((ROOT / "inputs.json").read_text())
VIEWS = [tuple(view) for view in INPUTS["views"]]
CONTROLS = ("original", "flat", "permuted")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cases_from_sources():
    records = json.loads((SOURCES / "tests.json").read_text())["sources"]
    cases = {}
    for name, expected in INPUTS["sprites"].items():
        data = (SOURCES / "sources" / f"{name}.png").read_bytes()
        if digest(data) != expected["sha256"] or records[name][1] != expected["seed"]:
            raise ValueError(f"Source or seed changed: {name}")
        with Image.open(io.BytesIO(data)) as im:
            if im.mode != "RGBA" or im.size != (32, 32):
                raise ValueError(name)
            x = np.array(im)
        x[..., 3] = (x[..., 3] > 127) * 255
        x[x[..., 3] == 0] = 0
        group = variants(name, x)
        if {k: digest(v.tobytes()) for k, v in group.items()} != expected["edits"]:
            raise ValueError(f"Variant mismatch: {name}")
        cases[name] = group
    return cases


def variants(name, x):
    mask = x[..., 3] > 127
    flat, perm = x.copy(), x.copy()
    flat[mask, :3] = 128
    # A fixed per-sprite shuffle; background and resize never change the permutation.
    perm[mask] = np.random.default_rng(int(digest(name.encode())[:8], 16)).permutation(x[mask])
    if mask[:, -1].any():
        raise ValueError("translation would clip")
    out = dict(original=x, flat=flat, permuted=perm, shift=np.roll(x, 1, axis=1), mirror=x[:, ::-1])
    p = np.pad(mask, 1)
    inner = mask & np.logical_and.reduce([p[i : i + 32, j : j + 32] for i in range(3) for j in range(3)])
    for key, valid in [("outline", mask & ~inner), ("hole", inner)]:
        # Delete one pixel. Prefer a dark outer contour and a central interior point.
        yy, xx = np.where(valid)
        score = x[yy, xx, :3].sum(1) if key == "outline" else (yy - 15.5) ** 2 + (xx - 15.5) ** 2
        k = score.argmin()
        out[key] = x.copy()
        out[key][yy[k], xx[k]] = 0
    # Hand located, equal-size, opaque colour exchanges. Coordinates: x1,y1,x2,y2,w,h.
    swaps = {
        "potion": (15, 20, 15, 13, 2, 2),
        "wizard": (13, 7, 13, 4, 4, 1),
        "door": (14, 11, 14, 21, 4, 5),
        "knight": (22, 13, 13, 5, 4, 1),
    }
    if name in swaps:
        a, b, c, d, w, h = swaps[name]
        left, right = np.s_[b : b + h, a : a + w], np.s_[d : d + h, c : c + w]
        if not mask[left].all() or not mask[right].all():
            raise ValueError("palette edit changed coverage")
        y = out["binding"] = x.copy()
        y[left], y[right] = x[right], x[left]
    if name == "door":
        y = out["handle"] = x.copy()
        y[16:22, 9:12] = x[16:22, 20:23]
    if name == "wizard":
        y = out["hat_band"] = x.copy()
        y[7, 12:17] = x[6, 12:17]
    if name == "woman":
        y = out["arm"] = x.copy()
        # Raise the extended forearm about its attachment, preserving its pixels.
        y[15:20, 20:24] = 0
        y[14:18, 20:25] = np.rot90(x[15:20, 20:24])
    return out


def pixels(x, resize, bg):
    rgb = np.where(x[..., 3:] > 127, x[..., :3], bg).astype(np.uint8)
    im = Image.fromarray(rgb).resize((224, 224), Image.Resampling[resize.upper()])
    return (np.asarray(im, np.float32) / 127.5 - 1).transpose(2, 0, 1)


def coverage(mask):
    # Exact native footprint, independent of antialiasing; 224/32=7, 224/16=14.
    return mask.repeat(7, 0).repeat(7, 1).reshape(14, 16, 14, 16).mean((1, 3))


def teacher(weights):
    import torch
    from safetensors import safe_open
    from transformers import SiglipVisionConfig, SiglipVisionModel

    for path, expected in INPUTS["hashes"].items():
        with (weights / path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(path + " hash mismatch")
    config = SiglipVisionConfig(**json.loads((weights / "config.json").read_text())["vision_config"])
    net = SiglipVisionModel(config)
    prefix = "vision_model."
    with safe_open(weights / "model.safetensors", framework="pt", device="cpu") as f:
        vision = {k.removeprefix(prefix): f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        net.load_state_dict(vision, strict=True)
    return net.eval().requires_grad_(False)


def grid(tokens):
    if tokens.shape != (196, 768) or not np.isfinite(tokens).all():
        raise ValueError("expected patch tokens only")
    return unit(tokens.reshape(14, 14, 768))


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (norm > 0).all():
        raise ValueError("undefined cosine")
    return x / norm


def extract(net, cases, folder):
    """Checkpoint each edit's four views together so interrupted runs can resume."""
    import torch

    pin = digest((ROOT / "inputs.json").read_bytes() + Path(__file__).read_bytes())
    features = {}
    with torch.inference_mode():
        for name, group in cases.items():
            for edit, x in group.items():
                path = folder / f"{name}-{edit}.npz"
                if not path.exists():
                    batch = torch.from_numpy(np.stack([pixels(x, *v) for v in VIEWS]))
                    tokens = net(pixel_values=batch).last_hidden_state.cpu().numpy()
                    tmp = path.with_suffix(".partial.npz")
                    np.savez(tmp, pin=pin, case=path.stem, grids=np.stack([grid(t) for t in tokens]))
                    tmp.replace(path)
                with np.load(path, allow_pickle=False) as saved:
                    if str(saved["pin"]) != pin or str(saved["case"]) != path.stem:
                        raise ValueError(f"Different run: {path}")
                    grids = saved["grids"]
                if grids.shape != (len(VIEWS), 14, 14, 768) or not np.isfinite(grids).all():
                    raise ValueError(path)
                for view, g in zip(VIEWS, grids, strict=True):
                    features[(name, edit, *view)] = g
    return features


def distances(cases, features):
    for name, group in cases.items():
        src = group["original"]
        a = coverage(src[..., 3] > 127)
        regions = dict(all=a >= 0, interior=a == 1, boundary=(a > 0) & (a < 1), transparent=a == 0)
        for resize, bg in VIEWS:

            def get(edit="original", mode=resize, fill=bg):
                return features[name, edit, mode, fill]

            f = get()
            other = "bicubic" if resize == "nearest" else "nearest"
            changes = {k: get(k) for k in group if k != "original"}
            changes.update(background=get(fill=256 - bg), resize=get(mode=other), mirror_aligned=get("mirror")[:, ::-1])
            delta = {k: np.square(f - v).sum(-1) / 2 for k, v in changes.items()}
            for edit, dist in delta.items():
                masks = regions.copy()
                if edit in group:
                    masks["affected"] = coverage((src != group[edit]).any(-1)) > 0
                for region, mask in masks.items():
                    if mask.any():
                        yield dict(
                            subject=name,
                            mode=resize,
                            bg=bg,
                            edit=edit,
                            region=region,
                            patches=int(mask.sum()),
                            distance=dist[mask].mean(),
                            **{k: delta[k][mask].mean() for k in ("background", "resize", "shift", "mirror_aligned")},
                        )


def retrieval(cases, features):
    names = list(cases)
    cov = {n: coverage(cases[n]["original"][..., 3] > 127) for n in names}
    axes = np.indices((14, 14))
    centers = {n: np.array([np.average(v, weights=cov[n]) for v in axes]) for n in names}
    desc = {key: unit((f * cov[key[0]][..., None]).sum((0, 1))) for key, f in features.items() if key[1] in CONTROLS}
    for ctrl, (mode, bg), n in itertools.product(CONTROLS, VIEWS, names):
        q = desc[n, ctrl, mode, bg]
        pos = q @ desc[n, ctrl, mode, 256 - bg]
        negatives = [(m, ctrl) for m in names if m != n]
        if ctrl == "original":
            negatives.append((n, "permuted"))  # exact silhouette, area, position and histogram match
        for fill, (m, kind) in itertools.product((bg, 256 - bg), negatives):
            neg = q @ desc[m, kind, mode, fill]
            yield dict(
                subject=n,
                control=ctrl,
                mode=mode,
                bg=bg,
                negative_bg=fill,
                distractor=m,
                negative_type=kind,
                positive=pos,
                negative=neg,
                margin=pos - neg,
                area_gap=abs(cov[n].mean() - cov[m].mean()),
                centroid_gap=np.linalg.norm(centers[n] - centers[m]),
            )


def sheet(cases):
    canvas = Image.new("RGB", (max(map(len, cases.values())) * 108, len(cases) * 114), "#444444")
    draw = ImageDraw.Draw(canvas)
    for row, (name, group) in enumerate(cases.items()):
        for col, (edit, x) in enumerate(group.items()):
            im = Image.fromarray(x).resize((96, 96), Image.Resampling.NEAREST)
            xy = col * 108, row * 114
            canvas.paste(im, xy, im)
            draw.text((xy[0], xy[1] + 96), edit if col else name, "white")
    return canvas


def write_scores(cases, features, dest):
    for func in (distances, retrieval):
        rows = list(func(cases, features))
        path = dest / (func.__name__ + ".csv")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Run the encoder using a local SigLIP directory")
    parser.add_argument("--out", type=Path, required=True, help="Separate directory for preview and results")
    args = parser.parse_args()
    if args.out.resolve() == ROOT:
        parser.error("Choose a different directory to preserve the published results")
    cases = cases_from_sources()
    args.out.mkdir(parents=True, exist_ok=True)
    sheet(cases).save(args.out / "edits.png")
    if args.weights is None:
        print("Verified sprites and edits; preview only. No encoder run.")
        return
    grids = args.out / "grids"
    grids.mkdir(exist_ok=True)
    features = extract(teacher(args.weights), cases, grids)
    write_scores(cases, features, args.out)


if __name__ == "__main__":
    main()
