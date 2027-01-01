"""CPU replay of padding and swatch-mean diagnostics for native Solstice priors."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from graph_vector_shading import _features, _stencil, shading_terms
from solstice_data import channel_weights


def load(path, side, sha256=None):
    data = path.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path.name}: SHA256 mismatch")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        if im.size != (side, side):
            raise ValueError(f"{path.name}: expected {side} x {side}")
        raw = torch.from_numpy(np.array(im.convert("RGBA"))).float().permute(2, 0, 1)[None] / 127.5 - 1
    fg = raw[:, 3:] > 0
    return torch.cat([raw[:, :3] * fg, 2 * fg.float() - 1], 1)


# Padding: a blue-channel change at a contact of exactly one swatch pair.
def sites(x):
    lab, a = _features(x[0])
    stride = x.shape[-1] + 2
    ramps, rays, _, _ = _stencil(lab.numpy(), a.numpy(), stride, 0.2, 0.065)
    groups = defaultdict(list)
    for patch in ramps:
        for edges in patch:
            for p, degree in Counter(p for edge in edges for p in edge).items():
                groups[p].append((degree, len(edges), len(patch)))
    weights = channel_weights(x)[0, 2]
    out = []
    for p, hits in groups.items():
        if len(hits) != 1:
            continue
        y, z = divmod(int(p), stride)
        y -= 1
        z -= 1
        degree, contacts, pairs = hits[0]
        out.append(
            dict(
                y=y,
                x=z,
                degree=degree,
                contacts=contacts,
                rgb_weight=float(weights[y, z]),
                pairs=pairs,
                patches=len(ramps),
                profile_groups=len(rays),
                rays=sum(map(len, rays)),
            )
        )
    return out


def key(p):
    return p["degree"], p["contacts"], p["rgb_weight"]


def choose(candidates, family):
    def rank(obj):
        return hashlib.sha256(f"{family}:{obj}".encode()).digest()

    common = set.intersection(*[{key(p) for p in group} for group in candidates.values()])
    match = min(common, key=rank) if common else None
    choices = {}
    for mode in ("free", "matched"):
        for side, group in candidates.items():
            eligible = [p for p in group if mode == "free" or key(p) == match]
            if eligible:
                choices[mode, side] = min(eligible, key=lambda p: rank((side, p["y"], p["x"])))
    return choices


def probe(x, site, pad=0):
    if pad:
        x = torch.cat(
            [
                torch.nn.functional.pad(x[:, :3], (pad,) * 4),
                torch.nn.functional.pad(x[:, 3:], (pad,) * 4, value=-1),
            ],
            1,
        )
    i, j = site["y"] + pad, site["x"] + pad
    edit = x.clone()
    edit[0, 2, i, j] += 0.125 if x[0, 2, i, j] < 0 else -0.125
    v = (-edit).requires_grad_()
    b = (channel_weights(x) * (v + x).square()).mean()
    g, vec = shading_terms(-v, x)
    grads = torch.stack([torch.autograd.grad(loss, v, retain_graph=True)[0][0] for loss in (b, g, vec)])
    assert torch.isfinite(grads).all() and g > 0 and b > 0
    expected = site["rgb_weight"] * 0.125**2 / x.numel()
    np.testing.assert_allclose(float(b.detach()), expected, rtol=2e-6)
    return dict(
        B=float(b.detach()),
        G=float(g.detach()),
        V=float(vec.detach()),
        area=int((x[:, 3] > 0).sum()),
        side=x.shape[-1],
        blue=float(x[0, 2, i, j]),
    ), grads.double().numpy()


def norm(a):
    return np.linalg.norm(a.ravel())


def total(grads, weight):
    b, g, v = grads
    return b + weight * (g + v) / 2


def scores(meta, grads):
    b, g, v = grads
    c = 1024 / meta["side"] ** 2
    r = dict(meta, norm_B=norm(b))
    for name, w in [("fixed", 1), ("canvas", c), ("occupied", c * meta["area"] / 100)]:
        for term, a in [("G", g), ("V", v), ("J", (g + v) / 2)]:
            r[term + "_" + name] = w * norm(a) / norm(b)
        mix = total(grads, w)
        r["cos_" + name] = (mix * b).sum() / (norm(mix) * norm(b))
    return r


def padding(x, pixel):
    options = {32 * s["y"] + s["x"]: s for s in sites(x)}
    if pixel == "-" and not options:
        return []
    if pixel == "-" or int(pixel) not in options:
        raise ValueError("pinned site disagrees with target contacts")
    site = options[int(pixel)]
    meta, a = probe(x, site)
    padded, ap = probe(x, site, 16)
    # Compare the entire field, including any support outside the original.
    aligned = np.zeros_like(ap)
    aligned[:, :, 16:48, 16:48] = a
    for name, w in [("canvas", 1), ("occupied", meta["area"] / 100)]:
        ref = total(aligned, w)
        padded["error_" + name] = norm(4 * total(ap, w / 4) - ref) / norm(ref)
    return [scores(dict(**site, **meta), a), scores(dict(**site, **padded), ap)]


def compare_sizes(paths):
    """Separate diagnostic on a user-supplied triplet. Never resample or pad."""
    images = {s: load(path, s) for s, path in zip((16, 32, 64), paths)}
    choices = choose({s: sites(x) for s, x in images.items()}, paths[1].stem)
    for mode in ("free", "matched"):
        rows = []
        for side, x in images.items():
            site = choices.get((mode, side))
            if site is not None:
                meta, a = probe(x, site)
                rows.append(scores(dict(**site, **meta), a))
        spans = {}
        if len(rows) == 3:
            for term in ("G", "V", "J"):
                for weight in ("fixed", "canvas", "occupied"):
                    field = f"{term}_{weight}"
                    values = [r[field] for r in rows]
                    spans[field] = max(values) / min(values) if min(values) > 0 else None
        print(json.dumps(dict(mode=mode, rows=rows, spans=spans), allow_nan=False))


# Peak erasures: compare two graphs of mean errors, not the contact loss G.
def lab_flat(x):
    return _features(x[0])[0].reshape(34, 34, 3)[1:-1, 1:-1].reshape(-1, 3)


class Steps:
    """Each node averages OKLab residuals at fixed target memberships."""

    def __init__(self, nodes, edges):
        self.members = [p for node in nodes for p in node]
        self.indices = torch.tensor([i for i, node in enumerate(nodes) for _ in node], dtype=torch.long)
        self.sizes = torch.tensor([len(node) for node in nodes])[:, None]
        self.a = [i for i, j, w in edges]
        self.b = [j for i, j, w in edges]
        self.weights = torch.tensor([w for i, j, w in edges], dtype=torch.float32)

    def __call__(self, error):
        if not self.a:
            return error.sum() * 0
        means = (
            error.new_zeros((len(self.sizes), 3)).index_add(0, self.indices, error[self.members])
            / self.sizes
        )
        diff = means[self.b] - means[self.a]
        return (self.weights * diff.square().sum(1)).sum()


def layout(x):
    """Four-neighbour contacts for global swatches; chroma links for local ramps."""
    lab = lab_flat(x.detach())
    colors = lab.numpy()
    fill = ((x[0, 3].flatten() > 0) & (lab[:, 0] >= 0.2)).numpy()
    near = defaultdict(list)
    links = defaultdict(list)
    swatches = defaultdict(list)
    counts = Counter()
    for p in np.flatnonzero(fill).tolist():
        swatches[tuple(colors[p])].append(p)
        for q in (p + 1, p + 32):
            if q >= 1024 or (q == p + 1 and q % 32 == 0) or not fill[q]:
                continue
            near[p].append(q)
            near[q].append(p)
            a, b = tuple(colors[p]), tuple(colors[q])
            if a[0] != b[0]:
                counts[min(a, b), max(a, b)] += 1
            if ((colors[p, 1:] - colors[q, 1:]) ** 2).sum() <= 0.065**2:
                links[p].append(q)
                links[q].append(p)
    ids = {color: i for i, color in enumerate(swatches)}
    n = sum(counts.values())
    graph = Steps(list(swatches.values()), [(ids[a], ids[b], k / n) for (a, b), k in counts.items()])
    labels = np.full(1024, -1)
    ramps = []
    for p in np.flatnonzero(fill).tolist():
        if labels[p] >= 0:
            continue
        labels[p] = p
        todo = [p]
        shades = defaultdict(list)
        while todo:
            q = todo.pop()
            shades[tuple(colors[q])].append(q)
            for r in links[q]:
                if labels[r] < 0:
                    labels[r] = p
                    todo.append(r)
        if len(shades) > 1 and len({c[0] for c in shades}) == len(shades):
            ramps.append([shades[c] for c in sorted(shades)])
    nodes, edges = [], []
    for ramp in ramps:
        for i in range(len(nodes), len(nodes) + len(ramp) - 1):
            edges.append((i, i + 1, 1 / (len(ramps) * (len(ramp) - 1))))
        nodes.extend(ramp)
    local = Steps(nodes, edges)
    peaks = []
    for p in sorted(near):
        q = max(near[p], key=lambda r: (colors[r, 0], -r))
        if colors[p, 0] > colors[q, 0]:
            peaks.append((p, q))
    return lab, fill, labels, graph, local, peaks


def evaluate(x, fields, p, q):
    lab, fill, labels, graph, local, _ = fields
    edit = x.clone()
    edit.flatten(2)[0, :3, p] = x.flatten(2)[0, :3, q]
    v = (-edit).requires_grad_()
    error = lab_flat(-v) - lab
    delta = (x - edit).reshape(4, -1).double()
    # At t=1, zt=0, velocity error is target minus edit. Differentiate B directly.
    base = delta * channel_weights(x).reshape(4, -1) * (2 / x.numel())
    dot = (base * delta).sum().item()
    assert dot > 0
    row = dict(
        pixel=p,
        donor=q,
        lightness_drop=float(lab[p, 0] - lab[q, 0]),
        B=dot / 2,
        patch_pixels=int((labels == labels[p]).sum()),
        donor_outside=bool(labels[p] != labels[q]),
    )
    for name, steps in [("global", graph), ("local", local)]:
        loss = steps(error)
        grad = torch.autograd.grad(loss, v, retain_graph=True)[0].reshape(4, -1).double()
        assert torch.isfinite(grad).all() and not grad[3].any() and not grad[:, ~fill].any()
        row[name + "_zero"] = not grad.any().item()
        combined = base + grad
        energy = combined.square().sum(0)
        total = energy.sum().item()
        projection = (combined * delta).sum().item()
        row[name + "_loss"] = loss.item()
        row[name + "_gain"] = projection / dot
        row[name + "_cos"] = projection / (total * delta.square().sum().item()) ** 0.5
        row[name + "_other"] = energy[torch.arange(1024) != p].sum().item() / total
        row[name + "_outside"] = energy[labels != labels[p]].sum().item() / total
        if name == "local":
            assert row["local_outside"] == 0
    row["paired_delta"] = row["local_gain"] - row["global_gain"]
    return row


def ramp_stats(probes):
    result = dict(
        peaks=len(probes),
        donors_outside=sum(p["donor_outside"] for p in probes),
        singletons=sum(p["patch_pixels"] == 1 for p in probes),
    )
    for arm in ("global", "local"):
        result[arm + "_zero"] = sum(p[arm + "_zero"] for p in probes)
        result[arm + "_spread"] = sum(p[arm + "_outside"] > 0 for p in probes)
    if probes:
        for k in probes[0]:
            if k.endswith(("_gain", "_cos", "_other", "_delta")):
                result[k] = median(p[k] for p in probes)
    return result


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize(pads, ramps):
    for side in (32, 64):
        rows = [r for r in pads if r["side"] == side]
        print(
            side,
            "px",
            len(rows),
            "median ratios",
            {w: float(median(r["J_" + w] for r in rows)) for w in ("fixed", "canvas", "occupied")},
        )
    print(
        "maximum aligned relative error",
        max(max(r["error_canvas"], r["error_occupied"]) for r in pads if r["side"] == 64),
    )
    eligible = [r for r in ramps if r["peaks"]]
    print("sprites with peaks", len(eligible), "of", len(ramps))
    for k in ramps[0]:
        if k != "png":
            print(
                k,
                median(r[k] for r in eligible)
                if k.endswith(("_gain", "_cos", "_other", "_delta"))
                else sum(r[k] for r in ramps),
            )
    ds = [r["paired_delta"] for r in eligible]
    print("local higher/tie/lower", sum(d > 0 for d in ds), sum(d == 0 for d in ds), sum(d < 0 for d in ds))


def replay(root, out):
    with (HERE / "prior_subset.csv").open() as f:
        subset = list(csv.DictReader(f))
    if len(subset) != 35 or len({r["sha256"] for r in subset}) != 35:
        raise ValueError("incomplete or duplicated subset")
    images = [load(root / r["png"], 32, r["sha256"]) for r in subset]
    out.mkdir(exist_ok=False)
    pads, ramps, peaks = [], [], []
    for r, x in zip(subset, images):
        name = r["png"]
        pads.extend(dict(png=name, **p) for p in padding(x, r["padding_pixel"]))
        fields = layout(x)
        probes = [evaluate(x, fields, p, q) for p, q in fields[-1]]
        peaks.extend(dict(png=name, **p) for p in probes)
        ramps.append(dict(png=name, **ramp_stats(probes)))
    for name, rows in [("padding", pads), ("peaks", peaks), ("ramps", ramps)]:
        table(out / (name + ".csv"), rows)
    summarize(pads, ramps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay_parser = commands.add_parser("replay", help="verify and score the published subset")
    replay_parser.add_argument("png_dir", type=Path)
    replay_parser.add_argument("out", type=Path, help="new output directory")
    sizes = commands.add_parser("sizes", help="diagnostic only: supply 16, 32 and 64 px PNGs in order")
    sizes.add_argument("png", type=Path, nargs=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "replay":
        replay(args.png_dir, args.out)
    else:
        compare_sizes(args.png)
