"""Unsigned contrast across target ridge paths. CPU diagnostic on native 32 px priors."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import hypot
from pathlib import Path
from statistics import median

import numpy as np
import torch

import prior_gradients as pg


def cell(y, x):
    return y * 32 + x if 0 <= y < 32 and 0 <= x < 32 else -1


def ridges(light, labels, eligible):
    """Dual edges separating strict local maxima of side contrast in a patch."""
    graphs = defaultdict(lambda: defaultdict(list))
    for p, patch in enumerate(labels.tolist()):
        if patch not in eligible:
            continue
        y, x = divmod(p, 32)
        for dy, dx in ((0, 1), (1, 0)):
            q = cell(y + dy, x + dx)
            if q < 0 or labels[q] != patch:
                continue
            gap = abs(light[q] - light[p])
            if gap == 0:
                continue
            left, right = cell(y - dy, x - dx), cell(y + 2 * dy, x + 2 * dx)
            if any(
                r >= 0 and labels[r] == patch and abs(light[r] - light[s]) >= gap
                for r, s in ((left, p), (right, q))
            ):
                continue
            a, b = (y + dy, x + dx), (y + 1, x + 1)
            graphs[patch][a].append(b)
            graphs[patch][b].append(a)
    return graphs


def chains(graph):
    """Edge-disjoint maximal chains. Consume open paths before degree-two cycles."""
    taken = set()
    for a in sorted(graph, key=lambda v: (len(graph[v]) == 2, v)):
        for b in sorted(graph[a]):
            if (a, b) in taken:
                continue
            path = [a, b]
            taken.update(((a, b), (b, a)))
            while len(graph[path[-1]]) == 2 and path[-1] != a:
                u, v = path[-2:]
                w = next(w for w in graph[v] if w != u)
                assert (v, w) not in taken
                path.append(w)
                taken.update(((v, w), (w, v)))
            yield path
    assert len(taken) == sum(map(len, graph.values()))


def walk(start, normal, origin2, patch, labels):
    """Grid crossings along a half-line. Compare times exactly in doubled units."""
    y, x = start
    ny, nx = normal
    sy, sx = (1 if ny > 0 else -1), (1 if nx > 0 else -1)
    pixels, distances = [], []
    while True:
        p = cell(y, x)
        if p < 0 or labels[p] != patch:
            break
        pixels.append(p)
        dy = abs(2 * (y + (sy > 0)) - origin2[0])
        dx = abs(2 * (x + (sx > 0)) - origin2[1])
        cy, cx = dy * abs(nx), dx * abs(ny)
        if cy == cx:
            break  # Corner: no unique next side.
        if cy < cx:
            y += sy
            t = dy / abs(ny)
        else:
            x += sx
            t = dx / abs(nx)
        distances.append(t * hypot(ny, nx) / 2)
    return pixels, distances[: max(0, len(pixels) - 1)]


def station(a, b, tangent, patch, labels):
    """Intersect the chord normal through this segment midpoint with cell sides."""
    ny, nx = -tangent[1], tangent[0]
    if ny * (b[1] - a[1]) == nx * (b[0] - a[0]):
        return None  # The fitted normal would run along this edge.
    mid = (a[0] + b[0], a[1] + b[1])
    halves = []
    for s in (-1, 1):
        direction = (s * ny, s * nx)
        start = tuple((m - (n < 0)) // 2 for m, n in zip(mid, direction))
        halves.append(walk(start, direction, mid, patch, labels))
    (left, dl), (right, dr) = halves
    if left and right:
        return dict(
            edge=[a, b],
            normal=[ny, nx],
            pixels=left[::-1] + right,
            offsets=[-d for d in reversed(dl)] + [0.0] + dr,
            center=len(dl),
        )
    return None


def contrast(light, station):
    return np.abs(np.diff(light[station["pixels"]]))


def maxima(values):
    return [j for j in range(1, len(values) - 1) if values[j - 1] < values[j] > values[j + 1]]


def trace(light, labels, eligible):
    paths, counts = [], Counter()
    for patch, graph in ridges(light, labels, eligible).items():
        for vertices in chains(graph):
            n = len(vertices) - 1
            counts["sides"] += n
            if n == 1:
                counts["single_sides"] += 1
                continue
            closed = vertices[0] == vertices[-1] and len(graph[vertices[0]]) == 2
            lines, ends = [], []
            for i, (a, b) in enumerate(zip(vertices, vertices[1:])):
                # Secant across the current segment and its available neighbours.
                u = vertices[(i - 1) % n if closed else max(0, i - 1)]
                v = vertices[(i + 2) % n if closed else min(n, i + 2)]
                tangent = (v[0] - u[0], v[1] - u[1])
                line = station(a, b, tangent, patch, labels)
                if not line:
                    counts["ambiguous"] += 1
                    continue
                counts["oblique"] += int(all(line["normal"]))
                tip = len(lines)
                lines.append(line)
                if closed or i not in (0, n - 1):
                    continue
                vertex = a if i == 0 else b
                if len(graph[vertex]) != 1:
                    counts["junction_ends"] += 1
                    continue
                dy, dx = (b[0] - a[0], b[1] - a[1])
                step = -1 if i == 0 else 1
                c, d = [(y + step * dy, x + step * dx) for y, x in (a, b)]
                extra = station(c, d, tangent, patch, labels)
                if not extra:
                    counts["clipped_ends"] += 1
                    continue
                drop = contrast(light, line)[line["center"]] - contrast(light, extra)[extra["center"]]
                ends.append(dict(tip=tip, beyond=len(lines), falloff=float(drop)))
                lines.append(extra)
            if lines:
                paths.append(dict(patch=patch, vertices=vertices, closed=closed, stations=lines, ends=ends))
    return paths, counts


class UnsignedProfiles:
    """Average over crossings within station, stations within path, then paths."""

    def __init__(self, paths, target):
        pairs, weights = [], []
        for path in paths:
            lines = path["stations"]
            for line in lines:
                pixels = line["pixels"]
                pairs.extend(zip(pixels, pixels[1:]))
                weights.extend([1 / (len(paths) * len(lines) * (len(pixels) - 1))] * (len(pixels) - 1))
        self.weights = target.new_tensor(weights)
        if pairs:
            self.i, self.j = torch.tensor(pairs).T
            self.ref = self.steps(target.detach())

    def steps(self, light):
        return (light[self.i] - light[self.j]).abs()

    def __call__(self, light):
        if not self.weights.numel():
            return light.sum() * 0
        return (self.weights * (self.steps(light) - self.ref).square()).sum()


def edits(paths, x, light, peaks, counts):
    """First occurrence of each distinct changed RGB map. Do not repeat peak edits."""
    rgb = x[0, :3].reshape(3, -1).T.tolist()

    def key(pairs):
        return tuple(sorted((p, tuple(rgb[q])) for p, q in pairs if rgb[p] != rgb[q]))

    seen = {key([(p, q)]) for p, q in peaks}
    probes = []

    def add(kind, i, j, pairs, **details):
        k = key(pairs)
        if not k or k in seen:
            counts["redundant"] += 1
            return
        seen.add(k)
        probes.append(dict(kind=kind, path=i, station=j, copies=pairs, **details))

    for i, path in enumerate(paths):
        lines = path["stations"]
        for end in path["ends"]:
            if end["falloff"] <= 0:
                continue

            def pair(line):
                c = line["center"]
                return line["pixels"][c : c + 2]

            a, b = end["tip"], end["beyond"]
            add("ending", i, a, list(zip(pair(lines[b]), pair(lines[a]))), beyond=b, before=end["falloff"])
        for j, line in enumerate(lines):
            if any(e["beyond"] == j for e in path["ends"]):
                continue
            c = line["center"]
            peaks_at = maxima(contrast(light, line))
            if c not in peaks_at:
                continue
            for k in peaks_at[max(0, peaks_at.index(c) - 1) : peaks_at.index(c) + 2]:
                if k == c:
                    continue
                gap = line["offsets"][k]
                line.setdefault("gaps", []).append(gap)
                a, b = line["pixels"][k : k + 2]
                add(
                    "spacing", i, j, [(a, b) if k > c else (b, a)], side=1 if k > c else -1, before=abs(gap)
                )
    return probes


def observed(row, lines, light):
    line = lines[row["station"]]
    c = line["center"]
    values = contrast(light, line)
    if row["kind"] == "ending":
        beyond = lines[row["beyond"]]
        after = float(values[c] - contrast(light, beyond)[beyond["center"]])
        return dict(after=after, outcome="extended" if after == 0 else "residual")
    peaks = maxima(values)
    if c not in peaks:
        return dict(after=None, outcome="anchor_lost")
    gaps = [abs(line["offsets"][k]) for k in peaks if (k - c) * row["side"] > 0]
    if not gaps:
        return dict(after=None, outcome="secondary_lost")
    after = min(gaps)
    return dict(
        after=after,
        outcome="nearer" if after < row["before"] else "farther" if after > row["before"] else "same",
    )


def prepare(x):
    lab, _, labels, _, ramp, peaks = pg.layout(x.detach())
    light = lab[:, 0].double().numpy()
    paths, counts = trace(light, labels, set(labels[ramp.members]))
    probes = edits(paths, x, light, peaks, counts)
    return lab, labels, ramp, paths, counts, probes


def score(x, fields):
    lab, labels, ramp, paths, counts, probes = fields
    unsigned = UnsignedProfiles(paths, lab[:, 0])
    weights = pg.channel_weights(x)
    assert unsigned(lab[:, 0]) == 0 and ramp(lab - lab) == 0
    for row in probes:
        path = paths[row["path"]]
        edit = x.clone()
        for p, q in row["copies"]:
            assert labels[p] == labels[q] == path["patch"]
            edit.flatten(2)[0, :3, p] = x.flatten(2)[0, :3, q]
        v = (-edit).requires_grad_()
        pred = pg.lab_flat(-v)
        row.update(observed(row, path["stations"], pred[:, 0].detach().double().numpy()))
        u, r = unsigned(pred[:, 0]), ramp(pred - lab)
        e = (x - edit).double()
        base = 2 * weights * e / x.numel()
        dot = (base * e).sum().item()
        assert dot > 0
        row.update(B=dot / 2, U=u.item(), R=r.item())
        for arm, aux in [("unsigned", u), ("joint", (u + r) / 2)]:
            g = torch.autograd.grad(aux, v, retain_graph=(arm == "unsigned"))[0].double()
            assert torch.isfinite(g).all() and not g[:, 3].any()
            assert not g.flatten(2)[:, :, labels != path["patch"]].any()
            combined = base + g
            energy = combined.square().sum(1)
            row[arm + "_gain"] = (combined * e).sum().item() / dot
            row[arm + "_zero"] = not g.any().item()
            row[arm + "_other"] = energy[~e.any(1)].sum().item() / energy.sum().item()
        row["delta"] = row["joint_gain"] - row["unsigned_gain"]
    return dict(paths=paths, counts=counts, probes=probes)


def summarize(cases, out):
    geometry, sprites, edits = [], [], []
    for case in cases:
        name, paths = case["png"], case["paths"]
        ends = [e for p in paths for e in p["ends"]]
        gaps = [abs(g) for p in paths for s in p["stations"] for g in s.get("gaps", [])]
        geometry.append(
            dict(
                png=name,
                paths=len(paths),
                closed=sum(p["closed"] for p in paths),
                stations=sum(len(p["stations"]) for p in paths),
                gaps=len(gaps),
                spacing=median(gaps) if gaps else None,
                ends=len(ends),
                fading=sum(e["falloff"] > 0 for e in ends),
                **case["counts"],
            )
        )
        for kind in ("spacing", "ending"):
            rows = [r for r in case["probes"] if r["kind"] == kind]
            stats = dict(png=name, kind=kind, edits=len(rows))
            if rows:
                for k in (
                    "before",
                    "B",
                    "U",
                    "R",
                    "unsigned_gain",
                    "joint_gain",
                    "delta",
                    "unsigned_other",
                    "joint_other",
                ):
                    stats[k] = median(r[k] for r in rows)
                for arm in ("unsigned", "joint"):
                    stats[arm + "_zero"] = sum(r[arm + "_zero"] for r in rows)
                    stats[arm + "_opposed"] = sum(r[arm + "_gain"] < 1 for r in rows)
            sprites.append(stats)
            edits.extend(dict(png=name, **r) for r in rows)
    pg.table(out / "seam_geometry.csv", geometry)
    pg.table(out / "seam_sprites.csv", sprites)
    pg.table(out / "seam_edits.csv", edits)
    print(
        "geometry totals",
        {
            k: sum(s.get(k, 0) for s in geometry)
            for k in sorted(set().union(*geometry) - {"png", "spacing"})
        },
    )
    print("without paths", sum(not s["paths"] for s in geometry))
    for kind in ("spacing", "ending"):
        group = [s for s in sprites if s["kind"] == kind and s["edits"]]
        rows = [r for r in edits if r["kind"] == kind]
        print(kind, len(group), "sprites", len(rows), "edits", Counter(r["outcome"] for r in rows))
        if group:
            print(
                "medians",
                {
                    k: median(s[k] for s in group)
                    for k in group[0]
                    if k not in ("png", "kind", "edits") and not k.endswith(("_zero", "_opposed"))
                },
            )
            print(
                "totals",
                {k: sum(s[k] for s in group) for k in group[0] if k.endswith(("_zero", "_opposed"))},
            )
            print("joint higher/tie/lower", Counter(int(np.sign(s["delta"])) for s in group))


def run(subset, root, out):
    images = [pg.load(root / r["png"], 32, r["sha256"]) for r in subset]
    out.mkdir(exist_ok=False)
    fields = [prepare(x) for x in images]
    print(
        "pre-score",
        len(images),
        "native PNGs",
        Counter(r["kind"] for f in fields for r in f[-1]),
        flush=True,
    )
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    files = []
    for r, x, f in zip(subset, images, fields):
        case = dict(png=r["png"], sha256=r["sha256"], code=code, **score(x, f))
        dest = out / (r["png"] + ".json")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(case, allow_nan=False) + "\n")
        tmp.replace(dest)
        files.append(dest)
    summarize([json.loads(p.read_text()) for p in files], out)


def published():
    data = (pg.HERE / "prior_subset.csv").read_bytes()
    if (
        hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        != "c122f461a7a9026f50e21a5c812ac9d4ed26370279fd594f4e5440923121ab49"
    ):
        raise ValueError("changed subset")
    return list(csv.DictReader(data.decode().splitlines()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png_dir", type=Path)
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(published(), args.png_dir, args.out)
