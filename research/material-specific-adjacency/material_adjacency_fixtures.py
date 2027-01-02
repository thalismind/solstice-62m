"""Generate the synthetic material-specific adjacency measurements on CPU."""

import csv
import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F


# Local copies of Solstice's palette.oklab and solstice_data.channel_weights.
def oklab(rgb):
    """[..., 3] sRGB in [0, 1] -> OKLab [..., 3]."""
    c = rgb.clamp(0, 1)
    c = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = c.new_tensor(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    m2 = c.new_tensor(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    )
    return ((c @ m1.T).clamp(min=0) ** (1 / 3)) @ m2.T


def channel_weights(x0):
    """Loss weights: RGB 0.15 background / 1.0 sprite / +0.5 on the silhouette ring; alpha 1 + 1 on the ring."""
    fg = (x0[:, 3:4] > 0).float()
    p = F.pad(fg, (1, 1, 1, 1))
    edge = (F.max_pool2d(p, 3, 1) + F.max_pool2d(-p, 3, 1)).clamp(0, 1)
    rgb = 0.15 * (1 - fg) + fg + 0.5 * edge
    return torch.cat([rgb.expand(-1, 3, -1, -1), 1 + edge], 1)


PALETTES = {
    "repeated": ((76, 120, 164), (76, 120, 164)),
    "middle": ((76, 120, 164), (92, 120, 180)),
    "continuous": ((72, 96, 120), (144, 168, 192)),
    "flat": ((120, 120, 120), (144, 168, 192)),
}
EDITS = dict(pixel=1, stripe=32, seam=8, together=64, opposed=64, panel=64)


def fixture(palette, gap, edit):
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    rows = (y >= 12) & (y < 20)
    left = rows & (x >= 8) & (x < 16)
    right = rows & (x >= 16 + gap) & (x < 24 + gap)
    fill = left | right
    code = torch.zeros((32, 32), dtype=torch.float64)
    for side, triple in zip((left, right), PALETTES[palette]):
        code[side] = torch.tensor(triple, dtype=code.dtype).repeat_interleave(torch.tensor([2, 4, 2])).repeat(8)
    mid = left & (x >= 10) & (x < 14)
    other = right & (x >= 18 + gap) & (x < 22 + gap)
    altered = code.clone()
    if edit == "panel":
        # Constant OKLab translation for greys in the nonlinear sRGB branch.
        s = (code[left] / 255 + 1e-4) / 1.0001
        u = ((s + 0.055) / 1.055) ** 0.8
        altered[left] = ((1.055 * (u - 0.05) ** 1.25 - 0.055) * 1.0001 - 1e-4) * 255
    else:
        mask = {"pixel": mid & (x == 11) & (y == 14), "seam": left & (x == 15)}.get(edit, mid)
        altered[mask] -= 16
        if edit in ("together", "opposed"):
            altered[other] += 16 if edit == "opposed" else -16
    assert left.sum() == right.sum() == 64 and (code != altered).sum() == EDITS[edit]
    assert altered[fill].min() > 0 and altered.max() < 255 and not altered[~fill].any()

    def rgba(c):
        grey = (c / 127.5 - 1) * fill
        return torch.stack((grey, grey, grey, 2 * fill.double() - 1))[None]

    # Four-connected components of this geometry coincide with panels iff gap=1.
    all_one = torch.zeros_like(fill)
    groups = {
        "global": all_one,
        "connected": right if gap else all_one,
        "horizontal": y >= 16,
        "panels": right,
        "shifted": x >= 15,
    }
    return rgba(code), rgba(altered), fill, left, right, groups


def features(image):
    rgb = (image[0, :3].movedim(0, -1) + 1) / 2
    return oklab((rgb + 1e-4) / 1.0001)


def adjacency(target, fill, groups, edge_groups=None):
    """Node membership and oriented four-neighbour contacts, all target-only."""
    lab = features(target.detach())
    assert (lab[..., 0][fill] >= 0.2).all() and torch.equal(fill, target[0, 3] > 0)
    keys = torch.cat((groups[..., None].double(), target[0, :3].movedim(0, -1)), dim=2)
    _, node, size = torch.unique(keys[fill], dim=0, return_inverse=True, return_counts=True)
    grid = torch.full_like(fill, -1, dtype=torch.long)
    grid[fill] = node
    edge_groups = groups if edge_groups is None else edge_groups
    edges = []
    for axis in (0, 1):

        def pairs(a):
            return a.narrow(axis, 0, 31), a.narrow(axis, 1, 31)

        a, b = pairs(grid)
        light_a, light_b = pairs(lab[..., 0])
        ga, gb = pairs(edge_groups)
        keep = (a >= 0) & (b >= 0) & (light_a != light_b) & (ga == gb)
        edges.append(
            torch.stack(
                (
                    torch.where(light_a < light_b, a, b)[keep],
                    torch.where(light_a < light_b, b, a)[keep],
                )
            )
        )
    lo, hi = torch.cat(edges, dim=1)

    def loss(v):
        residual = (features(-v) - lab)[fill]
        means = residual.new_zeros((len(size), 3)).index_add(0, node, residual) / size[:, None]
        if not len(lo):
            return residual.sum() * 0
        return (means[hi] - means[lo]).square().sum() / len(lo)

    return loss, len(lo), len(size)


def dot(a, b):
    return (a * b).sum().item()


def measure(aux, base, e, left, right):
    total = base + aux
    norm2 = dot(total, total)
    aux2 = dot(aux, aux)
    changed = e[0].any(0)

    def share(g, mask):
        return g[0, :, mask].square().sum().item() / dot(g, g)

    def gain(mask):
        den = dot(base * mask, e)
        return dot(total * mask, e) / den if den else None

    return dict(
        gain=gain(left | right),
        gain_left=gain(left),
        gain_right=gain(right),
        cosine=dot(total, e) / math.sqrt(norm2 * dot(e, e)),
        unchanged=share(total, ~changed),
        right_energy=share(total, right),
        aux_norm_ratio=math.sqrt(aux2 / dot(base, base)),
        aux_cosine=dot(aux, e) / math.sqrt(aux2 * dot(e, e)) if aux2 else None,
    )


def evaluate(palette, gap, edit):
    target, pred, fill, left, right, groups = fixture(palette, gap, edit)
    digest = hashlib.sha256(torch.cat((target, pred)).numpy().tobytes()).hexdigest()
    e = target - pred
    v = (-pred).requires_grad_()
    weights = channel_weights(target)
    B = (weights * (v + target).square()).mean()
    base = torch.autograd.grad(B, v)[0]
    torch.testing.assert_close(base, 2 * weights * e / 4096)
    assert dot(base, e) > 0 and not base[0, :, ~fill].any()
    fields = {k: adjacency(target, fill, g) for k, g in groups.items()}
    fields["edge_only"] = adjacency(target, fill, groups["global"], right)
    common = fields["global"][1]
    stats = {
        "B": dict(
            contacts=0,
            nodes=0,
            loss_aux=0.0,
            gain_common=1.0,
            **measure(torch.zeros_like(e), base, e, left, right),
        )
    }
    for name, (loss, contacts, nodes) in fields.items():
        value = loss(v)
        aux = torch.autograd.grad(value, v)[0]
        assert torch.isfinite(aux).all() and not aux[0, 3].any() and not aux[0, :, ~fill].any()
        assert loss(-target) == 0 and contacts <= common
        if name == "panels" and not e[0, :, right].any():
            assert not aux[0, :, right].any()
        # Directional central difference in velocity coordinates, holding memberships fixed.
        h = 1e-4
        fd = ((loss(-pred + h * e) - loss(-pred - h * e)) / (2 * h)).item()
        assert math.isclose(fd, dot(aux, e), abs_tol=1e-12, rel_tol=1e-6)
        stats[name] = dict(
            contacts=contacts,
            nodes=nodes,
            loss_aux=value.item(),
            gain_common=1 + dot(aux, e) / dot(base, e) * contacts / common,
            **measure(aux, base, e, left, right),
        )
    assert stats["connected"] == stats["panels" if gap else "global"]
    return dict(
        palette=palette,
        gap=gap,
        edit=edit,
        sha256=digest,
        B=B.item(),
        changed=EDITS[edit],
        stats=stats,
    )


def rows(data):
    stats = data["stats"]
    fixed = {k: v for k, v in data.items() if k != "stats"}
    for truth, true, wrong in [
        ("distinct", "panels", "global"),
        ("same", "global", "panels"),
    ]:
        for arm, grouping in [
            ("B", "B"),
            ("global", "global"),
            ("connected", "connected"),
            ("horizontal", "horizontal"),
            ("material", true),
            ("wrong", wrong),
            ("shifted", "shifted"),
            ("edge_only", "edge_only"),
        ]:
            yield dict(**fixed, truth=truth, arm=arm, grouping=grouping, **stats[grouping])


def run(out):
    if not __debug__:
        raise RuntimeError("checks require assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("CPU float64", sys.version.split()[0], "torch", torch.__version__)
    out.mkdir(exist_ok=False)
    paths = []
    for p, g, e in product(PALETTES, (0, 1), EDITS):
        case = evaluate(p, g, e)
        path = out / f"{p}-{g}-{e}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(case, allow_nan=False, indent=2) + "\n")
        tmp.replace(path)
        paths.append(path)
    records = [r for path in paths for r in rows(json.loads(path.read_text()))]
    assert len(records) == 768 and len({r["sha256"] for r in records}) == 48
    with (out / "gradients.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("48 paired numeric inputs; 96 interpretations; 768 rows; 288 directional and identity checks passed")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
