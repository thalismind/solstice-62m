"""Print the fixed comparison. The reference uses neither the packed cues nor the edge extractor."""

from itertools import product

import numpy as np

from anycontrol_visibility import GRID, compose, extract, pack

# Left and top of B, front layer. The hole is cut after painting B.
CASES = {
    "gap": (21, 6, "B"),
    "partial": (12, 6, "B"),
    "contained": (6, 10, "B"),
    "hole": (12, 6, "B"),
    "reverse": (12, 6, "A"),
}
PAIRS = (("A", "B"), ("B", "A"))
POLICIES = ("overlay", "center", "stencil")


def fixture(case):
    x, y, front = CASES[case]
    a = np.zeros((4, *GRID), np.float32)
    b = np.zeros_like(a)
    a[[0, 3], 8:24, 4:20] = 1
    a[1, 12:19, 14:18] = 1
    b[[2, 3], y : y + 12, x : x + 10] = 1
    if case == "hole":
        b[:, 12:14, 14:16] = 0
    return compose(case, "native", a, b, front=front)


def reference(scene):
    """Select the winner directly by mask and order. Compare final RGBA tuples at neighbouring coordinates."""
    a, b = scene.sources["A"], scene.sources["B"]
    use_a = (a[3] == 1) & ((b[3] == 0) | (scene.key[2] == "A"))
    target = np.where(use_a, a, b)
    owner = np.where(use_a, 1, 2 * b[3])
    pixels = {(y, x): tuple(target[:, y, x]) for y, x in zip(*np.nonzero(owner))}
    line = np.zeros(GRID, bool)
    for (y, x), colour in pixels.items():
        adjacent = ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))
        line[y, x] = any(pixels.get(q) != colour for q in adjacent)
    return owner, np.stack((line, target[3], np.zeros_like(line))), target


def pair(scene, e, r):
    return {"edge": extract(scene, e, "edge"), "rough": extract(scene, r, "rough")}


def table():
    yield "case edge rough policy double hiddenE hiddenR visibleE keptE wrongE visibleR keptR wrongR"
    for case in CASES:
        scene = fixture(case)
        owner, edge, rough = reference(scene)
        for (e, r), policy in product(PAIRS, POLICIES):
            row = pack(scene, policy, **pair(scene, e, r))
            ev, rv = row[3].astype(bool), row[9].astype(bool)
            ve, vr = owner == (1 if e == "A" else 2), owner == (1 if r == "A" else 2)
            masks = (
                ev & rv,
                ev & ~ve,
                rv & ~vr,
                ve,
                ev & ve,
                ev & ve & (row[:3] != edge).any(axis=0),
                vr,
                rv & vr,
                rv & vr & (row[5:9] != rough).any(axis=0),
            )
            yield " ".join([case, e, r, policy, *(str(np.count_nonzero(mask)) for mask in masks)])


if __name__ == "__main__":
    print("\n".join(table()))
