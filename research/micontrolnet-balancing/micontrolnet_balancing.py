"""MIControlNet v1 arithmetic and synthetic counterexamples. Integer or Fraction inputs only."""

from fractions import Fraction as F
from itertools import product


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def add(a, b, scale=1):
    return tuple(x + scale * y for x, y in zip(a, b, strict=True))


def printed(a, b):
    """Eq. 8. Equal inputs deliberately raise ZeroDivisionError."""
    d = add(b, a, -1)
    return min(F(1), max(F(0), F(dot(d, b), dot(d, d))))


def minimum_norm(a, b):
    """Our comparator: solve for the weight on b from the quadratic, independently of Eq. 8."""
    aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
    u = F(aa - ab, aa - 2 * ab + bb)
    return min(F(1), max(F(0), u))


def combine(a, b, weight=printed):
    return add(a, add(b, a, -1), weight(a, b))


def gain(q):
    # Apply the stated cap before division; its extension to q=1 is our convention.
    return 20 if q >= F(20, 21) else q / (1 - q)


def inject(base, control, weight=printed):
    return add(base, control, gain(weight(base, control)))


def route(cue, strength=1):
    """Two sites, with a bias and a shared sum. Not a learned branch."""
    if cue is None or strength == 0:
        return (0, 0)
    return tuple(strength * (1 + value + sum(cue)) for value in cue)


# Solstice loss arithmetic. Same deterministic clean and noise arrays for every cue.
CANVAS = tuple(product(range(32), repeat=2))
FILL = frozenset(product(range(12, 20), repeat=2))
HIDDEN = frozenset(product(range(13, 19), repeat=2))
VISIBLE = FILL - HIDDEN


def weights(p, fill=FILL):
    i, j = p
    patch = [(i + di, j + dj) in fill for di, dj in product(range(-1, 2), repeat=2)]
    ring = max(patch) - min(patch)  # off-canvas sites are background
    rgb = (1 if p in fill else F(3, 20)) + F(ring, 2)
    return (rgb, rgb, rgb, 1 + ring)


def velocity(clean, noise, t, head):
    xt = (1 - t) * clean + t * noise
    return F(xt - head, max(t, F(1, 20)))


def errors(offset):
    """Weighted squared errors, summed over RGBA at each site. At t=1/2 the ideal head is clean."""
    result = {}
    for p in CANVAS:
        i, j = p
        rgba = ((-1) ** j, (-1) ** i, 0, 1 if p in FILL else -1)
        channels = zip(rgba, (0, 1, -1, 2), add(rgba, offset(p)), strict=True)
        residual = [velocity(x, z, F(1, 2), h) - (z - x) for x, z, h in channels]
        result[p] = dot(weights(p), [r * r for r in residual])
    return result


def cue_errors(lines, bias=F(1, 2)):
    # Only the red prediction changes. No mask in the target, weights or denominator.
    return errors(lambda p: (bias * ((p in FILL) - (p in lines)), 0, 0, 0))


def mean(row, sites=CANVAS):
    return F(sum(row[p] for p in sites), 4 * len(sites)) if sites else None


def sign_probes(j):
    """Eq. 18 for a fixed example matrix: (Jᵀr)·(Jᵀr − Jr) for every sign vector r."""
    cols = tuple(zip(*j, strict=True))
    for r in product((-1, 1), repeat=len(j)):
        left = tuple(dot(col, r) for col in cols)
        right = tuple(dot(row, r) for row in j)
        yield dot(left, left) - dot(left, right)


def results():
    a, b = (1, 0), (0, 2)
    c, m = combine(a, b), combine(a, b, minimum_norm)
    conflict = (-2, 1)
    other = route(a)
    hidden = cue_errors(VISIBLE)
    rows = [
        ("Weight on b: printed vs minimum norm", printed(a, b), minimum_norm(a, b)),
        ("Squared length, same comparison", dot(c, c), dot(m, m)),
        ("Blend dotted with a, b = (−2, 1)", dot(a, combine(a, conflict)), dot(a, combine(a, conflict, minimum_norm))),
        ("Add another branch: blank vs omitted", add(other, route((0, 0))), add(other, route(None))),
        ("Red error behind mask: full vs visible loss", mean(hidden), mean(hidden, VISIBLE)),
    ]
    return "\n".join(
        ["| Check | First | Comparison |", "|---|---:|---:|", *(f"| {name} | {x} | {y} |" for name, x, y in rows)]
    )


if __name__ == "__main__":
    print(results())
