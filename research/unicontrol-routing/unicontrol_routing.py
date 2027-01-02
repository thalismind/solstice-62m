"""Synthetic task routing at one feature site. Not UniControl model or author code."""

import csv
import sys
from itertools import product
from typing import NamedTuple

VALUES = (None, -1, 0, 1)
INSTRUCTIONS = {"A": (2, 0, 0), "B": (0, 2, 0), "AB": (1, 1, 1)}


class Reading(NamedTuple):
    route: str
    features: tuple[int, int]
    gains: tuple[int, int] | None
    raw: int


def project(kernel, gains, features):
    """UniControl §3.2: scale input channels, equivalently the kernel's columns."""
    x, y = features
    u, v = gains
    return tuple(left * u * x + right * v * y for left, right in kernel)


def read(a, b, d, *, strengths=(1, 1), instruction=None, kernel=((1, 1),)):
    """Choose both the experts and the instruction from the active keys unless overridden."""
    sa, sb = strengths
    use_a = a is not None and sa != 0
    use_b = b is not None and sb != 0
    if not (use_a or use_b):
        return Reading("off", (0, 0), None, 0)
    keys = ("A" if use_a else "") + ("B" if use_b else "")
    left = (2 * sa * a, sa * a) if use_a else (0, 0)
    right = (sb * b, 2 * sb * b) if use_b else (0, 0)
    x, y = left[0] + right[0], left[1] + right[1]
    i, j, k = INSTRUCTIONS[keys] if instruction is None else instruction
    gains = (i + 2 * j + d * k, 2 * i + j - d * k)
    (raw,) = project(kernel, gains, (x + 1, y + 1))
    return Reading(keys, (x, y), gains, raw)


def grid():
    yield "a,b,d,route,f1,f2,h1,h2,raw,blank,delta,A_only,B_only,independent_raw,independent_delta".split(",")
    for a, b, d in product(VALUES, VALUES, (-1, 0, 1)):
        joint = read(a, b, d)
        za = None if a is None else 0
        zb = None if b is None else 0
        blank = read(za, zb, d).raw
        left = read(a, None, d).raw
        right = read(None, b, d).raw
        separate_blank = read(za, None, d).raw + read(None, zb, d).raw
        yield (
            "off" if a is None else a,
            "off" if b is None else b,
            d,
            joint.route,
            *joint.features,
            *(joint.gains or (None, None)),
            joint.raw,
            blank,
            joint.raw - blank,
            left,
            right,
            left + right,
            left + right - separate_blank,
        )


if __name__ == "__main__":
    csv.writer(sys.stdout, lineterminator="\n").writerows(grid())
