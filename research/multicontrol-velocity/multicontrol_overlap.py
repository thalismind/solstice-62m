"""Exact RF examples: condition a joint Gaussian independently of MixDiffusion."""

import csv
import sys
from fractions import Fraction as F

import numpy as np

TIMES = tuple(map(F, "0 .01 .049 .05 .051 .5 .9 1".split()))
FLOOR = F(1, 20)


def arr(values):
    return np.vectorize(F, otypes=[object])(np.asarray(values, dtype=object))


def condition(mean, cov, evidence):
    # Scalar Gaussian conditioning. A zero-variance observation is either redundant or impossible.
    for i, value in evidence:
        col, var, residual = cov[:, i], cov[i, i], value - mean[i]
        assert var >= 0
        if var == 0:
            if residual:
                raise ValueError("outside joint support")
            continue
        mean = mean + col * (residual / var)
        cov = cov - np.outer(col, col) / var
    return mean, cov


def inv(k):
    # Only positive definite scalar and 2x2 covariances or precisions occur here.
    if len(k) == 1:
        assert k[0, 0] > 0
        return arr([[1 / k[0, 0]]])
    (a, b), (c, d) = k
    assert a > 0 and a * d > b * c
    return arr([[d, -b], [-c, a]]) / (a * d - b * c)


def oracle(t, prior, h, r, x, c):
    # Independent clean X, RF noise E and sensor error pair eta with covariance R.
    # Transform [X,E,eta] -> [V,x_t,C], then condition first on x_t.
    n = len(x)
    eye = arr(np.eye(n, dtype=int))
    z = np.full((n, 2), F(0))
    a = np.block([[-eye, eye, z], [(1 - t) * eye, t * eye, z], [h, z.T, arr([[1, 0], [0, 1]])]])
    k = np.full(a.shape, F(0))
    k[:n, :n], k[n : 2 * n, n : 2 * n], k[-2:, -2:] = prior, eye, r
    initial, joint = np.full(len(k), F(0)), a @ k @ a.T
    mean, cov = condition(initial, joint, enumerate(x, n))
    out = []
    for indices in [(), (0,), (1,), (0, 1), (1, 0)]:
        reports = [(i - 2, c[i]) for i in indices]
        m, s = condition(mean, cov, reports)
        if t:
            # Different conditional: compute the score of x_t|C before observing x_t.
            center, spread = condition(initial, joint, reports)
            state = slice(n, 2 * n)
            score = inv(spread[state, state]) @ (center[state] - x)
            assert np.array_equal(-t * score, x + (1 - t) * m[:n])
        out.append((m[:n], s[:n, :n]))
    reverse = out.pop()
    assert all(np.array_equal(p, q) for p, q in zip(out[3], reverse, strict=True))
    return out, cov[-2, -1]


def scalar(p, q, c, *, cross=0, prior=1, x="0.3"):
    return tuple(map(arr, ([[prior]], [[1], [1]], [[F(1, p), cross], [cross, F(1, q)]], [x], c)))


IDENTITY = [[1, 0], [0, 1]]


def axes(prior=IDENTITY, h=IDENTITY, cross=0):
    return tuple(map(arr, (prior, h, [[1, cross], [cross, 1]], ["1/3", "-1/5"], [1, -2])))


CASES = {
    "note": scalar(25, 4, [".7", "-.2"]),
    "repeat": scalar(2, 2, [1, 1], x=0),
    "silent": scalar(2, 2, [0, 1], x=0),
    "copy": scalar(2, 2, [1, 1], cross="1/2", x=0),
    "shared": scalar(2, 2, [1, 1], cross="1/4", x=0),
    "cancel": scalar(1, 1, [1, 1], cross="-1/2", x=0),
    "weak": scalar(F(1, 100), F(1, 50), [1, 2]),
    "strong": scalar(100000, 100000, [1, 1]),
    "unequal_strong": scalar(900000, 100000, [1, 1]),
    "nonunit": scalar(3, 7, [1, 2], prior=4),
    "axes": axes(),
    "rotated": axes(h=[[1, 1], [1, -1]]),
    "correlated": axes(prior=[[1, "3/5"], ["3/5", 1]]),
    "oblique": axes(h=[[1, 0], [1, 1]]),
    "shared_errors": axes(cross="1/2"),
}


def weights(t, prior_precision, p, q):
    """Eq. 19 gains for independent measurements of one clean coordinate, continuous at zero."""
    j0 = (1 - t) ** 2 + t * t * prior_precision
    return tuple((j0 + t * t * i) / (j0 + t * t * (p + q)) for i in (p, q))


def fmt(v):
    return ";".join(map(str, np.ravel(v)))


def check(name, t):
    prior, h, r, x, c = CASES[name]
    # Only the direct conditional is ground truth. Pooling below ignores correlated errors on purpose.
    post, cross = oracle(t, prior, h, r, x, c)
    b, u, v, joint = [m for m, _ in post]
    s0, s1, s2, sj = [k for _, k in post]
    j0, j1, j2 = map(inv, (s0, s1, s2))
    pooled = inv(j1 + j2 - j0)
    eq19 = pooled @ (j1 @ u + j2 @ v - j0 @ b)
    total, avg = u + v - b, (u + v) / 2
    if not r[0, 1]:
        assert np.array_equal(pooled, sj) and np.array_equal(eq19, joint)
    if not cross:
        assert np.array_equal(total, joint)
    if not t:
        assert np.array_equal(joint, -x) and np.array_equal(avg, -x)
    if t == 1:
        assert all(np.array_equal(x + (1 - t) * m, x) for m, _ in post)
    if name in ("axes", "rotated"):
        assert not cross and (not t or not np.array_equal(avg, joint))
    elif t and name in ("oblique", "correlated", "shared_errors"):
        assert cross and not np.array_equal(total, joint)
    if t and name in ("copy", "shared", "shared_errors"):
        assert not np.array_equal(eq19, joint)
    if name == "cancel" and t == F(1, 2):
        assert not cross and not np.array_equal(eq19, joint)
    if name == "copy":
        assert np.array_equal(avg, joint) and np.array_equal(s1, sj)
    row = dict(
        case=name,
        t=t,
        cross_given_V_x=r[0, 1],
        cross_given_x=cross,
        base=fmt(b),
        first=fmt(u),
        second=fmt(v),
        joint=fmt(joint),
        joint_cov=fmt(sj),
        sum_deltas=fmt(total),
        average=fmt(avg),
        precision_mix=fmt(eq19),
        pooled_cov=fmt(pooled),
    )
    if len(x) > 1:
        return row
    p, q = 1 / r[0, 0], 1 / r[1, 1]
    w1, w2 = weights(t, 1 / prior[0, 0], p, q)
    weighted = b + w1 * (u - b) + w2 * (v - b)
    assert np.array_equal(weighted, eq19)
    assert j0[0, 0] == t * t / prior[0, 0] + (1 - t) ** 2
    assert j1[0, 0] == j0[0, 0] + t * t * p and j2[0, 0] == j0[0, 0] + t * t * q
    if t and name == "repeat":
        assert not np.array_equal(avg, joint) and not np.array_equal(total, joint)
    if t and name == "nonunit":
        a, d = weights(t, 1, p, q)
        assert not np.array_equal(b + a * (u - b) + d * (v - b), joint)
    # Ideal clean posterior means as raw heads. Separate d from the physical RF time.
    d = max(t, FLOOR)
    raw = [x - t * m for m, _ in post]
    fb, fu, fv, fj = [(x - y) / d for y in raw]
    if not r[0, 1]:
        assert np.array_equal(fb + w1 * (fu - fb) + w2 * (fv - fb), fj)
    assert np.array_equal(fj, t / d * joint)
    if name == "note" and 0 < t < FLOOR:
        a, e = weights(d, 1, p, q)
        assert not np.array_equal(fb + a * (fu - fb) + e * (fv - fb), fj)
        assert not np.array_equal(raw[-1], x - t * fj)
    if t >= FLOOR:
        assert np.array_equal(raw[-1], x - t * fj)
    row.update(
        w1=w1,
        w2=w2,
        base_gain=1 - w1 - w2,
        weighted=weighted[0],
        raw_joint=raw[-1][0],
        returned_if_raw_clean=fj[0],
        implied_clean=(x - t * fj)[0],
    )
    return row


def singular():
    for t in TIMES:
        args = tuple(map(arr, ([[1]], [[1], [1]], [[0, 0], [0, 0]], [".3"])))
        post, _ = oracle(t, *args, arr([".3", ".3"]))
        assert np.array_equal(post[1][0], post[3][0])
        assert post[3][1][0, 0] == (0 if t else 1)
        for setup in (args, CASES["copy"][:-1]):
            try:
                oracle(t, *setup, arr([".3", ".4"]))
            except ValueError as err:
                assert str(err) == "outside joint support"
            else:
                raise AssertionError("impossible reports accepted")


def rows():
    for name in CASES:
        for t in TIMES:
            yield check(name, t)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the exact checks")
    singular()
    records = rows()
    first = next(records)
    writer = csv.DictWriter(sys.stdout, fieldnames=first.keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(records)
