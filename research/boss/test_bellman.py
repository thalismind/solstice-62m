import itertools
import numpy as np
from bellman import edge_costs, shortest_path


def test_signed_intervals():
    # x: 1 -> .5 -> -.5; v: 1, 2. Direct jump from 1 gives 0.
    e = edge_costs([1, 0.5, 0], np.ones((2, 1)), np.array([[[0], [0]], [[-0.5], [-0.5]]]), np.full((2, 1), -0.5))
    assert e[0, 1] == e[1, 2] == 0 and e[0, 2] == 0.25
    assert shortest_path(e, 2) == ([0, 1, 2], 0)


def test_optimum_and_ties():
    for e in (np.random.default_rng(40).random((9, 9)), np.zeros((9, 9))):
        for n in range(1, 9):
            candidates = [[0, *p, 8] for p in itertools.combinations(range(1, 8), n - 1)]
            expected, best = min((sum(e[i, j] for i, j in zip(p, p[1:])), p) for p in candidates)
            path, cost = shortest_path(e, n)
            assert path == best and np.isclose(cost, expected)
