import numpy as np
from feasibility import crossover, reward


def test_equations_three_four():
    v = np.ones((10, 2, 4))
    v[:, 1, :] = 2.0 ** np.arange(10)[:, None]
    variation, r = reward(v)
    assert variation.tolist() == [0.0, 1.0] and r.tolist() == [0.5, 0.0]
    assert not reward(np.ones((20, 1, 1)))[1].any()


def test_lookup_cannot_peek():
    x = np.zeros((4, 16, 3))
    x[:2, :8, 2] = 1
    x[:2, 8:, 0] = 1
    x[2:] = x[:2, :, ::-1]
    s = crossover(x)
    assert s["sign_reversed"] == 16 and s["balanced_replayed"] == s["lookup_replayed"] == 0
    assert s["fit_best_fixed_replayed"] == 0.5 and s["balanced_indices"] == [2] * 8 + [0] * 8
