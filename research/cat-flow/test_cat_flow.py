import torch
from cat_ot import interval, matched_grid, solve


def test_algorithm_1():
    assert interval(1, 4, None) == 0.01 and interval(0.1, 4, 0) == 0.1
    assert interval(0.8, 4, 20) == 0.2 and interval(0.4, 8, 1000) == 0.01
    assert interval(0.003, 4, 500) == 0.003
    assert matched_grid([1, 0.99, 0]) is None
    assert matched_grid([1, 0.99, 0.74, 0.2, 0]) == [1, 0.875, 0.75, 0.375, 0]


def test_independence_and_cfg():
    class Field:
        def call(self, x, t, c, g, prior):
            return (t * c[0])[:, None, None, None].expand_as(x).clone()

    x = torch.zeros(2, 1, 1, 1)
    c = (torch.tensor([0.0, 10.0]),)
    u = (torch.tensor([10.0]),)
    y, trace = solve(Field(), (c, u), x, scale=4)
    assert trace["times"][0] == [1, 0.99, 0] and trace["counts"][0] == [2, 0]
    assert trace["counts"][1] == [4, 2]
    assert abs(trace["acceleration"][1][1] - 10) < 0.001
    assert abs(trace["acceleration"][1][2] - 10) < 0.001
    solo, _ = solve(Field(), ((c[0][1:],), u), x[1:], scale=4)
    assert torch.equal(y[1:], solo)
    grids = list(map(matched_grid, trace["times"]))
    _, control = solve(Field(), (c, u), x, grids=grids)
    assert control["counts"] == [[0, 0], [4, 2]]


def test_regular_times_and_reference():
    from draw_cat_flow import Regular, draw_pack

    class Toy(Regular):
        def __init__(self):
            self.device = torch.device("cpu")
            self.engine = None
            self.guided = self.cuda_graph = False
            self.self_cond = True

        def _forward(self, x, tt, pool, tokens, mask, w, sc):
            assert tt.shape == (len(x),) and w is None
            return (pool * tt)[:, None, None, None].expand_as(x).clone()

    cond = (torch.arange(8.0),) * 3
    _, trace = draw_pack(Toy(), (cond, tuple(t[:1] for t in cond)), 21, [4])
    assert len(trace["heun"]) == 103
    assert trace["cat4"]["times"][0] == [1, 0.99, 0]
    assert trace["cat4"]["times"][1] != trace["cat4"]["times"][2]
    assert trace["grid4"]["counts"][1:] == trace["cat4"]["counts"][1:]
