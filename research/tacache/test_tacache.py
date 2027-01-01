import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, numpy as np
from trajectory import schedule, indicators, advance, Trace


def test_projection_and_positive_delta():
    k, d = indicators(np.array([[[1.0, 0]], [[0.75, 0.125]]]), [1.0, 0.75])
    assert k.item() == -1 and d.item() == 0.125
    v = torch.tensor([1.0, 0.0, 0.0, 2.0]).view(2, 2, 1, 1)
    p = torch.ones_like(v)
    assert torch.equal(advance(v, p, 2.0, 0.5).flatten(), torch.tensor([2.0, 0.5, 1.0, 4.0]))
    assert torch.equal(advance(v, v, 2.0, 0.5), 2 * v)


def test_ssc():
    assert schedule([0] * 39, [0] * 39) == [0, 1, 2, 14, 26, 38, 39]
    assert schedule([-0.03] * 39, [0] * 39) == list(range(40))
    assert schedule([0] * 39, [0.26] * 39) == list(range(40))


def test_history():
    class Toy:
        guided, self_cond, device = True, False, "cpu"

        def call(self, x, t, *args):
            return torch.tensor([t, 1.0]).view(1, 2, 1, 1)

    a = [0, 1, 2, 4, 6, 7]
    w = Trace(Toy(), 8, dict(anchors=a, kdt=[0.0] * 7, d=[0.1] * 7), "ta")
    vals = [w.call(None, t, None, 4, None).flatten() for t in w.times]
    assert w.calls == a and not torch.equal(vals[2], vals[3])
    assert abs(torch.dot(vals[3] - vals[2], vals[2]).item()) < 1e-6
    assert torch.allclose(vals[5], torch.tensor([0.4, 1.05]), atol=1e-5)


def test_recorded_schedule_and_results():
    import json
    import tacache_pilot as pilot
    from tacache_results import report, HERE

    assert len(set(pilot.CALIBRATION)) == 32 and len(set(pilot.PROMPTS)) == 16
    assert set(pilot.CALIBRATION).isdisjoint(pilot.PROMPTS)
    with np.load(HERE / "indicators.npz") as raw:
        table = pilot.make_table(raw["k"], raw["d"])
    saved = json.loads((HERE / "table.json").read_text())
    assert saved["anchors"] == table["anchors"] == [0, 1, 2, 9, 10, 11, 18, 30, 37, 38, 39]
    for key in ("kdt", "d", "times"):
        np.testing.assert_allclose(saved[key], table[key])
    report(HERE)


def test_dense_recovery_and_calls():
    import tacache_pilot as pilot
    from tacache_results import metrics

    class Toy:
        guided, self_cond, device = True, False, "cpu"

        def call(self, x, t, *args):
            return torch.ones_like(x)

    model = Toy()
    rec = pilot.Recorder(model)
    out = pilot.G.sample(rec, (), (), 40, 4.0, 42)
    k, d = pilot.recover(rec.initial.numpy(), torch.stack(rec.endpoints).numpy(), out.numpy())
    assert k.shape == d.shape == (39, 1)
    assert np.max(abs(k)) < 0.001 and np.max(abs(d)) < 0.001
    table = pilot.make_table(np.zeros((39, 64)), np.zeros((39, 64)))
    for arm in pilot.ARMS:
        count = len(table["anchors"])
        steps = count if arm == "short" else 40
        trace = Trace(model, steps, table, arm)
        y = pilot.G.sample(trace, (), (), steps, 4.0, 42)
        assert trace.i == steps and len(trace.calls) == (40 if arm == "full" else count)
        torch.testing.assert_close(trace.initial, rec.initial)
        torch.testing.assert_close(y, out)
    image = np.array([[[0, 0, 0, 255], [0, 0, 0, 0]]], dtype=np.uint8)
    base = np.array([[[255, 0, 0, 255], [255, 255, 255, 255]]], dtype=np.uint8)
    m = metrics(np.array([0.0, 2.0]), image, np.zeros(2), base)
    assert (m["alpha_xor"], m["isolated"], m["common"], m["rgb_mae"], m["mse"]) == (1, 1, 1, 85.0, 2.0)
