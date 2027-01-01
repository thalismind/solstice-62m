import json
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch
from refresh import choose, refresh, K, STEPS, Sites
from refresh_report import PAGE, check_schedule, metrics, summarize


def test_choose_causal_boundary_and_rotation():
    a = -torch.ones(2, 32, 32)
    a[1, 8:22, 10:15] = 1
    idx, marks = choose(a, 2, True)
    plain, _ = choose(a, 2, False)
    assert torch.equal(idx[0], plain[0]) and torch.equal(plain[0], plain[1])
    assert marks[1].any() and not marks[0].any()
    assert marks.gather(1, idx).sum() == marks.sum() > marks.gather(1, plain).sum()
    assert not torch.equal(plain.sort().values, choose(a, 4, False)[0].sort().values)
    a[:, ::2] = 1
    assert (choose(a, 2, True)[1].sum(1) > K).all()


def test_refresh_work_and_batch_offsets():
    x = torch.arange(2 * 256 * 3).view(2, 256, 3)
    old = -torch.ones_like(x)
    idx = torch.tensor([0, 1, 257, 511])
    seen = []
    y = refresh(lambda a: seen.append(a.shape) or a + 1, x, idx, old.clone())
    target = old.flatten(0, 1).clone()
    target[idx] = x.flatten(0, 1)[idx] + 1
    assert seen == [(4, 3)] and torch.equal(y.flatten(0, 1), target)


def test_whole_batch_overflow_and_matched_fallback():
    # Empty block lists suffice to exercise the actual selector and graph switch on CPU.
    backend = SimpleNamespace(
        guided=True,
        self_cond=False,
        cuda_graph=True,
        graphs={},
        device="cpu",
        model=SimpleNamespace(outer_encoder=[], outer_decoder=[]),
        _forward=None,
    )
    sites = Sites(backend, 2)
    alpha = -torch.ones(2, 32, 32)
    alpha[1, ::2] = 1
    _, _, overflow = sites.select(alpha, 2, True)
    assert overflow and sites.role == "full"
    sites.select(torch.zeros_like(alpha), 2, False, overflow)
    assert sites.role == "full"
    ids, _, _ = sites.select(alpha, 4, False, False)
    assert sites.role == "sparse" and torch.equal(sites.idx.reshape(2, K), ids + torch.tensor([[0], [256]]))


def test_exact_edge_and_shared_foreground():
    ref = np.zeros((4, 32, 32), dtype=np.float32)
    x = ref.copy()
    ref[3, 0, 0] = 1
    assert metrics(x, ref)["mae"] is None
    x[3, 0, :2] = 1
    x[:3, 0, 1] = 1
    scores = metrics(x, ref)
    assert scores["xor"] == 1 and scores["mae"] == 0 and scores["f1"] == 2 / 3
    assert scores["mse"] == 4 / 4096


def test_recorded_profile_and_pairs():
    def read(name):
        return json.loads((PAGE / name).read_text())

    data, profile = read("manifest.json"), read("profile.json")
    check_schedule(data, profile)
    assert list(STEPS) == data["steps"] and K == data["k"]
    small = profile["ms"]["1"]["mlp"]
    assert median(small["dense"]["graph"]) < median(small["sparse"]["graph"])
    cases = read("cases.json")
    prompts = read("prompts.json")
    assert len(set(prompts)) == 16 and len(cases) == 160
    for seed in range(210, 215):
        for arm in ("plain", "protect"):
            assert [r["prompt"] for r in cases if r["seed"] == seed and r["arm"] == arm] == prompts
    assert all(r["hits"] == r["marked"] for r in cases if r["arm"] == "protect")
    assert summarize(cases, data["rows"]) == read("summary.json")
