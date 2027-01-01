"""research/functional-atlas on the CPU: the measures give known answers, and the whole pipeline runs with a tiny model.
No downloads, no GPU.

    python -m pytest research/functional-atlas/test_functional_atlas.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model import SolsticeGenerator  # noqa: E402

NAMES = ("atlas", "capture", "report", "stack")


@pytest.fixture
def code(monkeypatch):
    """The page's modules. Their names are only importable during these tests."""
    for name in NAMES:
        sys.modules.pop(name, None)
    monkeypatch.syspath_prepend(str(ROOT / "research/functional-atlas"))
    import atlas
    import capture
    import report
    import stack
    yield dict(atlas=atlas, capture=capture, report=report, stack=stack)
    for name in NAMES:
        sys.modules.pop(name, None)


def test_lists(code):
    loras = code["atlas"].read_loras()
    assert len(loras) == len({e["id"] for e in loras}) == 59
    assert all(len(e[k]) == 40 for e in loras for k in ("revision", "earlier") if k in e) and all(e["trigger"] for e in loras)
    assert len((code["atlas"].HERE / "subjects.txt").read_text().splitlines()) == 44


def test_measures(code):
    A = code["atlas"]
    g = torch.Generator().manual_seed(0)
    d, r = torch.randn(6, 4, 32, 32, generator=g), torch.randn(6, 4, 32, 32, generator=g)
    left = A.perp(r + 3 * d, d)
    assert torch.allclose(left, A.perp(r, d), atol=1e-4) and (left * d).sum((1, 2, 3)).abs().max() < 1e-2
    k = A.likeness(torch.stack([A.unit(r), A.unit(2 * r), A.unit(-r)]))
    assert np.allclose(k, [[1, 1, -1], [1, 1, -1], [-1, -1, 1]], atol=2e-3)
    a, b = ({"x": (torch.randn(9, 2, generator=g), torch.randn(2, 7, generator=g))} for _ in range(2))
    full = [(m["x"][0] @ m["x"][1]).flatten() for m in (a, b)]
    assert A.weight_likeness([a, b])[0, 1] == pytest.approx(torch.nn.functional.cosine_similarity(*full, dim=0).item(), abs=1e-5)


def test_mantel_finds_a_link_and_only_a_real_one(code):
    A, rng = code["atlas"], np.random.default_rng(1)
    def matrix(points):
        return -((points[:, None] - points[None]) ** 2).sum(-1)
    points, groups = rng.normal(size=(20, 3)), np.repeat(["a", "b"], 10)
    near = matrix(points + 0.2 * rng.normal(size=points.shape))
    r, p = A.mantel(near, matrix(points), None, 199)
    assert r > 0.8 and p == pytest.approx(1 / 200)
    assert A.mantel(matrix(rng.normal(size=(20, 3))), matrix(points), None, 199)[1] > 0.05
    shift = np.where(groups == "a", 0, 9)[:, None]   # alike only because of the group
    x, y = matrix(rng.normal(size=(20, 3)) + shift), matrix(points + shift)
    assert A.mantel(x, y, None, 199)[0] > 0.5 and abs(A.mantel(x, y, groups, 199)[0]) < 0.25
    assert A.explained_by_groups(y, groups) > 0.5


def test_ranks(code):
    A = code["atlas"]
    assert A.ranks([3, 1, 2, 2]).tolist() == [3, 0, 1.5, 1.5]
    assert A.spearman([1, 2, 3, 9], [2, 4, 5, 6])[0] == pytest.approx(1) and A.spearman([1, 2, 3], [3, 2, 1])[0] == pytest.approx(-1)
    assert A.spearman(range(12), range(12), 199)[1] < 0.02


def test_shares(code):
    a, b = torch.randn(2, 50, generator=torch.Generator().manual_seed(0))
    assert code["stack"].shares(0.3 * a + 0.9 * b, a, b) == pytest.approx([0.3, 0.9], abs=1e-5)


def tiny():
    torch.manual_seed(0)
    m = SolsticeGenerator(text_dim=8, pool_dim=8, cond_dim=16, outer_blocks=1, core_blocks=1, outer_dim=16, core_dim=16,
                          outer_heads=2, core_heads=2, outer_hidden=16, core_hidden=16, stem=8, pred="x0", self_cond=True).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return m


class Encoder:
    def __init__(self, *_):
        pass

    def encode_many(self, prompts):
        def rows(names):
            g = [torch.Generator().manual_seed(sum(map(ord, n))) for n in names]
            return (torch.stack([torch.randn(4, 8, generator=x) for x in g]), torch.ones(len(names), 4, dtype=torch.bool),
                    torch.stack([torch.randn(8, generator=x) for x in g]))
        return rows(prompts), rows([""])


def test_pipeline(code, tmp_path, monkeypatch, capsys):
    from safetensors.torch import save_file
    A, C = code["atlas"], code["capture"]
    names = [n for n, m in tiny().named_modules() if isinstance(m, torch.nn.Linear)][:6]
    sizes = dict(tiny().named_modules())

    def fetch(entry, revision=None):
        path = tmp_path / f"{entry['id']}{'-old' if revision else ''}.safetensors"
        if not path.exists():   # the earlier version: the same LoRA, slightly moved
            g, h = (torch.Generator().manual_seed(len(entry["repo"]) * 100 + s) for s in (0, 1))
            old = 0.05 if revision else 0
            tensors = {f"{n}.{k}": torch.randn(s, generator=g) + old * torch.randn(s, generator=h) for n in names
                       for k, s in (("A", (2, sizes[n].in_features)), ("B", (sizes[n].out_features, 2)))}
            save_file(tensors, str(path), {"rank": "2", "alpha": "0.2"})
        return str(path)

    class Backend(C.Backend):
        guided, self_cond, sc_input = False, True, True

        def __init__(self, device):
            self.device, self.model = torch.device("cpu"), tiny()
            self.clean = {k: v.clone() for k, v in self.model.state_dict().items()}

        def call(self, x, t, condition, guidance, sc=None):
            tokens, mask, pool = condition
            return self._forward(x, torch.full((len(x),), t), pool, tokens, mask, None, torch.zeros_like(x) if sc is None else sc)

    monkeypatch.setattr(A, "fetch", fetch)
    monkeypatch.setattr(C, "Backend", Backend)
    monkeypatch.setattr(C.G, "TextEncoder", Encoder)
    chosen = ["gold", "gift-wrapped", "tarot", "city", "desert-landscape"]
    C.main(["--out", str(tmp_path), "--loras", *chosen, "--subjects", "2", "--seeds", "1", "--device", "cpu"])
    d = np.load(tmp_path / "atlas.npz")
    assert sorted(d["ids"]) == sorted(chosen) and np.allclose(np.diag(d["F"]), 1, atol=5e-3) and np.allclose(np.diag(d["W"]), 1)
    off = ~np.eye(5, dtype=bool)
    assert np.allclose(d["F"], d["F"].T) and d["F"][off].max() < 0.99
    assert (d["versions"][:, 1] > 0.9).all() and (d["versions"][:, 3] == 0).all()   # each earlier version is its LoRA's nearest
    code["report"].main([str(tmp_path), "--permutations", "19"])
    code["stack"].main([str(tmp_path), "--pairs", "gold/city", "--device", "cpu"])
    row = json.loads((tmp_path / "stack.json").read_text())[0]
    assert row["first"] == "gold" and np.isfinite([row["kept_first"], row["kept_second"]]).all()
    assert "trigger words" in capsys.readouterr().out
