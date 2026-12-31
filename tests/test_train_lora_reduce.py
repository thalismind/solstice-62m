"""train_lora.py reduce (SVD rank reduction with activation-weighted error) on the CPU with a toy Solstice model:
exact reconstruction at full rank, error falling with rank, the rank floor, uniform and per-layer files loading
through generate.merge_lora and the unmerged-adapter path (scan / sheet / leak), and the rsLoRA scale kept. No
downloads, no GPU.

    python -m pytest tests/test_train_lora_reduce.py -q
"""
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402
import solstice_metadata as SM  # noqa: E402
import train_lora as T  # noqa: E402
from test_train_lora_slider import FakeTexts, sprite_folder, toy_inputs, toy_model  # noqa: E402


def toy_lora(path, rank=16, alpha=4.0, rslora=True, seed=0):
    """A random LoRA file for the toy model, in train_lora.py's format (rsLoRA: alpha * sqrt(rank) stored)."""
    model = toy_model()
    ad = T.add_adapters(model, rank, alpha * math.sqrt(rank) if rslora else alpha, "all", "attn+mlp")
    g = torch.Generator().manual_seed(seed)
    state = {}
    for n, m in ad.items():
        # decaying spectrum, so low ranks keep most of the delta
        d = torch.logspace(0, -2, rank)
        state[f"{n}.A"] = torch.randn(rank, m.A.shape[1], generator=g) * d[:, None]
        state[f"{n}.B"] = torch.randn(m.B.shape[0], rank, generator=g) * 0.05
    meta = {"rank": str(rank), "alpha": str(alpha * math.sqrt(rank) if rslora else alpha), "blocks": "all",
            "layers": "attn+mlp"}
    if rslora:
        meta.update(rslora="true", rslora_alpha=f"{alpha:g}")
    save_file(state, str(path), meta)
    return state, meta


def deltas(path):
    with safe_open(str(path), framework="pt") as f:
        m = f.metadata()
        scale = float(m["alpha"]) / float(m["rank"])
        names = sorted({k.rsplit(".", 1)[0] for k in f.keys()})
        return {n: scale * f.get_tensor(f"{n}.B").double() @ f.get_tensor(f"{n}.A").double() for n in names}


def random_covs(factors, seed=1):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for n, (u, s, v) in factors.items():
        x = torch.randn(200, v.shape[0], generator=g, dtype=torch.float64)
        out[n] = x.T @ x
    return out


def test_full_rank_reconstructs(tmp_path):
    toy_lora(tmp_path / "l.safetensors")
    meta, f = T.lora_factors(tmp_path / "l.safetensors")
    want = deltas(tmp_path / "l.safetensors")
    for n, (u, s, v) in f.items():
        torch.testing.assert_close(u @ torch.diag(s) @ v.T, want[n], rtol=1e-9, atol=1e-12)
    full = {n: len(s) for n, (_, s, _) in f.items()}
    state = T.reduced_state(f, full)
    for n in f:
        torch.testing.assert_close(state[f"{n}.B"].double() @ state[f"{n}.A"].double(), want[n], rtol=1e-5, atol=1e-7)


def test_error_monotonic_in_rank(tmp_path):
    toy_lora(tmp_path / "l.safetensors")
    _, f = T.lora_factors(tmp_path / "l.safetensors")
    covs = random_covs(f)
    w = T.act_weights(f, covs)
    for n, (u, s, v) in f.items():
        errs = [T.act_error(w[n], k) for k in range(0, len(s) + 1)]
        assert errs[0] == pytest.approx(1.0) and errs[-1] == pytest.approx(0.0, abs=1e-12)
        assert all(a >= b - 1e-12 for a, b in zip(errs, errs[1:]))
        # the closed form equals the measured output error of a rank-k cut on the same inputs
        k = 3
        x = torch.linalg.cholesky(covs[n]).T                   # X with X^T X = C
        dw = u @ torch.diag(s) @ v.T
        dk = u[:, :k] @ torch.diag(s[:k]) @ v[:, :k].T
        meas = torch.linalg.norm((dw - dk) @ x.T) / torch.linalg.norm(dw @ x.T)
        assert T.act_error(w[n], k) == pytest.approx(float(meas), rel=1e-6)
    pooled = [T.pooled_error(w, {n: min(k, len(v)) for n, v in w.items()}) for k in (1, 2, 4, 8, 16)]
    assert all(a >= b for a, b in zip(pooled, pooled[1:]))


def test_rank_floor_and_cap(tmp_path):
    toy_lora(tmp_path / "l.safetensors")
    _, f = T.lora_factors(tmp_path / "l.safetensors")
    w = T.act_weights(f, random_covs(f))
    lim = {n: len(v) for n, v in w.items()}
    for per_layer in (False, True):
        r = T.choose_ranks(w, 16, target=0.99, per_layer=per_layer, floor=4)
        assert all(k == min(4, lim[n]) for n, k in r.items())          # easy target: everything at the floor
        r = T.choose_ranks(w, 16, target=1e-9, per_layer=per_layer, floor=4, cap=8)
        assert all(k == min(8, lim[n]) for n, k in r.items())          # impossible target: capped
    assert set(T.choose_ranks(w, 16, rank=2, floor=4).values()) <= {4} | {v for v in lim.values() if v < 4}
    r = T.choose_ranks(w, 16, target=0.2, per_layer=True, floor=4)
    assert all(T.act_error(w[n], k) <= 0.2 or k == lim[n] for n, k in r.items())
    assert all(k >= min(4, lim[n]) for n, k in r.items())


@pytest.mark.parametrize("rslora", [True, False])
@pytest.mark.parametrize("per_layer", [False, True])
def test_reduced_files_load_everywhere(tmp_path, monkeypatch, rslora, per_layer):
    src = tmp_path / "l.safetensors"
    _, meta = toy_lora(src, rslora=rslora)
    _, f = T.lora_factors(src)
    w = T.act_weights(f, random_covs(f))
    ranks = T.choose_ranks(w, 16, target=0.15, per_layer=per_layer, floor=4) if per_layer else \
        T.choose_ranks(w, 16, rank=6)
    out = tmp_path / "r.safetensors"
    SM.save_safetensors(T.reduced_state(f, ranks), out, T.reduced_meta(meta, ranks, {"layout": "x"}))
    with safe_open(str(out), framework="pt") as fh:
        m = fh.metadata()
    assert m["rank"] == m["alpha"] == str(max(ranks.values())) and "rslora" not in m
    assert m["reduced_from_alpha"] == meta["alpha"] and m["reduced_from_rslora"] == meta.get("rslora", "false")
    assert ("rank_pattern" in m) == (len(set(ranks.values())) > 1)
    if "rank_pattern" in m:
        assert json.loads(m["rank_pattern"]) == ranks
    # expected: the source delta truncated per layer
    want = {n: u[:, :ranks[n]] @ torch.diag(s[:ranks[n]]) @ v[:, :ranks[n]].T for n, (u, s, v) in f.items()}
    got = deltas(out)
    for n in want:
        torch.testing.assert_close(got[n], want[n], rtol=1e-5, atol=1e-7)
    inp = toy_inputs()
    with torch.no_grad():
        ref = toy_model()
        mods = dict(ref.named_modules())
        for n, d in want.items():
            mods[n].weight += d.float()
        expect = ref(*inp[:5], sc=inp[5])
        merged = toy_model()                                       # generate.py --lora
        G.merge_lora(merged, out)
        torch.testing.assert_close(merged(*inp[:5], sc=inp[5]), expect, rtol=1e-4, atol=1e-5)
        monkeypatch.setattr(T, "load_teacher", lambda device, lora=None, strength=1.0: toy_model().to(device))
        model, set_strength = T.teacher_with_adapters("cpu", out)  # scan / sheet / leak
        torch.testing.assert_close(model(*inp[:5], sc=inp[5]), expect, rtol=1e-4, atol=1e-5)


def test_rslora_scale_preserved(tmp_path):
    """A full-rank reduction of an rsLoRA file merges to the same weights as the file itself."""
    src = tmp_path / "l.safetensors"
    _, meta = toy_lora(src, rank=16, alpha=4.0, rslora=True)
    _, f = T.lora_factors(src)
    full = {n: len(s) for n, (_, s, _) in f.items()}
    out = tmp_path / "r.safetensors"
    SM.save_safetensors(T.reduced_state(f, full), out, T.reduced_meta(meta, full, {}))
    a, b = toy_model(), toy_model()
    G.merge_lora(a, src)
    G.merge_lora(b, out)
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        torch.testing.assert_close(pa, pb, rtol=1e-5, atol=1e-6)


def test_reduce_command(tmp_path, monkeypatch, capsys):
    """reduce end to end: activation capture on a sprite folder, report, uniform and per-layer files."""
    sprite_folder(tmp_path / "data", 8, 1.0)
    src = tmp_path / "l.safetensors"
    toy_lora(src)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    common = ["--lora", str(src), "--data", str(tmp_path / "data"), "--n", "4", "--t", "0.5", "--device", "cpu",
              "--model", "r80-1202"]
    rep = T.main(["reduce", *common, "--report", "--report-json", str(tmp_path / "rep.json")])
    assert "pooled (all layers)" in capsys.readouterr().out
    assert not (tmp_path / "out.safetensors").exists()
    assert json.loads((tmp_path / "rep.json").read_text())["rank"] == 16
    assert rep["strength"] > 0 and all(L["strength"] > 0 for L in rep["layers"].values())
    errs = [rep["pooled_error"][r] for r in sorted(rep["pooled_error"])]
    assert all(a >= b for a, b in zip(errs, errs[1:]))
    T.main(["reduce", *common, "--rank", "8", "--out", str(tmp_path / "u.safetensors")])
    T.main(["reduce", *common, "--per-layer", "--target", "0.1", "--out", str(tmp_path / "p.safetensors")])
    u, p = load_file(str(tmp_path / "u.safetensors")), load_file(str(tmp_path / "p.safetensors"))
    assert {t.shape[0] for k, t in u.items() if k.endswith(".A")} <= {8} | {t.shape[0] for t in u.values()}
    assert all(t.shape[0] >= 4 or t.shape[0] == t.shape[1] for k, t in p.items() if k.endswith(".A"))


def test_reduce_ladder(tmp_path, monkeypatch):
    """Several --rank values in one run: one file each, {} in --out replaced by the rank."""
    sprite_folder(tmp_path / "data", 8, 1.0)
    src = tmp_path / "l.safetensors"
    toy_lora(src)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    common = ["--lora", str(src), "--data", str(tmp_path / "data"), "--n", "4", "--t", "0.5", "--device", "cpu",
              "--model", "r80-1202"]
    with pytest.raises(SystemExit, match=r"put \{\} in --out"):
        T.main(["reduce", *common, "--rank", "4", "8", "--out", str(tmp_path / "x.safetensors")])
    rep = T.main(["reduce", *common, "--rank", "4", "8", "--out", str(tmp_path / "r{}.safetensors")])
    for r in (4, 8):
        with safe_open(str(tmp_path / f"r{r}.safetensors"), framework="pt") as f:
            assert f.metadata()["rank"] == str(r)
    assert [w["max_rank"] for w in rep["written"]] == [4, 8]
    errs = [w["pooled_error"] for w in rep["written"]]
    assert errs[0] >= errs[1]
