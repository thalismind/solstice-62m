"""Local CPU regression tests. CUDA cases run automatically when available."""

import json
import sys
from safetensors import safe_open
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_train_lora_pairs import pairs_jsonl
from test_train_lora_slider import FakeTexts, sprite_folder, toy_inputs, toy_model

import train_lora as T
from bench_lora_fast import MODES, reference, rel, vector


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def build(device="cpu", compensate=False, scale=1.0, blocks="all+pix"):
    m = toy_model(seed=825).requires_grad_(False)
    ad = T.add_adapters(m, 4, 4 * scale, blocks, "attn+mlp", init_b=0.3, compensate=compensate, seed=150)
    with torch.no_grad():
        for branch in ad.values():
            branch.B.add_(0.025)
    return m.to(device), [p for l in ad.values() for p in (l.A, l.B)]


def trial(mode, device="cpu", bf16=False, compensate=False, scale=1.0, signed=False, blocks="all+pix"):
    cast, prompt, sparse = MODES[mode]
    m, params = build(device, compensate, scale, blocks)
    if cast:
        assert bf16 and T.precast_frozen(m) > 0
    inp = [x.to(device) for x in toy_inputs(4)[:5]]
    inp[-1][1].zero_()
    use = torch.tensor([1, 0, 1, 0], device=device, dtype=torch.bool)
    signs = inp[0].new_tensor([1.0, 1.0, -1.0, -1.0]) if signed else None
    T.set_sign(m, signs)
    amp = {"device_type": device, "enabled": bf16, "dtype": torch.bfloat16}
    if mode == "base":
        v = reference(m, inp, amp, use)
    else:
        v = T.lora_prediction(m, *inp, amp, fast_prompt=prompt, sparse_sc=sparse, use_sc=use, sign=signs)
    assert all(b.sign is signs for b in m.modules() if isinstance(b, T.LoRALinear))
    loss = (T.loss_weights(inp[0]) * (v.float() - inp[0]).square()).mean()
    loss.backward()
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
    grad = vector(p.grad for p in params)
    assert grad.norm() > 0
    return v.detach(), loss.detach(), grad


@pytest.mark.parametrize("mode", ["prompt", "sparse", "both"])
@pytest.mark.parametrize(
    "compensate,scale,signed,blocks",
    [(False, 1.0, False, "all+pix"), (True, 1.0, True, "all"), (True, 0.375, False, "core")],
)
def test_forward_loss_and_backward(mode, compensate, scale, signed, blocks):
    kw = {"compensate": compensate, "scale": scale, "signed": signed, "blocks": blocks}
    for ref, fast in zip(trial("base", **kw), trial(mode, **kw)):
        if MODES[mode][-1]:
            assert rel(fast, ref) < 3e-5
        else:
            assert torch.equal(ref, fast)


@pytest.mark.parametrize("mode", ["cast", "prompt", "sparse", "dense", "all"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                reason="requires CUDA BF16",
            ),
        ),
    ],
)
def test_autocast(mode, device):
    v, l, g = trial("base", device, True)
    vf, lf, gf = trial(mode, device, True)
    if mode in ("cast", "dense", "prompt") and device == "cpu":
        assert torch.equal(vf, v) and torch.equal(lf, l) and torch.equal(gf, g)
    assert rel(vf, v) < 0.015 and rel(lf, l) < 0.01 and rel(gf, g) < 0.05
    assert torch.nn.functional.cosine_similarity(gf, g, dim=0) > 0.999


@pytest.mark.parametrize(
    "active,refs,expected",
    [
        ("0000", "0000", [4]),
        ("1111", "1111", [4]),
        ("1111", "0000", [4, 4]),
        ("1011", "1001", [1, 4]),
        ("1100", "0000", [2, 4]),
    ],
)
def test_sc_rows_and_reference_precedence(active, refs, expected):
    m, _ = build()
    x, t, pool, tok, mask, ref = toy_inputs(4)
    amp = {"device_type": "cpu", "enabled": False}
    bits = lambda s: torch.tensor([b == "1" for b in s])
    kw = {"use_sc": bits(active), "use_ref": bits(refs), "ref_x0": ref}
    args = (m, x, t, pool, tok, mask, amp)
    saved = []
    h = m.register_forward_pre_hook(lambda mod, a, k: saved.append(k["sc"].clone()), with_kwargs=True)
    baseline = T.lora_prediction(*args, **kw)
    dense = saved[-1]
    saved.clear()
    pred = T.lora_prediction(*args, fast_prompt=True, sparse_sc=True, **kw)
    h.remove()
    assert [len(z) for z in saved] == expected
    assert torch.equal(saved[-1][bits(refs)], ref[bits(refs)])
    assert rel(saved[-1], dense) < 3e-5 and rel(pred, baseline) < 3e-5


def test_tied_kv_visit_counts_and_rng():
    m, _ = build()
    inp = toy_inputs(4)[:5]
    amp = {"device_type": "cpu", "enabled": False}
    for prompt, sparse, expected in [(False, False, 4), (True, False, 2), (True, True, 2)]:
        seen = []
        k = m.bottleneck[0].cross_attn.k
        h = k.register_forward_hook(lambda mod, a, v, seen=seen: seen.append(torch.is_grad_enabled()))
        torch.manual_seed(252)
        state = torch.get_rng_state()
        out = T.lora_prediction(m, *inp, amp, fast_prompt=prompt, sparse_sc=sparse)
        out.mean().backward()
        h.remove()
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        torch.rand(4)
        assert torch.equal(after, torch.get_rng_state())
        assert len(seen) == expected and sum(seen) == 2


@pytest.mark.parametrize("kind", ["plain", "slider", "pairs"])
def test_cli_checkpoint_and_rng(kind, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher", lambda device: toy_model().requires_grad_(False))
    data = tmp_path / "train"
    extra = []
    if kind == "pairs":
        pairs_jsonl(data, 10)
    else:
        sprite_folder(data, 10, 1.0)
        if kind == "slider":
            sprite_folder(tmp_path / "minus", 10, 0.7)
            extra = ["--neg-dir", str(tmp_path / "minus")]
    runs, curves = [], []
    modes = [
        ("base", []),
        ("dense", ["--fast-prompt"]),
        ("all", ["--fast-prompt", "--sparse-sc"]),
    ]
    if kind == "plain":
        modes.append(("prefetch", ["--fast-prompt", "--sparse-sc", "--trim-prompt", "--prefetch-sc"]))
    for mode, flags in modes:
        out = tmp_path / mode
        T.main(
            [
                "train",
                "--data",
                str(data),
                "--out",
                str(out),
                "--steps",
                "6",
                "--batch",
                "4",
                "--device",
                "cpu",
                "--rank",
                "4",
                "--warmup",
                "1",
                "--prior-frac",
                "0",
                "--init-b",
                "0.25",
                "--init-compensate",
                "--log-step-losses",
                *extra,
                *flags,
            ]
        )
        records = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        curve = torch.tensor([x for r in records for x in r.get("losses", [])])
        assert len(curve) == 6 and curve.isfinite().all()
        curves.append(curve)
        with safe_open(str(out / "lora.safetensors"), framework="pt") as f:
            assert f.metadata()["training_optimizations"] == ",".join(
                flag[2:].replace("-", "_") for flag in flags
            ) or (not flags and f.metadata()["training_optimizations"] == "off")
        runs.append((load_file(out / "lora.safetensors"), torch.get_rng_state()))
    assert torch.equal(curves[0], curves[1])
    torch.testing.assert_close(curves[0], curves[2], rtol=1e-5, atol=1e-7)
    (ref, state), (dense, s1), (all_fast, s2) = runs[:3]
    if kind == "plain":
        prefetched, s3 = runs[3]
        assert torch.equal(s2, s3) and torch.equal(curves[2], curves[3])
        assert all(torch.equal(all_fast[k], prefetched[k]) for k in all_fast)
    assert torch.equal(state, s1) and torch.equal(state, s2)
    assert ref.keys() == dense.keys() == all_fast.keys()
    assert all(torch.equal(ref[k], dense[k]) for k in ref)
    assert rel(vector(all_fast.values()), vector(ref.values())) < 1e-4


def test_precast_scope_and_idempotence():
    m, params = build(compensate=True)
    m.stem_conv.weight.requires_grad_(True)
    orig = {n: p.clone().detach() for n, p in m.named_parameters()}
    n = T.precast_frozen(m)
    assert n > 0 and T.precast_frozen(m) == 0
    assert all(p.dtype == torch.float32 for p in params)
    assert m.stem_conv.bias.dtype == torch.float32
    assert m.bottleneck[0].cross_attn.k.base.weight.dtype == torch.bfloat16
    assert m.bottleneck[0].cross_attn.k.A0.dtype == torch.float32
    assert m.bottleneck[0].cross_attn.k_norm.weight.dtype == torch.float32
    for name, p in m.named_parameters():
        assert torch.equal(orig[name].to(p.dtype), p)


def test_guardrails():
    args = ["train", "--device", "cpu", "--data", "missing", "--out", "unused"]
    with pytest.raises(SystemExit, match="requires CUDA"):
        T.main(args + ["--fast-bf16"])
    for flag in ("--fast-prompt", "--sparse-sc"):
        with pytest.raises(SystemExit, match="compile off"):
            T.main(args + ["--compile", "default", flag])


@pytest.mark.parametrize("signs", [None, torch.tensor([1.0, 1.0, -1.0, -1.0])])
def test_single_bf16_row_is_padded_and_scattered_once(signs):
    model, _ = build()
    T.set_sign(model, signs)
    inputs = toy_inputs(4)[:5]
    amp = {"device_type": "cpu", "dtype": torch.bfloat16, "enabled": True}
    use = torch.tensor([False, False, True, False])
    recorded = []
    h = model.register_forward_pre_hook(lambda m, x, kw: recorded.append(kw["sc"].clone()), with_kwargs=True)
    T.lora_prediction(model, *inputs, amp, sign=signs, use_sc=use, fast_prompt=True, sparse_sc=True)
    h.remove()
    assert [len(x) for x in recorded] == [2, 4]
    assert not recorded[-1][~use].any()
    assert recorded[-1][use].abs().max() > 0
    assert all(b.sign is signs for b in model.modules() if isinstance(b, T.LoRALinear))
