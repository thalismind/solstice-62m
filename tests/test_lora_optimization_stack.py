"""Exercise real optimizer steps, held-out loss and adapter persistence against independent eager code."""
import argparse
import copy

import pytest
import torch
from torch.nn.functional import cosine_similarity

import train_lora as T
from bench_lora_fast import reference, rel, vector
from test_train_lora_slider import toy_inputs, toy_model


@pytest.mark.parametrize("name", ["fast-bf16", "fast-prompt", "sparse-sc", "prefetch-sc", "trim-prompt",
                                   "ab-tiles", "train-graph", "fuse-ab", "triton-qk", "triton-norm", "triton-gate"])
def test_independent_switches(name):
    parser = argparse.ArgumentParser()
    T.add_optimization_args(parser)
    field = name.replace("-", "_")
    assert not getattr(parser.parse_args([]), field)
    assert getattr(parser.parse_args(["--" + name]), field)
    assert getattr(parser.parse_args(["--" + name, "--no-" + name]), field) is False
    assert not T.triton_fusions(parser.parse_args([]))
    args = parser.parse_args(["--no-triton-qk", "--triton-train", "all"])
    assert T.triton_fusions(args) == ("norm", "gate")
    assert T.triton_fusions(parser.parse_args(["--triton-gate", "--triton-train", "qk"])) == ("qk", "gate")


@pytest.mark.parametrize("flag", ["--fast-prompt", "--sparse-sc", "--triton-qk", "--triton-norm",
                                  "--triton-gate", "--train-graph", "--fuse-ab"])
def test_reject_compile(flag):
    with pytest.raises(SystemExit, match="compile off"):
        T.main(["train", "--data", "missing", "--out", "unused", "--compile", "default", flag])


def run_steps(tmp_path, device, kernels=(), cast=False, prompt=False, sparse=False, graph=False, ab=False,
              compile_model=False, tiles=False, trim=False, bucketed=False):
    base = toy_model(837).requires_grad_(False)
    T.add_adapters(base, 16, 16, "all", "attn+mlp", init_b=0.2)
    base.to(device)
    fast = copy.deepcopy(base)
    adapters = {n: m for n, m in fast.named_modules() if isinstance(m, T.LoRALinear)}
    if cast:
        assert T.precast_frozen(fast) > 0
    if kernels:
        import lora_triton
        lora_triton.install(fast, kernels)
    if ab:
        import fused_adapter
        fused_adapter.install(adapters, tiles=tiles)
    params = [[p for p in m.parameters() if p.requires_grad] for m in (base, fast)]
    if compile_model:
        fast = torch.compile(fast, mode="reduce-overhead", fullgraph=True, dynamic=False if bucketed else None)
    initial = vector(params[0])
    opts = [torch.optim.AdamW(ps, lr=1e-4, betas=(0.9, 0.99), weight_decay=0) for ps in params]
    amp = dict(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")
    if graph:
        from lora_graph import CapturedStep
        capture = CapturedStep(fast, opts[1], T.lora_prediction, T.loss_weights, amp, prompt)

    def batch(seed):
        x, t, pool, tok, mask, noise = (v.to(device) for v in toy_inputs(4, seed))
        if trim:
            mask[:, 4:] = False
            mask[0, 2] = False
        xt = x.lerp(noise, t[:, None, None, None])
        return (xt, t, pool, tok, mask), x, noise - x

    def loss(pred, x, target):
        return (T.loss_weights(x) * (pred.float() - target).square()).mean()

    for step, bits in enumerate(("0000", "1000", "1010", "1111", "0111", "0101")):
        inputs, x, target = batch(45 + step)
        use = torch.tensor([c == "1" for c in bits], device=device)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        expected = loss(reference(base, inputs, amp, use), x, target)
        expected.backward()
        if trim:
            inputs = (*inputs[:3], *T.trim_prompt(*inputs[3:]))
        if graph:
            actual = capture(*inputs, use, x, target)
        else:
            pred = T.lora_prediction(fast, *inputs, amp, fast_prompt=prompt, sparse_sc=sparse, use_sc=use,
                                     sc_buckets=T.sc_bucket_sizes(len(x)) if bucketed else ())
            actual = loss(pred, x, target)
            actual.backward()
        assert rel(actual, expected) <= (0.01 if device == "cuda" else 1e-5), step
        for ps in params:
            assert all(p.grad is not None and p.grad.isfinite().all() for p in ps)
        g, gf = (vector(p.grad for p in ps) for ps in params)
        assert rel(gf, g) <= 0.05 and cosine_similarity(g, gf, dim=0) >= 0.999, step
        for opt, ps in zip(opts, params):
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
        update, candidate = (vector(ps) - initial for ps in params)
        assert update.norm() > 0 and rel(candidate, update) <= 0.1, step

    path = tmp_path / "adapter.safetensors"
    T.save_lora(adapters, path, dict(rank=16, alpha=16, blocks="all", layers="attn+mlp",
                                     base="toy", trigger="", train_steps=6, train_sprites=24))
    restored = toy_model(837).requires_grad_(False)
    fresh = T.add_adapters(restored, 16, 16, "all", "attn+mlp")
    T.load_init_lora(fresh, path, 16, 16, "all", "attn+mlp", False)
    restored.to(device)
    for n, m in adapters.items():
        assert torch.equal(m.A, fresh[n].A) and torch.equal(m.B, fresh[n].B)
    with torch.no_grad():
        inputs, x, target = batch(901)
        scores = [loss(reference(m, inputs, amp, use), x, target) for m in (base, restored)]
        assert rel(scores[1], scores[0]) <= 0.005


def test_cpu_loss_curve(tmp_path):
    run_steps(tmp_path, "cpu", prompt=True, sparse=True)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16")
@pytest.mark.parametrize("flags", [
    dict(cast=True), dict(prompt=True), dict(sparse=True), dict(graph=True), dict(ab=True),
    dict(kernels=("qk",)), dict(kernels=("norm",)), dict(kernels=("gate",)),
    dict(kernels=("qk", "gate"), cast=True, prompt=True, sparse=True, ab=True),
    dict(kernels=("norm", "gate"), graph=True, prompt=True),
    dict(kernels="all", graph=True, cast=True, prompt=True, ab=True),
])
def test_cuda_loss_curve(tmp_path, flags):
    run_steps(tmp_path, "cuda", **flags)


def test_benchmark_loss_gate():
    from bench_lora_runs import compare

    baseline = dict(losses=[1., 1., 1.], validation=[1., 1.])
    for loss, val, expected in [(1.009, 0.996, True), (1.011, 1., False), (1., 0.994, False)]:
        record = dict(losses=[1., loss, 1.], validation=[val, 1.])
        compare(record, baseline)
        assert record["pass"] is expected
        assert record["losses_max_absolute"] == pytest.approx(loss - 1)

@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16")
def test_compiled_fused_loss_curve(tmp_path):
    run_steps(tmp_path, "cuda", kernels=("qk",), ab=True, compile_model=True)


@pytest.mark.parametrize("flag", ["--fast-prompt", "--train-graph"])
def test_compiler_rejects_dynamic_or_nested_graph(flag):
    with pytest.raises(SystemExit, match="compile off"):
        T.main(["train", "--data", "missing", "--out", "unused", "--compile", "reduce-overhead", flag])


def test_summary_handles_late_eager_reference(tmp_path):
    import json
    from bench_lora_runs import summarize

    def write(mode, repeat, loss, seconds):
        folder = tmp_path / f"{mode}-{repeat}-cold"
        folder.mkdir()
        data = dict(mode=mode, warm=False, seconds=seconds, steady_ms=15., losses=[loss], validation=[1.])
        (folder / "result.json").write_text(json.dumps(data))

    write("stack", 1, 1., 4)
    write("stack", 2, 1.02, 6)
    assert "pass" not in summarize(tmp_path)["stack-cold"]
    write("base", 1, 1., 15)
    row = summarize(tmp_path)["stack-cold"]
    assert row["median_s"] == 5 and not row["pass"]
    assert row["losses_max_relative"] == pytest.approx(.02)

@pytest.mark.parametrize("length,last,expected", [(16, 4, 8), (11, 10, 11), (64, 21, 24), (64, None, 4)])
def test_trim_preserves_holes_and_left_padding(length, last, expected):
    tok = torch.randn(4, length, 8)
    mask = torch.zeros(4, length, dtype=torch.bool)
    if last is not None:
        mask[1, last] = True
    short, valid = T.trim_prompt(tok, mask)
    assert short.shape == (4, expected, 8) and valid.shape == (4, expected)
    assert torch.equal(short, tok[:, :expected]) and torch.equal(valid, mask[:, :expected])
    assert not mask[:, expected:].any()
    assert short.is_contiguous() and valid.is_contiguous()


@pytest.mark.parametrize("count", range(17))
def test_bucketed_sc_matches_dense(count):
    from unittest.mock import Mock
    x = torch.rand(16, 4, 2, 2)
    t = torch.rand(16)
    inputs = x, t, x, x, x
    use = torch.randperm(16) < count
    model = Mock(side_effect=lambda y, *args, **kwargs: y + 0.1)
    got = T._compact_sc(model, inputs, None, use, None, None, dict(device_type="cpu", enabled=False),
                        T.sc_bucket_sizes(16))
    expected = (x - t[:, None, None, None] * (x + 0.1)).clamp(-1, 1)
    assert torch.equal(got[use], expected[use]) and not got[~use].any()
    sizes = [len(call.args[0]) for call in model.call_args_list]
    assert sizes == ([] if not count else [8] if count <= 8 else [12] if count <= 12 else [8, 8])


@pytest.mark.parametrize("batch", [3, 5, 7, 15, 17])
def test_odd_buckets_exclude_paired_references(batch):
    x = torch.rand(batch, 4, 2, 2)
    t = torch.rand(batch)
    use_ref = torch.arange(batch) == 1
    seen = []

    def model(y, *args, **kwargs):
        seen.append(len(y))
        assert not (y == x[1]).flatten(1).all(1).any()
        return torch.ones_like(y)

    buckets = T.sc_bucket_sizes(batch)
    got = T._compact_sc(model, (x, t, x, x, x), None, torch.ones_like(use_ref),
                        None, use_ref, dict(device_type="cpu", enabled=False), buckets)
    assert len(seen) <= 2 and set(seen).issubset(buckets)
    expected = x - t[:, None, None, None]
    expected[use_ref] = 0
    assert torch.equal(got, expected)


def test_bucket_and_trim_cpu_loss_curve(tmp_path):
    run_steps(tmp_path, "cpu", trim=True, sparse=True, bucketed=True)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16")
@pytest.mark.parametrize("compiled", [False, True])
def test_tuned_compact_loss_curve(tmp_path, compiled):
    run_steps(tmp_path, "cuda", kernels="all", cast=True, sparse=True, ab=True,
              tiles=True, trim=True, bucketed=True, compile_model=compiled)


@pytest.mark.parametrize("flags", [[], ["--fuse-ab", "--rank", "8"], ["--fuse-ab", "--precision", "fp32"]])
def test_ab_tiles_guard(flags):
    with pytest.raises(SystemExit, match="--ab-tiles requires"):
        T.main(["train", "--data", "missing", "--out", "unused", "--ab-tiles", *flags])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_prefetch_draws_and_rng_across_windows(device):
    x = torch.empty(16, 4, 32, 32, device=device)
    torch.manual_seed(177)
    draws = [d for count in (50, 3) for d in T.sc_draws(x, 1.3, count)]
    after = torch.rand(16, device=device)
    torch.manual_seed(177)
    for t, noise, active, rows in draws:
        expected = T.shift_t(torch.randn(16, device=device).sigmoid(), 1.3).clamp(1e-4, 1 - 1e-4)
        assert torch.equal(t, expected)
        assert torch.equal(noise, torch.randn_like(x))
        assert torch.equal(active, torch.rand(16, device=device) < 0.5)
        assert torch.equal(rows, active.nonzero(as_tuple=True)[0])
    assert len(draws) == 53 and torch.equal(after, torch.rand(16, device=device))


def test_prefetch_empty_and_full_selections():
    full = torch.ones(16, dtype=torch.bool)
    rows = T.sc_indices([~full, full, ~full])
    assert [r.numel() for r in rows] == [0, 16, 0]
    assert torch.equal(rows[1], torch.arange(16))


@pytest.mark.parametrize("flags,reason", [
    (["--prefetch-sc"], "requires --sparse-sc"),
    (["--sparse-sc", "--prefetch-sc", "--set-batch"], "ordinary batches"),
    (["--sparse-sc", "--compile", "reduce-overhead", "--batch", "2"], "batch 3"),
])
def test_sparse_guards(flags, reason):
    with pytest.raises(SystemExit, match=reason):
        T.main(["train", "--data", "missing", "--out", "unused", *flags])
