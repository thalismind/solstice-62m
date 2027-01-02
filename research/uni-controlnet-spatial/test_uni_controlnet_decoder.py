"""Only this page's CPU fixture. No sampling or checkpoint loader."""

import pytest
import torch

from uni_controlnet_decoder import MODES, ProbeBranch, fixture, mixed, observe, probe


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.fixture
def fp32():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(18)
        model, inputs = fixture(torch.float32)
        branch = ProbeBranch(model, (torch.float32,) * 3).eval()
    return model, inputs, branch


@pytest.mark.parametrize("mode", MODES)
def test_decoder_sites_and_mixed_velocity(mode):
    types, counts, base, out = probe(mode)
    assert counts == [0, 6, 6, 6, 6]
    if mode == "BF16 autocast":
        assert torch.bfloat16 in types
    else:
        assert types == [MODES[mode]] * 3
    assert torch.equal(base[[0, 6]], out[[0, 6]])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_raw_adapter_requires_fp32_maps_and_taps(fp32, dtype):
    _, inputs, branch = fp32
    maps, _, _ = mixed()
    taps = branch.encoder(maps, *inputs)
    with pytest.raises(ValueError, match="expected CPU torch.float32"):
        branch.adapter(maps.to(dtype), taps)
    with pytest.raises(ValueError, match="expected CPU torch.float32"):
        branch.adapter(maps, tuple(t.to(dtype) for t in taps))


@torch.no_grad()
def test_flags_and_shift_at_actual_copied_taps(fp32):
    model, inputs, branch = fp32
    branch.open_links(range(3))
    maps, _, _ = mixed()
    flags = torch.tensor(
        [[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]]
    )
    assert torch.equal(maps[:, [3, 4, 9, 10]], flags[:, :, None, None].expand(-1, -1, 32, 32))
    assert not maps[:-1, [0, 1, 2, 5, 6, 7, 8]].count_nonzero()
    _, _, _, links = observe(model, inputs, branch, maps)
    # Compute the expected shift directly at each resolution. The marker is
    # aligned to whole 4x4 cells, so averaging never mixes two different codes.
    taps = branch.encoder(torch.zeros_like(maps), *inputs)
    for i, (tap, link) in enumerate(zip(taps, links, strict=True)):
        step = 2**i
        code = (
            torch.tensor([0.0, 2.0, 8.0, 10.0, 9.0, 6.0, 0.0, 10.0])[:, None, None]
            .expand(-1, 32 // step, 32 // step)
            .clone()
        )
        code[-1, 4 // step : 8 // step, 12 // step : 16 // step] = 13
        variance, mean = torch.var_mean(tap, dim=(1, 2, 3), unbiased=False, keepdim=True)
        normalized = (tap - mean) / torch.sqrt(variance + 1e-5)
        expected = normalized[:, 0] + code * torch.sigmoid(code) + 0.25
        expected[[0, 6]] = 0
        torch.testing.assert_close(link[:, 0], expected, atol=1e-5, rtol=1e-5)
        assert not link[:, 1:].count_nonzero()


def test_gradient_through_decoder_not_through_bypassed_rows(fp32):
    model, inputs, branch = fp32
    for opened in (False, True):
        if opened:
            branch.open_links(range(3))
        maps, edge, rough = mixed(requires_grad=True)
        out, *_ = observe(model, inputs, branch, maps)
        weights = [level.link.weight for level in branch.adapter.levels]
        de, dr, *links = torch.autograd.grad(out[:, 0, 5, 13].sum(), [edge, rough, *weights])
        for g in links:
            assert torch.isfinite(g).all() and g.count_nonzero()
        for grad, known in ((de, [1, 3, 5, 7]), (dr, [2, 3, 4, 7])):
            assert torch.isfinite(grad).all()
            rows = grad.flatten(1).any(dim=1).nonzero().flatten().tolist()
            assert rows == (known if opened else [])
