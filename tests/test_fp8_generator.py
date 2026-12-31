"""Weight-only fp8 generator files on the CPU with a toy model: release_model.py fp8 writes float8_e4m3fn Linear/Conv2d
weights with one scale per output row and the format key, generate.py loads them dequantised, and a toy model draws
nearly the same sprite from its fp8, bf16 and fp32 files. No downloads, no GPU.

    python -m pytest tests/test_fp8_generator.py -q
"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate as G  # noqa: E402
import release_model as RM  # noqa: E402
import solstice_metadata as SM  # noqa: E402

CONFIG = "tests/toy_distill_config.json"
CTOR = json.loads((ROOT / CONFIG).read_text())["constructor"]


def make_model(path, guided):
    """A toy model with every weight away from its init, saved in fp32 with a release file's metadata."""
    from model import SolsticeGenerator
    torch.manual_seed(0)
    m = SolsticeGenerator(**dict(CTOR, guidance=guided))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    meta = {"architecture": "SolsticeGenerator", "model_kind": "student" if guided else "teacher", "weights": "ema",
            "guidance_distilled": "true" if guided else "false", "pred": "x0", "self_cond": "true", "config": CONFIG,
            "sampling_steps": "2" if guided else "4", "sampler": "euler", "run": "toy-run", "step": "10"}
    SM.save_safetensors({k: v.detach().clone() for k, v in m.state_dict().items()}, path,
                        SM.checkpoint_metadata(meta, title="Toy model", release="toy-1224",
                                                 **{"modelspec.description": "A toy model."}))
    return path


@pytest.fixture(scope="module", params=[True, False], ids=["turbo", "regular"])
def files(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("fp8")
    src = make_model(root / "model.safetensors", request.param)
    bf16 = RM.main(["bf16", str(src), "--out", str(root / "bf16")])[0]
    fp8 = RM.main(["fp8", str(src), "--out", str(root / "fp8")])[0]
    return src, bf16, fp8


def read(path):
    return RM.read(path)


def test_format_key_and_metadata(files):
    src, _, fp8 = files
    meta0, _ = read(src)
    meta, state = read(fp8)
    assert meta["weight_dtype"] == G.FP8_WEIGHTS == "fp8_e4m3fn_rowscale" and meta["dtype"] == "fp8"
    assert meta["modelspec.title"] == meta0["modelspec.title"] + " (fp8)"
    assert "fp8" in meta["modelspec.description"]
    assert meta["modelspec.architecture"] == meta0["modelspec.architecture"]
    for k in ("config", "guidance_distilled", "sampling_steps", "model_kind", "run"):
        assert meta[k] == meta0[k]
    assert meta["modelspec.hash_sha256"] == "0x" + SM.data_hash(fp8, SM.read_header(fp8)[1])
    assert state["stem_conv.weight"].dtype == state["out_conv.weight"].dtype == torch.bfloat16
    assert state["down_32.weight"].dtype == torch.float8_e4m3fn
    assert state["down_32.weight_scale"].shape == (state["down_32.weight"].shape[0], 1, 1, 1)
    linear = next(k for k, v in state.items() if v.dtype == torch.float8_e4m3fn and v.dim() == 2)
    assert state[f"{linear}_scale"].shape == (state[linear].shape[0], 1)
    assert all(v.dtype != torch.float8_e4m3fn for k, v in state.items() if not k.endswith(".weight"))


def test_round_trip_error_is_small(files):
    src, _, fp8 = files
    _, ref = read(src)
    state = G.load_generator_state(fp8)
    assert set(state) == set(ref)
    assert all(v.dtype in (torch.float32, torch.bfloat16) for v in state.values())
    for k, v in ref.items():
        if not v.is_floating_point() or not v.abs().max():
            continue
        err = (state[k].float() - v).abs().max() / v.abs().max()
        assert err < 0.07, k      # e4m3: 3 mantissa bits, at most 1/16 of a row's largest weight off
    quantised = [k for k, v in read(fp8)[1].items() if v.dtype == torch.float8_e4m3fn]
    rel = max(((state[k] - ref[k]).norm() / ref[k].norm()).item() for k in quantised)
    assert 0 < rel < 0.04


def test_requantising_is_exact(files):
    """The scale is rounded before dividing, so quantising the dequantised weights gives the same bytes."""
    _, _, fp8 = files
    _, state = read(fp8)
    k = next(k for k, v in state.items() if v.dtype == torch.float8_e4m3fn)
    w8, scale = G._fp8_rows(state[k].float() * state[f"{k}_scale"].float())
    assert torch.equal(w8.view(torch.uint8), state[k].view(torch.uint8)) and torch.equal(scale, state[f"{k}_scale"])


def test_fp8_sprite_matches_bf16_on_cpu(files):
    src, bf16, fp8 = files
    torch.manual_seed(1)
    c = (torch.randn(1, CTOR["text_tokens"], CTOR["text_dim"]), torch.ones(1, CTOR["text_tokens"], dtype=torch.bool),
         torch.randn(1, CTOR["pool_dim"]))
    u = (torch.zeros_like(c[0]), c[1], torch.zeros_like(c[2]))
    out = {}
    for name, path in (("fp32", src), ("bf16", bf16), ("fp8", fp8)):
        backend = G.TorchBackend(path, torch.device("cpu"))
        x = G.sample(backend, c, u, backend.steps, 4.0, seed=42)
        assert x.shape == (1, 4, 32, 32) and torch.isfinite(x).all()
        out[name] = x
    d8, d16 = (out["fp8"] - out["fp32"]).abs().mean().item(), (out["bf16"] - out["fp32"]).abs().mean().item()
    print(f"mean |x - fp32|: fp8 {d8:.4f}, bf16 {d16:.4f}")
    assert 0 < d8 < 0.15 and d16 < 0.02   # a random toy model with CFG 4 amplifies weight error; see the README for real ones
    rgb = [torch.tensor(list(G.to_image(out[n]).convert("RGBA").getdata()), dtype=torch.float) for n in ("bf16", "fp8")]
    assert (rgb[0] - rgb[1]).abs().mean().item() / 255 < 0.08


def test_refusals(files, tmp_path):
    src, bf16, fp8 = files
    with pytest.raises(SystemExit):
        RM.main(["fp8", str(fp8), "--out", str(tmp_path / "a")])      # already fp8
    with pytest.raises(SystemExit):
        RM.main(["fp8", str(bf16), "--out", str(tmp_path / "b")])     # bf16 needs --from-bf16
    assert RM.main(["fp8", str(bf16), "--out", str(tmp_path / "c"), "--from-bf16"])
    with pytest.raises(SystemExit):
        RM.main(["fp8", str(src), "--out", str(fp8.parent)])           # exists without --force


def test_unknown_format_and_old_torch(files, monkeypatch):
    _, _, fp8 = files
    meta, _ = read(fp8)
    with pytest.raises(ValueError, match="unknown weight_dtype"):
        G.load_generator_state(fp8, dict(meta, weight_dtype="int4_groups"))
    monkeypatch.delattr(torch, "float8_e4m3fn")
    with pytest.raises(RuntimeError, match="PyTorch 2.1 or newer"):
        G.load_generator_state(fp8)
