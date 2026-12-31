"""train_lora.py --layers choices on a toy model, CPU only: which linears each choice adapts, and that a saved
cross+pixfull file (fewer layers than attn+mlp) merges through generate.merge_lora to the adapter forward.

    python -m pytest tests/test_train_lora_layers.py -q
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402
import train_lora as T  # noqa: E402
from model import SolsticeGenerator  # noqa: E402

TOY = json.loads((Path(__file__).parent / "toy_distill_config.json").read_text())


def toy_model(seed=0):
    torch.manual_seed(seed)
    model = SolsticeGenerator(**TOY["constructor"]).eval()
    with torch.no_grad():
        for p in model.parameters():
            if not p.abs().max():
                p.normal_(0, 0.1)
    return model


def targets(blocks, layers):
    return set(T.add_adapters(toy_model(), 4, 4, blocks, layers))


def test_layer_sets():
    full, cross, hyb = targets("all+pix", "attn+mlp"), targets("all+pix", "cross"), targets("all+pix", "cross+pixfull")
    assert cross < hyb < full
    assert all(".cross_attn." in n for n in cross)
    extra = hyb - cross                       # what the hybrid adds: every other attn+mlp linear of the pixel blocks
    assert extra and all(n.startswith("pix_blocks.") for n in extra)
    assert {n for n in full if n.startswith("pix_blocks.")} == {n for n in hyb if n.startswith("pix_blocks.")}
    assert not any(".mlp." in n or ".self_attn." in n for n in hyb if not n.startswith("pix_blocks."))
    assert targets("all", "cross+pixfull") == targets("all", "cross")   # without pixel blocks it is plain cross


def test_hybrid_file_merges():
    model = toy_model()
    ads = T.add_adapters(model, 4, 4, "all+pix", "cross+pixfull")
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for ad in ads.values():
            ad.B.copy_(torch.randn(ad.B.shape, generator=g) * 0.05)
    c = TOY["constructor"]
    x, t = torch.randn(2, 4, 32, 32, generator=g), torch.rand(2, generator=g)
    tok, pool = torch.randn(2, c["text_tokens"], c["text_dim"], generator=g), torch.randn(2, c["pool_dim"], generator=g)
    mask = torch.ones(2, c["text_tokens"], dtype=torch.bool)
    with torch.no_grad():
        want = model(x, t, pool, tok, mask, sc=torch.zeros_like(x))
    sd = {}
    for n, ad in ads.items():
        a, b = ad.export()
        sd[f"{n}.A"], sd[f"{n}.B"] = a, b
    path = Path(__import__("tempfile").mkdtemp()) / "lora.safetensors"
    save_file(sd, str(path), metadata={"rank": "4", "alpha": "4", "blocks": "all+pix", "layers": "cross+pixfull"})
    plain = toy_model()
    meta = G.merge_lora(plain, path)
    assert meta["layers"] == "cross+pixfull"
    with torch.no_grad():
        got = plain(x, t, pool, tok, mask, sc=torch.zeros_like(x))
    assert torch.allclose(got, want, atol=1e-5)
