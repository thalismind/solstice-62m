"""Prompt weights in ComfyUI's syntax: the parser (nesting, explicit weights, escapes, unmatched brackets, and the
same pieces as ComfyUI's own token_weights when a ComfyUI checkout is around), the token mapping after the template
and truncation, and the unweighted path staying bit-identical. CPU only; the tokenizer tests use the T5Gemma
tokenizer from the local Hugging Face cache and skip without it.

    python -m pytest tests/test_prompt_weights.py -q
"""
import ast
import os
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402

TEMPLATE = G.CONFIG["text_encoder"]["prompt_template"]


def approx(pieces):
    return [(t, round(w, 6)) for t, w in pieces]


@pytest.mark.parametrize("prompt, pieces", [
    ("red crab", [("red crab", 1.0)]),
    ("red (crab)", [("red ", 1.0), ("crab", 1.1)]),
    ("((crab))", [("crab", 1.21)]),
    ("(((crab)))", [("crab", 1.331)]),
    ("red crab with (blue:1.4) claws", [("red crab with ", 1.0), ("blue", 1.4), (" claws", 1.0)]),
    ("(blue:0.6)", [("blue", 0.6)]),
    ("((blue:0.5))", [("blue", 0.5)]),                    # an explicit weight replaces, never multiplies
    ("(a (b:1.5) c)", [("a ", 1.1), ("b", 1.5), (" c", 1.1)]),
    ("(time: noon)", [("time: noon", 1.1)]),              # not a number: the colon stays text
    ("(a:b:1.2)", [("a:b", 1.2)]),                        # the last colon holds the weight
    ("(:1.5)", [(":1.5", 1.1)]),                          # a colon at the start is text
    ("[crab]", [("[crab]", 1.0)]),                        # square brackets are plain text, as in ComfyUI
    ("\\(crab\\)", [("(crab)", 1.0)]),                    # escaped brackets are literal
    ("(sign \\(red\\))", [("sign (red)", 1.1)]),
    ("red (crab", [("red ", 1.0), ("(crab", 1.0)]),       # unmatched "(": text
    ("red) crab", [("red) crab", 1.0)]),                  # unmatched ")": text
    ("a) (b)", [("a) (b)", 1.0)]),                        # ComfyUI's quirk: the "(" after a stray ")" is text too
    ("", []),
])
def test_parse(prompt, pieces):
    assert approx(G.parse_weights(prompt)) == approx(pieces)


def comfy_token_weights():
    """ComfyUI's own parser functions, read from a checkout's comfy/sd1_clip.py without importing ComfyUI."""
    root = Path(os.environ.get("COMFYUI_PATH", "/tmp/tmp.p83bMNhDsy/ComfyUI"))
    source = root / "comfy" / "sd1_clip.py"
    if not source.is_file():
        pytest.skip("no ComfyUI checkout (set COMFYUI_PATH)")
    tree = ast.parse(source.read_text())
    wanted = {"parse_parentheses", "token_weights", "escape_important", "unescape_important"}
    module = ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted], [])
    scope = {}
    exec(compile(module, str(source), "exec"), scope)
    return lambda text: [(scope["unescape_important"](t), w)
                         for t, w in scope["token_weights"](scope["escape_important"](text), 1.0)]


def test_matches_comfyui():
    comfy = comfy_token_weights()
    rng = random.Random(0)
    cases = ["red crab with (blue:1.4) claws", "((a)) [b] (c:0.5) \\(d\\)", "(a(b)", "a) (b) (c", "((a:1.2) b)"]
    cases += ["".join(rng.choice("ab (()):1.5\\ ") for _ in range(rng.randint(0, 24))) for _ in range(3000)]
    for text in cases:
        assert approx(G.parse_weights(text)) == approx(comfy(text)), text


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(G.TEXT_ENCODER, local_files_only=True)
    except OSError:
        pytest.skip("T5Gemma tokenizer not in the local Hugging Face cache")
    tok.padding_side = "right"
    return tok


def test_unweighted_prompts_pass_through(tokenizer):
    prompts = ["red crab", "a knight [blue]", "Sign: open", ""]
    plain, weights = G.prompt_token_weights(tokenizer, TEMPLATE, prompts)
    assert plain == prompts and weights is None


def test_token_weights(tokenizer):
    (plain,), weights = G.prompt_token_weights(tokenizer, TEMPLATE, ["red crab with (blue:1.4) ((claws))"])
    assert plain == "red crab with blue claws"
    ids = tokenizer(TEMPLATE.replace("<caption>", plain)).input_ids
    words = [tokenizer.decode([i]).strip() for i in ids]
    for col, word in enumerate(words):
        expected = {"blue": 1.4, "claws": 1.21}.get(word, 1.0)
        assert weights[0, col].item() == pytest.approx(expected), word
    assert torch.all(weights[0, len(ids):] == 1.0)      # padding


def test_token_weights_after_truncation(tokenizer):
    long = "(" + " ".join(["crab"] * 100) + ":1.3)"
    (plain,), weights = G.prompt_token_weights(tokenizer, TEMPLATE, [long])
    prefix = len(tokenizer(TEMPLATE.replace("<caption>", "").rstrip()).input_ids)
    assert weights.shape == (1, 64)
    assert torch.all(weights[0, :prefix] == 1.0)        # the template is never weighted
    assert torch.allclose(weights[0, prefix:], torch.tensor(1.3))


class FakeT5:
    """Stands in for T5Gemma: deterministic states from the ids, with T5Gemma's call signature."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.table = torch.randn(300000, 8, generator=g)

    def __call__(self, input_ids, attention_mask):
        h = self.table[input_ids] + attention_mask[..., None].float().cumsum(1) * 0.01
        return type("Out", (), {"last_hidden_state": h})()


def fake_encoder(tokenizer):
    enc = object.__new__(G.TextEncoder)
    enc.prism, enc.device, enc.tokenizer, enc.encoder = False, torch.device("cpu"), tokenizer, FakeT5()
    return enc


def reference(enc, prompts):
    """The encoder as it was before prompt weights: the template, the unprefixed empty prompt, padding zeroed."""
    batch = enc.tokenizer([TEMPLATE.replace("<caption>", p) for p in prompts] + [""], padding="max_length",
                          max_length=64, truncation=True, return_tensors="pt")
    mask = batch.attention_mask.bool()
    hidden = torch.where(mask[..., None], enc.encoder(**batch).last_hidden_state.float(), 0.0)
    pool = hidden.sum(1) / mask.sum(1).clamp(min=1)[:, None]
    return hidden, mask, pool


def test_unweighted_bit_identical(tokenizer):
    enc = fake_encoder(tokenizer)
    prompts = ["red crab", "a knight [blue], holding a sword", "golden crown"]
    hidden, mask, pool = reference(enc, prompts)
    cond, uncond = enc.encode_many(prompts)
    assert torch.equal(cond[0], hidden[:3]) and torch.equal(cond[1], mask[:3]) and torch.equal(cond[2], pool[:3])
    assert torch.equal(uncond[0], hidden[3:]) and torch.equal(uncond[2], pool[3:])
    one, _ = enc.encode("red crab")
    h1, m1, p1 = reference(enc, ["red crab"])
    assert torch.equal(one[0], h1[:1]) and torch.equal(one[1], m1[:1]) and torch.equal(one[2], p1[:1])


def test_weighted_encode(tokenizer):
    enc = fake_encoder(tokenizer)
    cond, uncond = enc.encode("red crab with (blue:1.4) claws")
    hidden, mask, pool = reference(enc, ["red crab with blue claws"])
    _, weights = G.prompt_token_weights(tokenizer, TEMPLATE, ["red crab with (blue:1.4) claws"])
    col = int((weights[0] != 1.0).nonzero())
    # against the prompt's own mean token (the empty prompt is all zeros, which the model's RMSNorm would undo)
    want = (hidden[0, col] - pool[0]) * 1.4 + pool[0]
    assert torch.allclose(cond[0][0, col], want)
    others = torch.arange(64) != col
    assert torch.equal(cond[0][0, others], hidden[0, others])
    assert torch.equal(cond[1], mask[:1])
    w = weights[0][:, None] * mask[0, :, None]
    assert torch.allclose(cond[2][0], (cond[0][0] * w).sum(0) / w.sum())
    assert torch.equal(uncond[0], hidden[1:])            # the unconditional prompt is untouched
    many, _ = enc.encode_many(["golden crown", "red crab with (blue:1.4) claws"])
    assert torch.allclose(many[0][1], cond[0][0]) and torch.allclose(many[2][1], cond[2][0])


def test_weights_survive_rms_norm(tokenizer):
    """The reason for the mean reference: ComfyUI's rule with a zero empty prompt is a rescale RMSNorm removes."""
    enc = fake_encoder(tokenizer)
    cond, _ = enc.encode("red crab with (blue:1.4) claws")
    plain, _ = enc.encode("red crab with blue claws")
    norm = lambda z: z / z.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    assert not torch.allclose(norm(cond[0]), norm(plain[0]), atol=1e-3)
    assert torch.allclose(norm(plain[0] * 1.4), norm(plain[0]), atol=1e-5)
