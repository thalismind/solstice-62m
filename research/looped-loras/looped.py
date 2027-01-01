"""LoRAs that can act differently on each pass through Solstice's repeated blocks.

Solstice runs its 8 core blocks (`bottleneck`) three times per forward and its 4 decoder blocks (`outer_decoder`) twice,
with the same weights each time. model.py is used as it is: PassCounter follows the passes with forward hooks, and
LoopLoRA reads the current pass from it.

  gates       y = W x + s B (g[pass] * A x)       one multiplier per pass and LoRA direction, starting at 1
  embeddings  cond + loop_emb[pass] + d[pass]     an ordinary LoRA, plus a change to the model's own pass vectors

`strength` on each LoopLoRA scales the LoRA per pass; evaluate.py uses it to switch the LoRA off in one pass at a time.

A file holds <layer>.A and <layer>.B like any Solstice LoRA, and <layer>.loop.gate [passes, rank] or loop_emb.delta and
dec_loop_emb.delta [passes, 384]. generate.py reads ordinary LoRAs only; load() here reads all of them.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository's own scripts
import train_lora as T  # noqa: E402

EMBEDDINGS = {"bottleneck": "loop_emb", "outer_decoder": "dec_loop_emb"}
FORMAT = "rank-gates-v1"


def passes(model, layer):
    """How often a layer runs in one forward."""
    return {"bottleneck": model.core_loops, "outer_decoder": model.dec_loops}.get(layer.split(".")[0], 1)


class PassCounter:
    """now[stack] is the pass the model is in: reset when a forward starts, one more each time a stack's first block
    runs. It counts real calls, so the model must run without torch.compile and without gradient checkpointing."""

    def __init__(self, model):
        self.now = {name: 0 for name, _ in model.named_children()}
        model.register_forward_pre_hook(self.start)
        for stack in EMBEDDINGS:
            getattr(model, stack)[0].register_forward_pre_hook(lambda *_, s=stack: self.enter(s))

    def start(self, *_):
        for stack in EMBEDDINGS:
            self.now[stack] = -1

    def enter(self, stack):
        self.now[stack] += 1


class LoopLoRA(nn.Module):
    """train_lora.py's adapter with an optional gate per pass and a strength per pass."""

    def __init__(self, plain, name, counter, loops, gates):
        super().__init__()
        self.base, self.A, self.B, self.scale = plain.base, plain.A, plain.B, plain.scale
        self.stack, self.counter = name.split(".")[0], counter
        self.gate = nn.Parameter(torch.ones(loops, len(self.A), device=self.A.device)) if gates and loops > 1 else None
        self.strength = [1.0] * loops

    def forward(self, x):
        now = self.counter.now[self.stack]
        h = F.linear(x, self.A.to(x.dtype))
        if self.gate is not None:
            h = (h * self.gate[now]).to(h.dtype)   # multiply in fp32: gates stay close to 1, too close for bf16
        return self.base(x) + F.linear(h, self.B.to(x.dtype)) * self.scale * self.strength[now]


def attach(model, rank, alpha, blocks="all+pix", layers="attn+mlp", gates=False):
    """Put fresh adapters on the model -> {layer name: LoopLoRA}. The same layers and starting values as train_lora.py."""
    counter = PassCounter(model)
    adapters = {}
    for name, plain in T.add_adapters(model, rank, alpha, blocks, layers).items():
        parent, child = name.rsplit(".", 1)
        adapters[name] = LoopLoRA(plain, name, counter, passes(model, name), gates)
        setattr(model.get_submodule(parent), child, adapters[name])
    return adapters


def save(path, adapters, meta, embeddings=None):
    """embeddings: {"loop_emb": change, ...}, the change from the base model's own values."""
    from safetensors.torch import save_file
    state = {}
    for name, m in adapters.items():
        state[f"{name}.A"], state[f"{name}.B"] = m.A, m.B
        if m.gate is not None:
            state[f"{name}.loop.gate"] = m.gate
    state.update({f"{name}.delta": change for name, change in (embeddings or {}).items()})
    if any(m.gate is not None for m in adapters.values()):
        meta = {**meta, "loop_lora": FORMAT}
    save_file({k: v.detach().float().cpu().contiguous() for k, v in state.items()}, str(path),
              metadata={k: str(v) for k, v in meta.items()})


@torch.no_grad()
def load(model, path):
    """Attach a saved LoRA, plain or looped, to a base model -> (adapters, metadata)."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta, state = f.metadata() or {}, {k: f.get_tensor(k).float() for k in f.keys()}
    names = [k[:-2] for k in state if k.endswith(".A")]
    stacks = {n.split(".")[0] for n in names}
    blocks = meta.get("blocks") or ("all+pix" if "pix_blocks" in stacks else "all")
    adapters = attach(model, int(float(meta.get("rank", 16))), float(meta.get("alpha", 16)), blocks,
                      meta.get("layers", "attn+mlp"), gates=any(k.endswith(".loop.gate") for k in state))
    if set(names) != set(adapters):
        raise SystemExit(f"{path}: its layers are not the ones its metadata describes")
    for name, m in adapters.items():
        a, b = state[f"{name}.A"], state[f"{name}.B"]
        m.A.zero_(), m.B.zero_()   # a file reduced per layer holds fewer directions than `rank`: the rest stay zero
        m.A[:len(a)], m.B[:, :len(a)] = a.to(m.A), b.to(m.B)
        if m.gate is not None:
            m.gate.copy_(state[f"{name}.loop.gate"])
    for name in EMBEDDINGS.values():
        if f"{name}.delta" in state:
            weight = getattr(model, name).weight
            weight.add_(state[f"{name}.delta"].to(weight))
    return adapters, meta


@torch.no_grad()
def average_passes(model, adapters, base_embeddings):
    """Give every pass the average of what the passes learned, so that they no longer differ. Averaged gates are an ordinary
    LoRA. Averaged embeddings are not quite: one shift of the conditioning is left, which a LoRA file has no place for.
    base_embeddings: the base model's own loop_emb and dec_loop_emb, from before load()."""
    for m in adapters.values():
        if m.gate is not None:
            m.gate.copy_(m.gate.mean(0, keepdim=True).expand_as(m.gate))
    for name, base in base_embeddings.items():
        weight = getattr(model, name).weight
        change = weight - base.to(weight)
        weight.copy_(base.to(weight) + change.mean(0, keepdim=True))


def embeddings_of(model):
    return {name: getattr(model, name).weight.detach().clone() for name in EMBEDDINGS.values()}
