"""ToCa-style sensitivity ranking for the sparse MLP refresh experiment."""
from importlib import import_module
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
refresh = import_module('research.sparse-mlp-refresh.refresh')


def attention_terms(q, k, tq, tk, mask):
    """Incoming mass per image key; conditional entropy per image query."""
    with torch.autocast(q.device.type, enabled=False):
        self_logits = (q.float() @ k.float().transpose(-1, -2)) * q.size(-1)**-0.5
        mass = self_logits.softmax(-1).sum(-2).mean(1)
        logits = (tq.float() @ tk.float().transpose(-1, -2)) * tq.size(-1)**-0.5
        p = logits.masked_fill(~mask[:, None, None, :], -torch.inf).softmax(-1)
        entropy = -(p * p.clamp_min(1e-38).log()).sum(-1).mean(1)
    return mass, entropy


def rank(mass, entropy, reuse):
    base = mass + entropy + 0.25 * (reuse / 2)
    tiles = base.view(-1, 8, 2, 8, 2).transpose(2, 3).reshape(-1, 64, 4)
    best = tiles.argmax(-1, keepdim=True)
    bonus = torch.zeros_like(tiles).scatter_(2, best, tiles.gather(2, best))
    score = base + bonus.view(-1, 8, 8, 2, 2).transpose(2, 3).reshape(-1, 256)
    ids = score.argsort(dim=1, descending=True, stable=True)[:, :refresh.K]
    return ids, (reuse + 1).scatter_(1, ids, 0.)


class RankedSites(refresh.Sites):
    """Capture the existing model's Q/K and mask, without replacing SDPA."""
    def __init__(self, backend, n):
        super().__init__(backend, n)
        model = backend.model
        self.offset = torch.arange(n, device=backend.device)[:, None] * 256
        model.rope_16.register_forward_hook(self.observe('image'))
        for block in (*model.outer_encoder, *model.outer_decoder):
            attn = block.cross_attn
            attn.q_norm.register_forward_hook(self.observe('q'))
            attn.k_norm.register_forward_hook(self.observe('k'))
            attn.register_forward_pre_hook(self.observe_mask)
            block.mlp.register_forward_pre_hook(self.select_site)

    def observe(self, name):
        def store(module, args, value):
            if self.role == 'sparse':
                setattr(self, name, value)
        return store

    def observe_mask(self, module, args):
        if self.role == 'sparse':
            self.mask = args[2]

    def select_site(self, module, args):
        if self.role != 'sparse':
            return
        mass, entropy = attention_terms(*self.image, self.q, self.k, self.mask)
        self.image = self.q = self.k = self.mask = None
        # Every partial call follows a dense one. Carry age along the 12 sites only.
        if not self.seen:
            self.reuse = torch.zeros_like(mass)
            self.trace = []
        ids, self.reuse = rank(mass, entropy, self.reuse)
        self.idx = (ids + self.offset).flatten()
        self.trace.append(torch.cat((mass, entropy, ids.float()), 1))
        if len(self.trace) == 12:
            self.record = torch.stack(self.trace)
