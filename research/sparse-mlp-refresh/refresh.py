"""Causal sparse SwiGLU refresh at native 16x16, for a single guided leg."""

from importlib import import_module
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
boundary = import_module("research.causal-alpha-cache-diagnostics.causal_alpha_cache_diagnostics").boundary

K = 168
STEPS = tuple(range(2, 39, 2))


def choose(alpha, step, protect):
    # The odd multiplier permutes the 256 spatial positions. Rotate between refreshes.
    marked = boundary(alpha, 16).flatten(1)
    ranks = (torch.arange(256, device=alpha.device) * 97 + 37 * (step // 2)) % 256
    score = ranks + marked.int() * (256 if protect else 0)
    ids = score.topk(K, sorted=False).indices
    return ids, marked


def refresh(mlp, x, idx, cached):
    # Flat global indices include the batch offset. Skip both SwiGLU projections.
    small = x.flatten(0, 1).index_select(0, idx)
    update = mlp(small)
    assert cached.is_contiguous() and update.shape == (len(idx), x.shape[-1])
    cached.view(-1, x.shape[-1]).index_copy_(0, idx, update)
    return cached


class Sites:
    """One cache per logical path; graph capture retains each dense output directly."""

    def __init__(self, backend, batch):
        assert backend.guided and not backend.self_cond and backend.cuda_graph
        self.backend, self.n = backend, batch
        self.graphs = {"full": backend.graphs, "dense": {}, "sparse": {}}
        self.cache = {}
        self.idx = torch.arange(batch * K, device=backend.device)
        self.counts = []
        for stage, blocks in [("enc", backend.model.outer_encoder), ("dec", backend.model.outer_decoder)]:
            for i, block in enumerate(blocks):
                self.install(stage, i, block.mlp)
        original = backend._forward

        def call(*args):
            self.seen = []
            out = original(*args)
            assert self.seen == [(s, i, j) for s, j in [("enc", 0), ("dec", 0), ("dec", 1)] for i in range(4)]
            self.counts.append((self.role, self.sizes.copy()))
            self.sizes.clear()
            return out

        self.sizes = []
        backend._forward = call
        self.use("full")

    def use(self, role):
        self.role = role
        self.backend.graphs = self.graphs[role]

    def install(self, stage, i, mlp):
        original = mlp.forward

        def record(module, args):
            self.sizes.append(args[0].numel() // 384)

        mlp.w12.register_forward_pre_hook(record)

        def forward(x):
            key = (stage, i, int(stage == "dec" and len(self.seen) >= 8))
            self.seen.append(key)
            assert x.shape == (self.n, 256, 384)
            if self.role == "sparse":
                return refresh(original, x, self.idx, self.cache[key])
            y = original(x)
            if self.role == "dense":
                self.cache[key] = y
            return y

        mlp.forward = forward

    def select(self, alpha, step, protect, fallback=None):
        ids, marked = choose(alpha, step, protect)
        overflow = bool((marked.sum(1) > K).any().item())
        if not protect:
            assert fallback is not None  # matched to the protected trajectory
            overflow = fallback
        if not overflow:
            self.idx.copy_((ids + 256 * torch.arange(self.n, device=ids.device)[:, None]).flatten())
        self.use("full" if overflow else "sparse")
        return ids, marked, overflow
