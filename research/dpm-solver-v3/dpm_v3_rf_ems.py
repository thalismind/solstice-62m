"""Regular RF empirical model statistics. Zheng et al., arXiv:2310.13268v3, App. C.1.

No input discovery or sampling. Supply already paired calibration batches. Only the
explicit loader opens a local checkpoint; tests use synthetic fields and a tiny random model.
"""
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import re

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass(frozen=True)
class Plan:
    checkpoint_sha256: str
    calibration_sha256: str  # ordered, conditioned input + RNG/pack manifest
    encoder: str             # include revision and precision
    grid: tuple[float, ...]
    guidance: float
    subdivisions: int        # equal lambda gaps PER smooth solve interval
    seed: int

    def __post_init__(self):
        for digest in (self.checkpoint_sha256, self.calibration_sha256):
            if not re.fullmatch('[0-9a-f]{64}', digest):
                raise ValueError('expected SHA-256')
        if not self.encoder or not math.isfinite(self.guidance):
            raise ValueError('invalid conditioning')
        if type(self.subdivisions) is not int or self.subdivisions < 1:
            raise ValueError('need positive integer subdivisions')
        g = self.grid
        if not g or g[0] != 1 or g[-1] != 0 or not all(a > b for a, b in zip(g, g[1:])):
            raise ValueError('need descending RF grid 1 to 0')
        ft = torch.tensor(g, dtype=torch.float32)
        if not (ft[:-1] > ft[1:]).all():
            raise ValueError('grid collapses at model precision')

    def cfg(self, t):
        return self.guidance != 1 and t <= .75 + 1e-5

    def key(self):
        return dict(asdict(self), policy='regular-rf-v1/math-fp32/shared-prior-sc/coarse-q/zero-init',
                    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def lam(t):
    return math.log1p(-t) - math.log(t)


def at_floor(t):
    # Regular casts its denominator to fp32 before clamp; include rounded ties.
    return torch.tensor(t, dtype=torch.float32).item() == torch.tensor(.05, dtype=torch.float32).item()


def blocks(plan):
    """Positive knots grouped by smooth field. Singletons need no derivatives."""
    groups = []
    last = None
    for t in plan.grid[:-1]:
        regime = (t == 1, plan.cfg(t), t < .05 or at_floor(t))
        if not groups or regime != last:
            groups.append([])
        groups[-1].append(t)
        last = regime
    for group in groups:
        ts = [group[0]]
        for a, b in zip(group, group[1:]):
            for j in range(1, plan.subdivisions):
                u = lam(a) + (lam(b) - lam(a)) * j / plan.subdivisions
                ts.append(1 / (1 + math.exp(u)))
            ts.append(b)  # preserve sampler knots; no index rounding
        ft = torch.tensor(ts, dtype=torch.float32)
        if ft[-1] <= 0 or not (ft[:-1] > ft[1:]).all():
            raise ValueError('grid collapses at model precision')
        yield ts


def work(plan):
    """Per example. A dual branch returns BOTH primal and tangent."""
    def counts(ts):
        return len(ts), sum(plan.cfg(t) for t in ts)
    groups = list(blocks(plan))
    dual = counts([t for g in groups if len(g) > 1 for t in g])
    return dict(solve=counts(plan.grid[:-1]), spatial=dual, total=dual,
                plain_sc=counts([g[0] for g in groups if len(g) == 1]))


def solstice_branch(model):
    """Bypass TorchBackend.call: torch.full(..., t) would lose the time dual."""
    if (model.training or any(p.requires_grad for p in model.parameters()) or
            model.pred != 'x0' or not model.self_cond or model.w_mlp is not None):
        raise ValueError('need frozen Regular x0 teacher with self-conditioning')

    def call(x, t, condition, sc):
        tokens, mask, pool = (u.expand(x.size(0), *u.shape[1:]) for u in condition)
        return model(x, t.expand(x.size(0)), pool.float(), tokens.float(), mask, sc=sc)
    return call


def load_teacher(plan, path, device):
    """Public generate.py on PYTHONPATH. No Hub resolution or merging."""
    with Path(path).open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != plan.checkpoint_sha256:
            raise ValueError('wrong checkpoint')
    from generate import TorchBackend
    backend = TorchBackend(str(path), torch.device(device))
    if backend.guided or backend.sampler != 'heun' or backend.steps != 30:
        raise ValueError('unexpected teacher metadata')
    branch = solstice_branch(backend.model)
    branch.checkpoint_sha256 = plan.checkpoint_sha256
    return branch


def field(plan, branch, cond, empty, t, sc):
    if getattr(branch, 'checkpoint_sha256', plan.checkpoint_sha256) != plan.checkpoint_sha256:
        raise ValueError('wrong checkpoint')
    # Fix the side of the switch and previous SC before differentiating.
    def velocity(x, time):
        c = branch(x, time, cond, sc)
        if not plan.cfg(t):
            return c
        u = branch(x, time, empty, sc)
        return u + plan.guidance * (c - u)
    return velocity


def derivatives(velocity, x, t, probe):
    """Return v, Hutchinson diagonal sample, epsilon, d epsilon/d lambda."""
    time = x.new_tensor(t)
    inputs = x, time
    v, jv = torch.func.jvp(velocity, inputs, (probe, torch.zeros_like(time)))
    dt = -time * (1 - time)
    # Explicit lower-t limit at a clamp tie, independent of AD subgradient.
    side = torch.nextafter(time, torch.zeros_like(time)) if at_floor(t) else time
    _, dv = torch.func.jvp(velocity, (x, side), (dt * v, dt))
    eps = x + (1 - time) * v
    # x' = t' v cancels the derivative of (1-t) in epsilon.
    return v, time * probe * (probe + (1 - time) * jv), eps, (1 - time) * dv


def moments(diag, eps, x, de):
    # Sufficient statistics for E[f], E[f'], Var[f] and Cov[f,f'] even
    # before ell and its finite difference are known. Sum rows, not packs.
    e, x, d = eps.double(), x.double(), de.double()
    return torch.stack([z.sum(0, dtype=torch.float64) for z in
                        (diag, e, x, d, e*e, e*x, x*x, e*d, x*d)])


def regress(ts, means):
    ell, e, x, d, ee, ex, xx, ed, xd = means.unbind(1)
    t = ell.new_tensor(ts).view(-1, *([1] * (ell.ndim - 1)))
    u = ell.new_tensor([lam(a) for a in ts])
    dl, = torch.gradient(ell, spacing=(u,), dim=(0,), edge_order=1)
    # C.1.1, (60)-(63): f=A eps + B x; f'=C eps + D x + A eps'.
    A, B = t / (1 - t), -ell / (1 - t)
    C, D = A * (ell - 1), -dl / (1 - t)
    fe = A * (ee - e*e) + B * (ex - e*x)
    fx = A * (ex - e*x) + B * (xx - x*x)
    fd = A * (ed - e*d) + B * (xd - x*d)
    var = A * fe + B * fx
    if not (var > 0).all():
        raise ValueError('singular EMS regression: nonpositive variance')
    s = (C * fe + D * fx + A * fd) / var
    b = C * e + D * x + A * d - s * (A * e + B * x)
    return torch.stack((ell, s, b), 1)


@dataclass
class EMS:
    key: dict
    examples: int
    tables: list[torch.Tensor]  # per nonsingleton block: [node, (ell,s,b), C,H,W]

    def check(self, plan):
        lengths = [len(g) for g in blocks(plan) if len(g) > 1]
        if self.key != plan.key() or self.examples < 2 or not lengths:
            raise ValueError('wrong EMS identity or sample count')
        if len(lengths) != len(self.tables):
            raise ValueError('wrong EMS block count')
        shape = self.tables[0].shape[2:]
        for table, n in zip(self.tables, lengths):
            if (table.shape != (n, 3, *shape) or not shape or table.dtype != torch.float64
                    or not torch.isfinite(table).all()):
                raise ValueError('invalid EMS table')
        return self

    def save(self, path):
        tmp = Path(str(path) + '.tmp')
        torch.save(vars(self), tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, plan):
        return cls(**torch.load(path, weights_only=True, map_location='cpu')).check(plan)


@torch.no_grad()
def calibrate(plan, branch, batches):
    """batches yields (clean_fp32, condition, empty_condition). No optimizer."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError('inference_mode disables forward AD')
    groups = list(blocks(plan))
    count = 0
    for clean, cond, empty in batches:
        if not count:
            rng = torch.Generator(device=clean.device).manual_seed(plan.seed)
            sums = [torch.zeros((len(g), 9, *clean.shape[1:]), device=clean.device,
                                dtype=torch.float64) for g in groups if len(g) > 1]
        if clean.dtype != torch.float32 or not clean.size(0):
            raise ValueError('expected nonempty float32 batch')
        count += clean.size(0)
        z = torch.randn(clean.shape, device=clean.device, generator=rng)
        sc = None
        accum = iter(sums)
        with sdpa_kernel(SDPBackend.MATH), torch.autocast(clean.device.type, enabled=False):
            for g in groups:
                if len(g) > 1:
                    table = next(accum)
                for i, t in enumerate(g):
                    x = (1 - t) * clean + t * z
                    velocity = field(plan, branch, cond, empty, t, sc)
                    if len(g) == 1:
                        v = velocity(x, x.new_tensor(t))
                    else:
                        r = torch.empty_like(x).bernoulli_(.5, generator=rng).mul_(2).sub_(1)
                        v, diag, eps, de = derivatives(velocity, x, t, r)
                        table[i] += moments(diag, eps, x, de)
                    if i % plan.subdivisions == 0:  # quadrature sites never advance SC
                        sc = (x - t * v).clamp(-1, 1)
    if count < 2:
        raise ValueError('need multiple calibration examples')
    tables = [regress(g, a.cpu() / count) for g, a in
              zip((g for g in groups if len(g) > 1), sums, strict=True)]
    return EMS(plan.key(), count, tables).check(plan)
