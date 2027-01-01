"""RF port of DPM-Solver-v3 (Zheng et al., Algs 1-2; pseudo corrector, Eq. 16)."""
from dataclasses import dataclass

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from dpm_v3_rf_ems import blocks, field, lam


def fixed(ts, arm):
    t = torch.tensor(ts, dtype=torch.float64)
    zero = torch.zeros_like(t)
    if arm == 'x0':
        return torch.stack((zero + 1, zero, zero), 1)
    if arm == 'epsilon':
        return torch.stack((zero, zero - 1, zero), 1)
    if arm == 'velocity':  # f=t*v, s=d log(t)/d lambda
        return torch.stack((t, t - 1, zero), 1)
    raise ValueError('choose ems, x0, epsilon or velocity')


@dataclass
class Step:
    h: float
    scale: torch.Tensor
    exp_s: torch.Tensor
    bias: torch.Tensor
    offset: torch.Tensor
    m0: torch.Tensor
    m1: torch.Tensor
    m2: torch.Tensor

    def update(self, x, a, f, slope=0, quadratic=0):
        integral = self.offset + self.m0*f + self.m1*slope + self.m2*quadratic
        return self.scale * (x / (1 - a) - integral)


def prepare(ts, table, device):
    # Local (rather than global prefix) quadratures, all relative to this start.
    ell, s, b = table.unbind(1)
    u = table.new_tensor([lam(t) - lam(ts[0]) for t in ts])
    h = u[-1].item()
    u = u.view(-1, *([1] * (ell.ndim - 1)))

    def primitive(y):
        p = torch.cumulative_trapezoid(y, u, dim=0)
        return torch.cat((torch.zeros_like(y[:1]), p))

    L, S = primitive(ell), primitive(s)
    B = primitive((-S).exp() * b)
    E = (L + S).exp()
    coeff = torch.stack(((1-ts[-1]) * (-L[-1]).exp(), S[-1].exp(), B[-1],
                         *(torch.trapezoid(E * w, u, dim=0) for w in (B, 1, u, u*u))))
    if not torch.isfinite(coeff).all() or not (coeff[:2] > 0).all():
        raise ValueError('unstable EMS quadrature')
    return Step(h, *coeff.to(device).unbind())


@torch.no_grad()
def solve(plan, branch, noise, cond, empty, arm, *, ems=None, corrector='pseudo3'):
    """Return raw endpoint. PC2 (optional pseudo3), no extrapolation across bridges."""
    if noise.dtype != torch.float32 or corrector not in ('none', 'pc2', 'pseudo3'):
        raise ValueError('need fp32 state and a known corrector')
    if (arm == 'ems') != (ems is not None):
        raise ValueError('supply EMS for the empirical arm only')
    if ems is not None:
        tables = iter(ems.check(plan).tables)
    else:
        fixed([.5], arm)  # reject unknown arms even for an all-bridge grid
    sc = None
    x = noise
    k = plan.subdivisions
    index = 0
    with sdpa_kernel(SDPBackend.MATH), torch.autocast(x.device.type, enabled=False):
        for g in blocks(plan):
            history = None
            if len(g) > 1:
                table = next(tables) if ems is not None else fixed(g, arm)
                if ems is not None and table.shape[2:] != x.shape[1:]:
                    raise ValueError('EMS/state shape mismatch')
                ell = table[::k, 0].to(x.device)
            for i, t in enumerate(g[::k]):
                index += 1
                dest = plan.grid[index]
                v = field(plan, branch, cond, empty, t, sc)(x, x.new_tensor(t))
                sc = (x - t*v).clamp(-1, 1)
                if i*k == len(g)-1:
                    # End of smooth block: no terminal correction. Exact 0 uses
                    # the unclipped implied endpoint, not the unfloored x0 head.
                    x = x + (dest-t)*v
                    continue
                x = x.double()
                eps = x + (1-t)*v.double()
                f = (t*eps - ell[i]*x) / (1-t)
                slope = 0
                if history is not None:
                    prev, a, xa, fa, old_slope = history
                    # Rebase g at t for prediction, and at a for correction (8).
                    g_old = prev.exp_s * (fa + prev.bias)
                    slope = (f - g_old) / prev.h
                    if corrector == 'pseudo3' or (corrector == 'pc2' and i >= 2):
                        g_new = f / prev.exp_s - prev.bias
                        forward = (g_new - fa) / prev.h
                        second = 0
                        if corrector == 'pseudo3' and i >= 2:
                            second = (forward - old_slope) / (prev.h + lam(a) - lam(g[(i-2)*k]))
                        x = prev.update(xa, a, fa, forward, second)
                        # Algorithm 2 line 13 preserves f exactly. Retain f, not
                        # stale epsilon, and do not call the model or advance SC.
                step = prepare(g[i*k:(i+1)*k+1], table[i*k:(i+1)*k+1], x.device)
                history = step, t, x, f, slope
                x = step.update(x, t, f, slope).float()
    if not torch.isfinite(x).all():
        raise FloatingPointError('nonfinite RF endpoint')
    return x
