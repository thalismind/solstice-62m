"""CPU tensor checks only. No checkpoint, input corpus, image I/O or model fitting."""
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from dpm_v3_rf_ems import (
    EMS, Plan, blocks, calibrate, derivatives, field, lam, moments, regress, solstice_branch, work,
)
from dpm_v3_rf_solver import solve, fixed, prepare


def plan(n=11, k=3):
    return Plan('a'*64, 'b'*64, 'fixture', tuple(torch.linspace(1, 0, n+1).tolist()), 4., k, 123)


def toy(x, t, c, sc):
    y = .24*x.sin() + c*t*t + (.08*sc if sc is not None else 0)
    return (x-y) / t.clamp_min(.05)


class DerivativeTests(unittest.TestCase):
    def test_eq58_off_diagonal(self):
        x = torch.tensor([[.3, -.9]]*2, dtype=torch.float64)
        r = x.new_tensor([[1., 1.], [1., -1.]])
        matrix = x.new_tensor([[.1, -1.], [.7, .2]])
        _, diag, *_ = derivatives(lambda x, t: x @ matrix.T, x, .3, r)
        torch.testing.assert_close(diag.mean(0), .3*(1+.7*matrix.diagonal()))

    def test_eq63_total_one_sided_and_frozen_sc(self):
        p = plan()
        x = torch.tensor([[.4, -.3]], dtype=torch.float64)
        sc = x.clone() + .2
        # Direction of time difference: CFG at cutoff, clamped at floor.
        for t, side in ((.75001, -1), (.75002, 1), (.75, -1), (.05001, 1), (.05, -1), (.049, -1), (.3, 1)):
            fn = field(p, toy, .1, -.1, t, sc)
            v, diag, eps, de = derivatives(fn, x, t, x.sign())
            h = 1e-7 * side
            future = x + h*v
            eps1 = future + (1-t-h)*field(p, toy, .1, -.1, t+h, sc)(future, x.new_tensor(t+h))
            torch.testing.assert_close(de, -t*(1-t)*(eps1-eps)/h, atol=3e-5, rtol=3e-5)
            expected = t*(1 + (1-t)*(1-.24*x.cos())/max(t,.05))
            torch.testing.assert_close(diag, expected)
            if t < .05:
                self.assertFalse(torch.allclose(x-t*v, x-.05*v))

    def test_eq60_to_62_moments_against_direct_regression(self):
        rng = torch.Generator().manual_seed(123)
        ts = [.65, .54, .31, .19]
        raw = torch.randn(4, 4, 9, 2, 3, dtype=torch.float64, generator=rng)
        stats = torch.stack([moments(*r[:, :2]) + moments(*r[:, 2:]) for r in raw])/9
        ell, s, b = regress(ts, stats).unbind(1)
        u = [lam(t) for t in ts]
        for i, t in enumerate(ts):
            l, e, x, d = raw[i]
            torch.testing.assert_close(ell[i], l.mean(0))
            if i == 0 or i == len(ts)-1:
                j = 1 if i == 0 else i-1
                dl = (ell[j]-ell[i])/(u[j]-u[i])
            else:
                h, k = u[i]-u[i-1], u[i+1]-u[i]
                dl = (k*(ell[i]-ell[i-1])/h + h*(ell[i+1]-ell[i])/k)/(h+k)
            f = (t*e-ell[i]*x)/(1-t)
            df = (t*((ell[i]-1)*e+d) - dl*x)/(1-t)
            slope = ((f-f.mean(0))*(df-df.mean(0))).sum(0)/((f-f.mean(0))**2).sum(0)
            torch.testing.assert_close(s[i], slope)
            torch.testing.assert_close(b[i], df.mean(0)-slope*f.mean(0))
        with self.assertRaisesRegex(ValueError, 'singular'):
            regress(ts, torch.zeros_like(stats))

    def test_public_solstice_generator_time_and_space_jvp(self):
        # Small random instance of the public class, never a weight file.
        from model import SolsticeGenerator
        torch.manual_seed(123)
        m = SolsticeGenerator(text_dim=8, pool_dim=8, cond_dim=8, outer_blocks=1,
            core_blocks=1, outer_dim=8, core_dim=8, outer_heads=1, core_heads=1,
            outer_hidden=8, core_hidden=8, stem=8, phase_up=True, pred='x0',
            self_cond=True, core_loops=3, dec_loops=2).eval().requires_grad_(False)
        m.out_conv.weight.normal_(0, .02)
        for block in m.dit_blocks():
            block.cross_gate.fill_(.1)
            block.ada.weight.normal_(0, .01)
        x = torch.randn(1, 4, 32, 32)
        sc, r = torch.randn_like(x), x.sign()
        def context():
            return (torch.randn(1, 3, 8), torch.ones(1, 3, dtype=torch.bool), torch.randn(1, 8))
        fn = field(plan(), solstice_branch(m), context(), context(), .4, sc)
        with sdpa_kernel(SDPBackend.MATH):
            v, diag, _, de = derivatives(fn, x, .4, r)
            def eps(h, dx, dt):
                y, t = x+h*dx, x.new_tensor(.4+h*dt)
                return y+(1-t)*fn(y, t)
            def diff(dx, dt):
                return (eps(.001, dx, dt)-eps(-.001, dx, dt))/.002
            for actual, expected in [(diag, .4*r*diff(r, 0)), (de, diff(-.24*v, -.24))]:
                self.assertLess(float((actual-expected).norm()/expected.norm()), .005)


class IntegrationTests(unittest.TestCase):
    def test_exact_budget_and_sc(self):
        for n, cfg in ((9, 6), (11, 8)):
            p = plan(n)
            w = work(p)
            self.assertEqual(w['solve'], (n, cfg))
            self.assertEqual(w['spatial'], ((n-3)*3+2, (cfg-1)*3+1))
            self.assertEqual(w['total'], w['spatial'])
            self.assertEqual(w['plain_sc'], (1, 0))
            logs = []
            def branch(x, t, c, sc):
                logs.append((x, t.item(), c, sc))
                return toy(x, t, c, sc)
            x = torch.linspace(-2, 2, 30).reshape(10, 3)
            stats = calibrate(p, branch, [(x, .1, -.1)])
            self.assertEqual(len(logs), 2*sum(w['spatial'])+1)
            for arm in ('ems', 'epsilon', 'x0', 'velocity'):
                logs.clear()
                solve(p, branch, x, .1, -.1, arm, ems=stats if arm == 'ems' else None)
                self.assertEqual(len(logs), n+cfg)
                prior = None
                for t in p.grid[:-1]:
                    state, time, c, sc = logs.pop(0)
                    self.assertEqual((time, c), (t, .1))
                    torch.testing.assert_close(sc, prior)
                    if p.cfg(t):
                        u, time2, c2, sc2 = logs.pop(0)
                        self.assertEqual((time2, c2), (t, -.1))
                        self.assertIs(sc, sc2)
                        self.assertIs(state, u)
                    v = field(p, toy, .1, -.1, t, prior)(state, state.new_tensor(t))
                    prior = (state-t*v).clamp(-1, 1)

    def test_calibration_coarse_sc_and_coupled_noise(self):
        p = replace(plan(k=2), grid=(1., .7, .4, .25, 0.))
        x0 = torch.linspace(-1, 1, 16).view(8, 2)
        z = torch.randn(x0.shape, generator=torch.Generator().manual_seed(p.seed))
        calls = []
        def branch(x, t, c, sc):
            # sc and t.item() are not dual; the dual x is checked via the
            # next detached SC, avoiding keeping a forward AD wrapper alive.
            calls.append((t.item(), c, sc))
            return toy(x, t, c, sc)
        calibrate(p, branch, [(x0, .2, -.1)])
        sc = None
        for group in blocks(p):
            for i, t in enumerate(group):
                state = (1-t)*x0+t*z
                for _ in range(1 if len(group) == 1 else 2):
                    for cond in ([.2, -.1] if p.cfg(t) else [.2]):
                        time, c, prior = calls.pop(0)
                        self.assertAlmostEqual(time, t, places=6)
                        self.assertEqual(c, cond)
                        torch.testing.assert_close(prior, sc)
                if i % 2 == 0:
                    v = field(p, toy, .2, -.1, t, sc)(state, state.new_tensor(t))
                    sc = (state-t*v).clamp(-1, 1)
        self.assertFalse(calls)

    def test_archive_and_rejection(self):
        p = plan()
        x = torch.linspace(-1, 1, 52).reshape(13, 4)
        stats = calibrate(p, toy, [(x[:7], .1, -.1), (x[7:], .1, -.1)])
        self.assertEqual(stats.examples, 13)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'ems.pt'
            stats.save(path)
            loaded = EMS.load(path, p)
            torch.testing.assert_close(stats.tables, loaded.tables)
            for change in [dict(checkpoint_sha256='0'*64), dict(guidance=1.), dict(encoder='other'),
                           dict(calibration_sha256='f'*64), dict(grid=plan(9).grid), dict(seed=10)]:
                with self.assertRaisesRegex(ValueError, 'identity'):
                    EMS.load(path, replace(p, **change))
            loaded.tables[0][0, 0, 0] = math.inf
            with self.assertRaisesRegex(ValueError, 'invalid'):
                loaded.check(p)
        def other(*args):
            raise AssertionError('wrong checkpoint was called')
        other.checkpoint_sha256 = 'c'*64
        with self.assertRaisesRegex(ValueError, 'wrong checkpoint'):
            solve(p, other, x, .1, -.1, 'ems', ems=stats)
        with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, 'forward AD'):
            calibrate(p, toy, [(x, .1, -.1)])

    def test_switch_floor_and_endpoints(self):
        p = replace(plan(), grid=(1., .8, .75001, .75, .05, .04, .02, 0.))
        self.assertEqual([g[::3] for g in blocks(p)], [[1.], [.8], [.75001, .75], [.05, .04, .02]])
        # With only singleton blocks this must be just unclipped Euler, even
        # when the native clean head and the implied endpoint are different.
        p = replace(p, grid=(1., .81, .75, .03, 0.))
        x = torch.tensor([[.3]])
        def branch(x, t, c, sc):
            return (x-3)/t.clamp_min(.05) if t.item() < .05 else x*0
        out = solve(p, branch, x, 1, 0, 'velocity')
        torch.testing.assert_close(out, x-.03*(x-3)/.05)

    def test_fixed_first_order_recovers_rf_euler(self):
        # Converged quadrature; no substitution of an analytic Euler step.
        ts = [1/(1+math.exp(u)) for u in torch.linspace(-1., 1., 4097, dtype=torch.float64)]
        a, b = ts[0], ts[-1]
        x, v = .4, -.7
        for arm in ('x0', 'epsilon', 'velocity'):
            table = fixed(ts, arm)
            step = prepare(ts, table, 'cpu')
            f = (a*(x+(1-a)*v)-table[0, 0]*x)/(1-a)
            self.assertAlmostEqual(step.update(x, a, f).item(), x+(b-a)*v, places=6)

    def test_variable_ems_matches_global_integral_oracle(self):
        # Compare local rebasing to direct global prefix integration (Appendix C.1.2).
        p = replace(plan(k=5), grid=(1., .71, .63, .46, .29, .16, .08, 0.))
        _, ts = blocks(p)
        u = torch.tensor([lam(a) for a in ts], dtype=torch.float64)
        ell, s, bias = .3+u*.07, -.5+u*.12, .2*torch.sin(u)
        stats = EMS(p.key(), 3, [torch.stack((ell, s, bias), 1).unsqueeze(-1)])
        def primitive(v):
            return torch.tensor([torch.trapezoid(v[:i+1], u[:i+1]) for i in range(len(v))], dtype=u.dtype)
        L, S = primitive(ell), primitive(s)
        B = primitive(torch.exp(-S)*bias)
        E = torch.exp(L+S)
        def branch(x, t, c, sc):
            return x*.2+t+.1*c
        initial = torch.tensor([[.34]])
        for mode in ('none', 'pc2', 'pseudo3'):
            x = initial.item() + (ts[0]-1)*(.2*initial.item()+1.1)
            k = p.subdivisions
            previous = None
            gs = {}
            def update(i, start, corr):
                j = i+k
                sl = slice(i, j+1)
                delta = u[sl]-u[i]
                poly = gs[i]
                if i:
                    back = (gs[i]-gs[i-k])/(u[i]-u[i-k])
                if corr:
                    forward = (gs[j]-gs[i])/(u[j]-u[i])
                    poly = poly + forward*delta
                    if i and mode == 'pseudo3':
                        poly = poly + (forward-back)/(u[j]-u[i-k])*delta**2
                elif i:
                    poly = poly + back*delta
                integral = torch.trapezoid(E[sl]*(poly+B[sl]), u[sl])
                return (1-ts[j])*torch.exp(-L[j])*(torch.exp(L[i])*start/(1-ts[i])-integral)
            for i in range(0, len(ts)-1, k):
                t = ts[i]
                eps = x+(1-t)*(.2*x+t+.4)
                gs[i] = torch.exp(-S[i])*(t*eps-ell[i]*x)/(1-t)-B[i]
                if i and (mode == 'pseudo3' or (mode == 'pc2' and i >= 2*k)):
                    x = update(i-k, previous, True)
                previous, x = x, update(i, x, False)
            x = x-ts[-1]*(.2*x+ts[-1]+.4)
            result = solve(p, branch, initial, 1, 0, 'ems', ems=stats, corrector=mode)
            self.assertAlmostEqual(x.item(), result.item(), places=6)


if __name__ == '__main__':
    unittest.main()
