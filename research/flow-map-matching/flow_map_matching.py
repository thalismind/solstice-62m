"""Small, exact flow maps. Each map takes one vector and two scalar noise levels."""

import json

import torch
from torch.func import jacrev, vmap


def number(value, *, grad=False):
    return torch.tensor(value, dtype=torch.float64, device="cpu", requires_grad=grad)


POINTS = number([[0, 0], [1, -0.5], [-0.75, 0.25], [0.5, 1.25]])
B = number([[0.5, 0.25], [0, -0.25]])
K = number([0.3, -0.5])
EYE = torch.eye(2, dtype=B.dtype, device="cpu")
DOWN = [(1, 0), (0.875, 0.25), (0.4, 0.05), (0.05, 0.025), (0.5, 0.5 - 2**-30)]
TIMES = DOWN + [(s, t) for t, s in DOWN] + [(t, t) for t in (0, 0.025, 0.05, 0.5, 1)]
T, S = number(TIMES).repeat_interleave(len(POINTS), dim=0).T
C = POINTS.repeat(len(TIMES), 1)


def path(c, r, power):
    return c + r**power * (B @ c) + r * K


def origin(x, t, power):
    return torch.linalg.solve(EYE + t**power * B, x - t * K)


def field(x, t, power):
    return K + power * t ** (power - 1) * (B @ origin(x, t, power))


def interval(x, t, s, power):
    # Factored difference of powers, including at zero duration.
    scale = 1 if power == 1 else t + s
    return K + scale * (B @ origin(x, t, power))


def make_map(power, bias=0.0):
    if power not in (1, 2):
        raise ValueError("Only linear and quadratic paths have interval formulas here")

    def jump(x, t, s):
        step = s - t
        return x + step * interval(x, t, s, power) + bias * step**2 * (x + K)

    return jump


def direct(jump, c, e, t, s, *, block_inverse=False):
    """Both residuals in Eq. 3.17. Only the outer end slot gets the time partial."""
    y = c + s * (e - c)
    z = jump(y, s, t)
    if block_inverse:
        z = z.detach()
    tangent = jacrev(jump, argnums=2)(z, t, s)
    return tangent - (e - c), jump(z, t, s) - y


def differential(jump, velocity, x, t, s):
    """Eqs. 3.11 and 3.13. Form the full spatial Jacobian for these tiny maps."""
    spatial, start, end = jacrev(jump, argnums=(0, 1, 2))(x, t, s)
    lmd = end - velocity(jump(x, t, s), s)
    emd = start + spatial @ velocity(x, t)
    return lmd, emd


def split(jump, x, t, s, fraction=0.5):
    m = t + fraction * (s - t)
    return jump(jump(x, t, m), m, s)


def progressive(student, teacher, x, t, s):
    return student(x, t, s) - split(teacher, x, t, s).detach()


def loss(*terms):
    return sum(term.square().sum(-1).mean() for term in terms)


def peak(error):
    return error.detach().abs().amax().item()


def states(power, times=T):
    return vmap(lambda c, t: path(c, t, power))(C, times)


def geometry(power):
    jump = make_map(power)
    x = states(power)
    y = vmap(jump)(x, T, S)
    start, end = vmap(jacrev(jump, argnums=(1, 2)))(x, T, T)
    v = K + power * T[:, None] ** (power - 1) * (C @ B.T)
    u = vmap(lambda a, t, s: interval(a, t, s, power))(x, T, S)
    return {
        "identity": peak(vmap(jump)(x, T, T) - x),
        "diagonal": max(peak(start + v), peak(end - v)),
        "endpoint": peak(y - states(power, S)),
        "inverse": peak(vmap(jump)(y, S, T) - x),
        "composition": peak(vmap(lambda a, t, s: split(jump, a, t, s, 0.375))(x, T, S) - y),
        "wrong_sign": peak(x + (T - S)[:, None] * u - states(power, S)),
    }


def direct_probes():
    jump = make_map(1)
    e = C + C @ B.T + K
    tangent, cycle = vmap(lambda *args: direct(jump, *args))(C, e, T, S)
    y = states(1, S)

    def round_trip(a, t, s):
        return jump(jump(a, s, t), t, s)

    total = vmap(jacrev(round_trip, argnums=2))(y, T, S)
    skipped = vmap(jacrev(jump, argnums=2))(y, T, S)

    def translation(x, t, s):
        return x + (s - t) * K + (s - t).clamp_min(0).square() * number([0.25, 0])

    slope, offset = vmap(lambda c: direct(translation, c, c + K, number(1), number(0)))(POINTS)
    opposite = number([[-1, 0], [1, 0]])
    collision, _ = vmap(lambda c: direct(lambda x, t, s: x, c, -c, number(1), number(0.5)))(opposite)
    return {
        "derivative": peak(tangent),
        "cycle": peak(cycle),
        "total_instead": peak(total - (e - C)),
        "skip_inverse": peak(skipped - (e - C)),
        "translation_derivative_loss": loss(slope).item(),
        "translation_cycle_loss": loss(offset).item(),
        "translation_full_loss": loss(slope, offset).item(),
        "collision_mean": peak(collision.mean(0)),
        "collision_loss": loss(collision).item(),
    }


def curved_probes():
    jump = make_map(2)
    perturbed = make_map(2, 1 / 8)

    def v(x, t):
        return field(x, t, 2)

    def row(x, t, s):
        y = jump(x, t, s)
        dy = jacrev(jump, argnums=2)(x, t, s)
        lmd, emd = differential(jump, v, x, t, s)
        bad_l, bad_e = differential(perturbed, v, x, t, s)
        return {
            "lmd": lmd,
            "emd": emd,
            "wrong_state": dy - v(x, s),
            "wrong_time": dy - v(y, t),
            "wrong_sign": dy + v(y, s),
            "use_average": dy - interval(x, t, s, 2),
            "start_only": x + (s - t) * v(x, t) - y,
            "biased_lmd": bad_l,
            "biased_emd": bad_e,
            "biased_composition": perturbed(x, t, s) - split(perturbed, x, t, s),
        }

    return {key: peak(value) for key, value in vmap(row)(states(2), T, S).items()}


def gradients():
    x = states(2)
    e = C + C @ B.T + K

    def direct_loss(bias, block=False):
        jump = make_map(1, bias)
        return loss(*vmap(lambda *args: direct(jump, *args, block_inverse=block))(C, e, T, S))

    def lmd_loss(bias, block=False):
        def teacher(a, r):
            value = field(a, r, 2)
            return value.detach() if block else value

        jump = make_map(2, bias)
        return loss(vmap(lambda *args: differential(jump, teacher, *args)[0])(x, T, S))

    out = {}
    b = number(1 / 8, grad=True)
    h = 1e-5
    for name, objective in (("direct", direct_loss), ("lmd", lmd_loss)):
        value = objective(b)
        out[name] = {
            "loss": value.item(),
            "gradient": torch.autograd.grad(value, b)[0].item(),
            "blocked": torch.autograd.grad(objective(b, True), b)[0].item(),
            "central": ((objective(1 / 8 + h) - objective(1 / 8 - h)) / (2 * h)).item(),
        }
    q = number(0, grad=True)
    student, teacher = make_map(2, b), make_map(2, q)
    residual = vmap(lambda *args: progressive(student, teacher, *args))(x, T, S)
    gs, gt = torch.autograd.grad(loss(residual), (b, q), allow_unused=True)
    out["progressive"] = {"student": gs.item(), "teacher": None if gt is None else gt.item()}
    return out


def euler_errors(power):
    # Uniform descending Euler rule, not a call into a trainer or sampler.
    errors = []
    for steps in (1, 4, 16, 64):
        z = vmap(lambda c: path(c, 1, power))(POINTS)
        for left in range(steps, 0, -1):
            z = z - vmap(lambda x: field(x, left / steps, power))(z) / steps
        errors.append(peak(z - POINTS))
    return errors


def report():
    return {
        "rows_per_family": len(C),
        "linear": geometry(1),
        "curved": geometry(2),
        "direct": direct_probes(),
        "differential": curved_probes(),
        "gradients": gradients(),
        "euler_linear": euler_errors(1),
        "euler_curved": euler_errors(2),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
