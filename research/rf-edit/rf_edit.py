"""RF-Inversion and RF-Edit for Solstice, written from the equations in the two papers.

    RF-Inversion  Rout et al. 2024, https://arxiv.org/abs/2410.10792  equations 8 and 15, algorithms 1 and 2
    RF-Edit       Wang et al. 2024, https://arxiv.org/abs/2411.04746  equations 10 to 14

Solstice's noisy sprite is x_t = (1 - t) * sprite + t * noise, and its velocity is dx/dt = noise - sprite. So both
directions follow the same velocity: t goes up from 0 to 1 to turn the sprite into noise, and down from 1 to 0 to draw.
At any t, the straight line from x to some noise has the velocity (noise - x) / (1 - t), and the straight line from a
sprite to x has the velocity (x - sprite) / t. RF-Inversion mixes the model's velocity with the first on the way up
(strength gamma) and with the second on the way down (strength eta).

The model and the sampling grid are generate.py's. model.py is unchanged: RF-Edit reads and replaces the attention
values with forward hooks.
"""
from contextlib import contextmanager, nullcontext

import torch

STACKS = {"encoder": "outer_encoder", "core": "bottleneck", "decoder": "outer_decoder", "pixel": "pix_blocks"}
GUIDANCE_BELOW = 0.75   # generate.py guides Regular only at this noise level and below


class Values:
    """The self-attention values (V) of one stack of blocks: record them in one run of the model, use them in another.
    Solstice repeats some blocks within a run, so every pass through a block is kept separately."""

    def __init__(self, model, stack):
        self.layers = [block.self_attn.qkv for block in getattr(model, STACKS[stack])]
        self.kept = {}

    @contextmanager
    def during(self, mode, t):
        """mode "record" or "use", for one run of the model at noise level t."""
        passes = {}

        def hook(layer, _, qkv):
            passes[layer] = passes.get(layer, 0) + 1
            key, size = (round(t, 6), layer, passes[layer]), qkv.shape[-1] // 3
            if mode == "record":
                self.kept[key] = qkv[..., 2 * size:].clone()
                return None
            return torch.cat([qkv[..., :2 * size], self.kept[key].to(qkv.dtype)], -1)
        handles = [layer.register_forward_hook(hook) for layer in self.layers]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


class Model:
    """The model's velocity at (x, t), and the estimate of the finished sprite it feeds back to itself."""

    def __init__(self, backend, guidance):
        self.backend, self.guidance, self.estimate = backend, guidance, None
        self.runs = 0

    def velocity(self, x, t, prompt, values=None, mode=None):
        self.runs += 1
        with values.during(mode, t) if values else nullcontext():
            return self.backend.call(x, t, prompt, self.guidance, self.estimate)

    def guided(self, x, t, prompt, negative, values=None):
        v = self.velocity(x, t, prompt, values, "use")
        if self.backend.guided or self.guidance == 1 or t > GUIDANCE_BELOW + 1e-5:
            return v
        other = self.velocity(x, t, negative, values, "use")
        return other + self.guidance * (v - other)

    def remember(self, x, t, v):
        if self.backend.self_cond:
            self.estimate = (x - t * v).clamp(-1, 1)


def integrate(x, levels, velocity, heun):
    """Follow velocity(x, t, step, second) through the noise levels. Heun averages the velocities at both ends of a
    step, except in the last one, where the straight line above would divide by zero."""
    for i, (a, b) in enumerate(zip(levels, levels[1:])):
        v = velocity(x, a, i, False)
        if heun and i < len(levels) - 2:
            v = (v + velocity(x + (b - a) * v, b, i, True)) / 2
        x = x + (b - a) * v
    return x


@torch.inference_mode()
def edit(backend, sprite, new, old, negative, noise, *, steps=None, guidance=4.0, gamma=0.5, eta=0.9, eta_steps=3,
         share_steps=0, share_in="core", report=None):
    """Redraw `sprite` [batch, 4, 32, 32] to the prompt `new`. `old` is the sprite's own prompt; the empty prompt also
    works. Prompts are encoded as generate.py's TextEncoder does, one row for each sprite.

    gamma      how hard the way up is pulled towards `noise`. 0: the model alone. 1: straight to the noise
    eta        how hard the way down is pulled back towards the sprite, in the first `eta_steps` steps
    share_steps, share_in
               RF-Edit: in the first `share_steps` steps, the self-attention of these blocks gets the values they had
               at the same noise level on the way up. 0 turns it off. RF-Edit alone is eta=0 with share_steps=5
    report     a dict that gets the number of model runs
    """
    levels = torch.linspace(1, 0, (steps or backend.steps) + 1).tolist()
    heun = backend.sampler == "heun"
    values = Values(backend.model, share_in) if share_steps else None
    up, down = Model(backend, guidance), Model(backend, guidance)

    def invert(x, t, step, second):
        v = up.velocity(x, t, old, None if second else values, "record")
        up.remember(x, t, v)
        return v if t == 1 else v + gamma * ((noise - x) / (1 - t) - v)      # RF-Inversion, equation 8

    def draw(x, t, step, second):
        v = down.guided(x, t, new, negative, values if step < share_steps else None)   # RF-Edit, equation 14
        if step < eta_steps and t > 0:
            v = v + eta * ((x - sprite) / t - v)                             # RF-Inversion, equation 15
        down.remember(x, t, v)
        return v

    x = integrate(sprite, levels[::-1], invert, heun)
    if values:
        invert(x, 1.0, None, False)   # the values at the noise itself, where drawing starts
    x = integrate(x, levels, draw, heun)
    if report is not None:
        report["model runs"] = up.runs + down.runs
    return x
