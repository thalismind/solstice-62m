"""Two or more nets in one drawing. Three ways to put them together:

  sum         nothing to do: load both nets on the model and give each its map and strength. Each adds its features at the
              same three places, so the model reads their sum. This is section 3.4 of the ControlNet paper,
              https://arxiv.org/abs/2302.05543 ("Composing multiple ControlNets")
  Velocities  each net draws by itself at every step, and the steps they would take are put together, as in
              research/multicontrol-velocity. Costs one model run for each net and one without a net
  MaxFusion   at every position, the mean of the two nets' features where they agree, and one net's where they don't.
              From Nair, Valanarasu and Patel, https://arxiv.org/abs/2404.09977, equations 2 to 5. Theirs also feeds the
              result back into the nets' next layers; here only what reaches the model is merged

    pose, rough = load(model, "pose.safetensors"), load(model, "rough.safetensors")
    pose.map, pose.strength, rough.map, rough.strength = stick_figure, 1.0, placeholder, 1.2
    sample(backend, ...)                                            # the sum
    sample(Velocities(backend, [pose, rough], [0.5, 0.5]), ...)     # the average of the velocities
"""
import sys
from pathlib import Path

import controlnet as C
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multicontrol-velocity"))
from multicontrol_velocity import mixed_velocity  # noqa: E402


class Velocities:
    """A backend for generate.sample: v = v(no net) + the sum of gain * (v(net) - v(no net)), from
    research/multicontrol-velocity. The sampler asks for the prompt and the empty text one after the other, so each is mixed
    with its own "no net", and guidance comes after that."""

    def __init__(self, backend, controls, gains):
        self.backend, self.controls, self.gains = backend, controls, gains

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def call(self, x, t, condition, guidance, sc=None):
        maps = [c.map for c in self.controls]

        def predict(x, t, arm, guidance, sc, only):
            for i, control in enumerate(self.controls):
                control.map = maps[i] if i == only else None
            return self.backend.call(x, t, condition, guidance, sc)
        try:
            return mixed_velocity(predict, x, t, self.gains, guidance=guidance, distilled=True, sc=sc)
        finally:
            for control, m in zip(self.controls, maps):
                control.map = m


def maxfusion(a, b, same=0.7):
    """Two nets' features [B, C, H, W] -> one, position by position."""
    alike = torch.cosine_similarity(a, b, dim=1)[:, None] >= same
    spread = [v.std(1, keepdim=True) for v in (a, b)]
    first, second = (s / s.sum((2, 3), keepdim=True).clamp(min=1e-12) for s in spread)   # each net against its own average
    return torch.where(alike, (a + b) / 2, torch.where(first >= second, a, b))


class MaxFusion(C.Control):
    """Takes the place of two nets that are already on the model; remove() puts them back."""

    def __init__(self, model, controls, same=0.7):
        self.controls, self.same = controls, same
        for control in controls:
            control.remove()
        self.hook(model)

    def run(self, model, args, kwargs):
        for control in self.controls:
            control.run(model, args, kwargs)
        found = [[v * c.strength for v in c.features] for c in self.controls if c.features is not None]
        self.features, self.strength = None, 1.0
        if found:
            self.features = found[0] if len(found) == 1 else [maxfusion(a, b, self.same) for a, b in zip(*found)]

    def remove(self, model=None):
        super().remove()
        for control in self.controls:
            control.features = None
            if model is not None:
                control.hook(model)
