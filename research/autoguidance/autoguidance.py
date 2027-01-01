"""Autoguidance (Karras et al. 2024) for the sampler in generate.py, which is unchanged.

The paper steers away from a weaker version of the same model instead of an empty prompt. Written for this model's
velocities, and added to ordinary guidance:

    v = v_empty + w (v_prompt - v_empty) + scale (v_prompt - v_weak)

The weak model sees the same noisy sprite, prompt and last estimate. It is either another checkpoint or, without one,
the same model with its looped 8x8 blocks run fewer times.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class FewerLoops:
    """The same weights with the looped middle blocks run `loops` times instead of the full number."""

    def __init__(self, backend, loops=1):
        if not 1 <= loops < backend.model.core_loops:
            raise ValueError(f"loops must be between 1 and {backend.model.core_loops - 1}")
        self.backend, self.loops, self.self_cond = backend, loops, backend.self_cond
        self.graphs = {}   # its own CUDA graphs: a recorded run keeps the number of loops it was recorded with

    def call(self, *inputs):
        model = self.backend.model
        full, model.core_loops = model.core_loops, self.loops
        graphs, self.backend.graphs = self.backend.graphs, self.graphs
        try:
            return self.backend.call(*inputs)
        finally:
            model.core_loops, self.backend.graphs = full, graphs


class Autoguided:
    """A backend for generate.sample that does all the guidance itself, so the sampler runs it as a one-pass model."""
    guided = True

    def __init__(self, backend, empty, weak, scale=1.0, window=(0.0, 1.0), cfg=True):
        if backend.guided:
            raise ValueError("autoguidance needs the Regular model: the others have their guidance built in")
        self.backend, self.empty, self.weak, self.scale, self.window, self.cfg = backend, empty, weak, scale, window, cfg
        self.device, self.self_cond = backend.device, backend.self_cond
        self.steps, self.sampler = backend.steps, backend.sampler
        self.runs = 0

    def call(self, x, t, condition, guidance, sc=None):
        v = prompt = self.backend.call(x, t, condition, guidance, sc)
        self.runs += 1
        if self.cfg and guidance != 1 and t <= 0.75 + 1e-5:
            empty = self.backend.call(x, t, self.empty, guidance, sc)
            v = empty + guidance * (prompt - empty)
            self.runs += 1
        if self.scale and self.window[0] - 1e-5 <= t <= self.window[1] + 1e-5:
            v = v + self.scale * (prompt - self.weak.call(x, t, condition, guidance, sc if self.weak.self_cond else None))
            self.runs += 1
        return v
