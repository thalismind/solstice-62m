"""One synthetic 32² row. No model or data dependencies. All arrays are channel-first."""

from dataclasses import dataclass

import numpy as np

GRID = (32, 32)
WIDTH = {"edge": 3, "rough": 4}


@dataclass(frozen=True)
class Scene:
    key: tuple[str, str, str]  # target, view, front layer
    sources: dict[str, np.ndarray]  # A, B, composite
    owner: np.ndarray  # 0 clear, 1 A, 2 B

    @property
    def target(self):
        return self.sources["composite"]


def compose(name, view, a, b, *, front):
    if front not in ("A", "B"):
        raise ValueError("require explicit front layer A or B")
    for rgba in (a, b):
        if rgba.shape != (4, *GRID) or rgba.dtype != np.float32:
            raise ValueError("expected float32 RGBA on native grid")
        if not np.all((rgba >= 0) & (rgba <= 1)) or not np.isin(rgba[3], [0, 1]).all():
            raise ValueError("expected finite unit values and binary opacity")
        if rgba[:, rgba[3] == 0].any():
            raise ValueError("clear pixels must have zero RGB")
    layers = {"A": a, "B": b}
    owner = np.zeros(GRID, np.uint8)
    target = np.zeros_like(a)
    for label in (("A", "B") if front == "B" else ("B", "A")):
        img = layers[label]
        inside = img[3] == 1
        owner[inside] = 1 if label == "A" else 2
        target[:, inside] = img[:, inside]
    return Scene((name, view, front), {**layers, "composite": target}, owner)


def neighbors(x):
    """Four axial neighbors; beyond the canvas is clear."""
    padded = np.pad(x, [(0, 0)] * (x.ndim - 2) + [(1, 1), (1, 1)])
    for y, x0 in ((0, 1), (2, 1), (1, 0), (1, 2)):
        yield padded[..., y:y + 32, x0:x0 + 32]


def edge(rgba):
    fill = rgba[3]
    line = np.zeros(GRID, bool)
    for other in neighbors(rgba):
        line |= np.any(rgba != other, axis=0)
    return np.stack((line & (fill == 1), fill, np.zeros_like(fill)))


@dataclass(frozen=True)
class Cue:
    key: tuple[str, str, str]
    source: str
    values: np.ndarray
    known: np.ndarray  # availability of extracted values, not layer opacity


def extract(scene, source, kind):
    if kind not in WIDTH:
        raise ValueError("unknown slot")
    rgba = scene.sources[source]
    # Isolated clear pixels have no claim about the other layer. A composite
    # annotation, by contrast, can assert that a pixel really is transparent.
    known = np.ones(GRID, bool) if source == "composite" else rgba[3] == 1
    return Cue(scene.key, source, edge(rgba) if kind == "edge" else rgba.copy(), known)


def _validate(scene, cue, kind):
    if cue.key != scene.key or cue.source not in scene.sources:
        raise ValueError("target, view, order or source mismatch")
    if cue.values.shape != (WIDTH[kind], *GRID) or cue.values.dtype != np.float32:
        raise ValueError("wrong value grid, width or dtype")
    if cue.known.shape != GRID or cue.known.dtype != bool:
        raise ValueError("expected native boolean validity")
    if not np.isfinite(cue.values[:, cue.known]).all():
        raise ValueError("nonfinite supplied value")


def check_registration(scene, cue, kind):
    """Fixture-only oracle before gating, including hidden pixels. Not an aligner."""
    _validate(scene, cue, kind)
    ref = extract(scene, cue.source, kind)
    if (cue.known & ~ref.known).any() or not np.array_equal(
        cue.values[:, cue.known], ref.values[:, cue.known]
    ):
        raise ValueError("known samples disagree with registered source")


def pack(scene, policy, *, edge=None, rough=None):
    """Return [11,32,32]: each optional slot has values, validity, presence."""
    if policy not in ("overlay", "center", "stencil"):
        raise ValueError("unknown policy")
    result = np.zeros((11, *GRID), np.float32)
    for kind, cue, start in (("edge", edge, 0), ("rough", rough, 5)):
        if cue is None:
            continue
        _validate(scene, cue, kind)
        valid = cue.known.copy()
        if cue.source != "composite":
            code = 1 if cue.source == "A" else 2
            valid &= scene.sources[cue.source][3] == 1
            if policy != "overlay":
                valid &= scene.owner == code
            if policy == "stencil" and kind == "edge":
                # An adjacent foreign owner can change even a visible line bit.
                foreign = (scene.owner != 0) & (scene.owner != code)
                for near in neighbors(foreign):
                    valid &= ~near
        end = start + WIDTH[kind]
        result[start:end] = np.where(valid, cue.values, 0)
        result[end] = valid
        result[end + 1] = 1
    return result
