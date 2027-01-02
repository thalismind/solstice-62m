# Graph-vector shading: transparent padding and gradient support

*Supplement to [Graph-vector shading](README.md). [CPU code](shading_padding.py) · [Results](padding-support.csv) · [Tests](test_shading_padding.py)*

Does adding transparent space just rescale the gradient? **It did with a complete transparent border, but not at the frame.** In the first case, weighting the shading loss by inverse canvas area restored its strength relative to the pixel loss. The combined gradient still shrank to a quarter of its original length. With the same edit against the frame, padding added an alpha gradient on a pixel that didn't exist before.

## Two placements of one tile

We made a 4 × 4 opaque tile with two light rows above two dark ones. We darkened the leftmost pixel of the second row and reduced its alpha. That pixel touches both the other shade and the transparent background. The only difference between fixtures is a one-column shift:

```text
One-pixel halo       Touching the frame
|.LLLL.              |LLLL.
|.xLLL.              |xLLL.
|.DDDD.              |DDDD.
|.DDDD.              |DDDD.
```

`|` marks the left edge of the 32 × 32 canvas, `.` transparency and `x` the edit. In straight RGBA on [−1, 1], each RGB channel is 0.5 for L and −0.5 for D. The edit changes each RGB channel from 0.5 to 0.25 and alpha from 1 to 0.5. Transparent pixels have RGB zero and alpha −1. The tile starts at row 14, column 1 or 0 (zero-based). Add 16 transparent pixels on every side of both target and edit. No resizing or new choice of edit.

## How it works

We use the [pixel baseline B](README.md#how-we-compared-the-edits) and [original shading losses](README.md#how-it-works). At `t = 1, zt = 0`, predicted velocity `v` is the negative of the edited image. All gradients are with respect to v. **Support** means the set of nonzero gradient entries, counting each channel at each position separately.

- B sums the weighted squared velocity errors and divides by `4HW`. The same errors have the same pixel weights here. Going from 32² to 64² divides `b = ∇B` by four.
- `J = (G + V)/2` combines the graph's colour steps and the vector term's silhouette, ink and inward profiles. Their averages depend on local contacts and profiles, not canvas area. With a complete halo the same comparisons involve the same variables, so `j = ∇J` stays fixed in tile coordinates.
- Compare `‖w j‖₂ / ‖b‖₂` with fixed `w = 1` and with `w = 32²/(HW)`. Take the norm **after** combining the shading gradients. The total gradient is `g = b + w j`.

We embedded the entire original gradient in the larger canvas with zeros around it (`E`). For the area weight we checked `‖4 g₆₄ − E(g₃₂)‖₂ / ‖g₃₂‖₂` over **all** channels and positions. Cropping to the original window would hide the failure below. The padded velocity must be independently differentiable in the new margin, not just a padded copy of a smaller variable.

## Results

Two deterministic synthetic fixtures, one edit each, no seeds. These are numerical checks, not sample estimates or visual judgements.

| Placement | Ratio at 32 | Fixed at 64 | Area-weighted at 64 | Total norm, 32 → 64 (area) | Support size, 32 → 64 | Full-field error |
|---|---:|---:|---:|---:|---:|---:|
| Halo | 30.984 | 123.936 | 30.984 | 0.01842 → 0.00460 | 23 → 23 | 0 |
| Frame | 27.928 | 123.936 | 30.984 | 0.01668 → 0.00460 | 22 → 23 | 0.4684 |

**Halo.** The fixed ratio quadrupled. The area weight restored the ratio and the direction, not the absolute step: `g₆₄ = E(g₃₂)/4`. A plain gradient step in velocity space at the same learning rate would be one quarter as long.

**Frame.** The silhouette loss still counts the left side of the edited pixel. Outside the frame it sees a transparent **constant**. After padding it sees the same value, but now that neighbour is a **variable**. The alpha jump has the same error in both cases. Only the second has a derivative on the outside.

Specifically, alpha is mapped to [0, 1], so the jump error is −0.25. The silhouette averages over 16 exposed sides. Because the clean estimate is `−v` and the jump is inside minus outside, the derivative of the jump with respect to the outside velocity is +0.5. Its contribution to the silhouette gradient is `2 × (−0.25) × 0.5 / 16`. J halves it to **−1/128**. This is the only extra entry, at padded row 31, column 15. It accounts for the entire rescaled mismatch. No scalar can add that entry to the smaller field.

This checks [padding with fixed art](prior-gradients.md#padding-without-changing-the-drawing), not transfer between native resolutions. [Repeating pixels](replication.md) is a different change again. Changing the drawing can change the contacts, perimeter and profiles. The area factor is a scale reference, not a training recommendation or evidence of better drawings.

## CPU replay

From the repository root with Python 3.10+, PyTorch, NumPy and pytest:

```sh
d=research/graph-vector-shading
python "$d/shading_padding.py"
python -m pytest -q "$d/test_shading_padding.py"
```

The script prints the [results table](padding-support.csv) as CSV. The tests compare floating-point results with rounding tolerance, check discrete counts exactly and locate the outside derivative. No input files or weights are needed to generate the results.

**Sources.** The fixtures and field comparison are our own. We used [the shading implementation](graph_vector_shading.py), [pixel weights](../../solstice_data.py) and [OKLab conversion](../../palette.py) following Björn Ottosson. See the [main page's credits](README.md#sources).
