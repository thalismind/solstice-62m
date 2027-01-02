# Graph-vector shading: measuring width and depth in source pixels

*Follow-up to [Pixel replication and shared gradients](replication.md). [CPU code](shading_width.py) · [Measurements](width.csv) · [Tests](test_shading_width.py)*

Turn every pixel of a sprite into a 2 × 2 block and its outline gets twice as thick. [The previous page](replication.md) showed that some losses then ask for a different correction, because they count pixels: one pixel of edge, one step inwards. Can we count in original pixels instead and get the same correction back?

**Yes, when every pixel is copied exactly.** Widen the edge rules by the enlargement factor and change how the inward comparisons are averaged.

**This only holds for exact copies.** A real sprite drawn at a larger size, 64 px for example, is not a copy of a smaller one: it has its own thin lines and details. We did not test any. **No model was trained or run, and no sprites were drawn.** The numbers come from small made-up panels on CPU and are not advice for training.

**Two ways to count depth.** An inward profile compares the first pixel inside an edge with the pixels behind it, in a straight line.

- **Full depth, reweighted:** keep every comparison, but divide by a smaller number so that the extra copies don't dilute the result.
- **Striding:** look only at every second pixel (every third at 3×) and skip the rest.

On exact copies both give the original correction. On new detail they differ: striding can miss an error completely.

## By hand

**A copy.** Three pixels in a line have lightness errors 0, 1 and 3. The original score is the mean of `(1−0)²` and `(3−0)²`: (1 + 9) / 2 = **5**. Doubled, the line is 0, 0, 1, 1, 3, 3.

- **Old rule:** five comparisons, (0 + 1 + 1 + 9 + 9) / 5 = **4**. Too small.
- **Full depth, reweighted:** the same sum divided by 6 − 2 = 4 gives **5**.
- **Striding:** pixels 0, 1, 3 give **5**.

**New detail.** Now six pixels with errors 0, 1, 0, 1, 0, 1, which no doubled line can have.

- **Striding:** every second pixel reads 0, 0, 0, so the score is **0**. Starting one pixel later reads 1, 1, 1: also **0**.
- **Full depth, reweighted:** (1 + 0 + 1 + 0 + 1) / 4 = **0.75**. The error is seen.

## Whose idea is what

| Part | From |
|---|---|
| Comparing values at wider spacings, or on every second, fourth or eighth pixel | Known, mainly from depth estimation. [DeMoN](https://arxiv.org/abs/1612.02401) (Ummenhofer et al.), Eq. 7, compares pixels 1, 2, 4, 8 and 16 apart at every position. [MiDaS](https://arxiv.org/abs/1907.01341) (Ranftl et al.), Eq. 11, adds up gradient errors at four scales; its [loss code](https://gist.github.com/dvdhfnr/732c26b61a0e63a0abc8a5d769dbebd0), by one of the authors, keeps every `step`-th pixel from the first one |
| Widely spaced samples leaving a grid pattern | Known for dilated convolutions: [Dilated Residual Networks](https://arxiv.org/abs/1705.09914) (Yu, Koltun and Funkhouser), §4 |
| Widening an edge mask with a larger square or cross | Standard image processing |
| The profile loss, its divisor `n − s` with separate votes for short lines, and the made-up panels | Ours. We did not find this divisor elsewhere, but it is simple counting, not a new kind of loss |

**This is not a fault in those losses.** They add several spacings together, including neighbouring pixels, so an alternating error still shows up. We tested one spacing alone.

## Exact copies

One made-up 12 × 12 panel has two grey fills, ink against the frame, a hole, a notch, a separate line and a lone pixel. We gave every RGBA entry a signed error, including the background. We repeated **both target and error** in aligned `s × s` blocks for `s = 2, 3`, rebuilding the masks and profiles from each target. No seeds, visual judgments or population estimates here or below.

The terms are those of the [previous page](replication.md#one-panel-six-paired-edits): B is the weighted pixel loss, O the extra outline weight, H the inward profiles, G the colour contacts, S the silhouette and I the ink steps.

As [before](replication.md#the-two-gradients-in-symbols), `r` is the velocity error and the clean estimate at `t = 1` is `target − r`. Let `g` be the gradient with respect to all independent entries of `r`. If copies move together, their derivatives **add**: `h = Rᵀg` for repeat operator `R`. The table gives **shared field error** `‖h − g₁₂‖₂ / ‖g₁₂‖₂` against the original term on the small panel, not a comparison of lengths.

| Term | 2× | 3× |
|---|---:|---:|
| B, weighted pixels | 24.13% | 31.14% |
| O, extra outline | 42.46% | 58.91% |
| H, inward profiles | 87.43% | 87.85% |
| T, combined | 15.95% | 19.03% |
| Od, outline widened by repeated erosion | 8.96% | 11.95% |
| Hlocal, changing only the depth divisor | 85.96% | 85.96% |
| **Bw, Ow, Hfull and Tfull**, each | **<0.00002%** | **<0.00002%** |

The errors are larger than on the previous page (87% for H, against 6% there) because this panel is different. It has a lone pixel and a one-pixel line. They had few or no votes before; after copying they get new votes that are all zero, which pulls the average down. The section on depth explains this.

`T = B + O + (G + S + I + H)/2` is a diagnostic sum. We left the [colour contacts G, silhouette jumps S and ink steps I](README.md#how-it-works) alone. `Tfull`, `Tfirst` and `Tphases` use Bw, Ow and the corresponding variant of H. Both strided versions of H and T also fell below 0.00002% on both copies.

### Width: a square and a cross

- **Bw:** look for a change of opacity anywhere in a square of radius `s`, on either side of the edge. Keep the [pixel weights](../../solstice_data.py#L415-L421) otherwise unchanged.
- **Ow:** add unit RGB weight only on opaque pixels with background within `s` steps **straight** up, down, left or right. As in the [outline rule](../../distill.py#L528-L532), outside the frame is background. We use the same target for both masks and turn the boost on; [distillation](../../distill.py#L885-L891) can use a different endpoint.

On a copy, each child sees exactly the corresponding source neighbourhood's opacity values. Both losses divide by the [number of channel entries](../../train_model.py#L1262), not the sum of weights. So each child gets `1/s²` of the original derivative. The weights matched exactly. Repeating a one-step erosion instead allows a turn around a corner: the resulting diamond reached diagonal gaps and marked 5 extra pixels at 2× and 15 at 3×.

### Depth: which rays get a vote?

Along a run of `n` fill pixels, H averages `(e₀ − eᵢ)²` for `i = 1…n−1`, where `e` is the error in OKLab lightness. Then it averages rays within each patch and patches with rays. A single pixel gives no comparison. **After copying, it can cast a zero vote.** At 2× the panel went from 40 voting rays in two patches to 116 in three. Only 80 in two patches had `n > s`.

**Hfull** is the full-depth rule. It keeps every pair. For `n > s`, divide the sum by `n−s` instead of `n−1`. Average these long rays within each patch, then average only patches with long rays. Separately add the shorter rays (`2 ≤ n ≤ s`) at their original fine weights: each ray mean divided by the number of all voting rays in its patch and the number of all voting patches. Hlocal keeps the original outer averages throughout, so zero votes still dilute the long rays.

Why it works: a source run of length `m > 1` becomes `n = sm`. The first `s−1` comparisons vanish, every other source comparison occurs `s` times, and `n−s = s(m−1)`. Each ray has `s` parallel copies. The short rays have zero loss and derivative on copies. Thus the loss agrees for every tied error on this geometry, so its shared derivative agrees wherever differentiable.

## What the stride misses

Both versions here are striding. **Hfirst** uses positions `0, s, 2s, …` on each ray. **Hphases** averages that score over starts `0…s−1`, each with its own origin. Skip sequences with fewer than two points and omit empty rays and patches. On copies each valid sequence reproduces the source. Yet at 2× the independent gradient length was 0.500 of the original for Hphases and 0.602 for Hfull.

On a nine-pixel bar, starting at either end with stride two visits only even offsets. Adding odd starts covers the bar without ever comparing odd to even.

Six **24 × 24 only** controls, assuming `s = 2`, with no small reference. We measured `p = ⟨g,r⟩/‖r‖₂` on independent outputs. Positive means a small step along `−g` reduces squared error. Each entry divides this projection by the original H or T projection on the **same** input.

| Error | Hfirst/H | Hphases/H | Hfull/H | Tfull/T |
|---|---:|---:|---:|---:|
| Erased dot at offset 4 | 2 | 1 | 1.143 | 1.015 |
| Erased dot at offset 5 | **0** | 1.333 | 1.143 | 1.015 |
| Alternating errors along the bar | **0** | **0** | 1.143 | 1.125 |
| Opposite errors on a two-pixel bar | **0** | **0** | 1 | 1 |
| Opposite blue errors on the frame edge | 0.918 | 0.617 | 1.119 | 1.002 |
| Missing edge pixel, alpha and nearby blue errors | 0.373 | 2.112 | 1.118 | 1.021 |

The alternating error is constant within each phase. The two-pixel bar has no second sample. The zeros are **entire H gradients**, not cancellations in the projection. Pixel losses still responded: both strided sums retained 12.43% and 1.55% of T's projection respectively. Conversely, the opposite edge errors cancelled in the block sums for Bw and Ow despite nonzero independent gradients. At the cut, widening the outline reached a blue error two pixels away that O missed.

**Not a guarantee about detail.** Tfull's raw projection never fell here, but after normalizing each gradient to unit length the alternating case fell to 0.992 of T. A run just above the cutoff gets divisor 1. Neither the strength nor the direction on an independently drawn sprite follows from the copy identity. This is not a rule for choosing `s` from the canvas size, a test of sprites drawn at a larger size, or a training result.

## CPU replay and sources

From the repository root with Python 3.10+, PyTorch, NumPy and pytest:

```sh
d=research/graph-vector-shading
python "$d/shading_width.py" > width-results.csv
python -m pytest -q "$d/test_shading_width.py"
```

The [table](width.csv) has nine inputs × 14 terms. `output` and `shared` are L2 norms of `g` and `h`; `detail` is `‖g − Rh/s²‖₂`, the part that cannot be shared. Field errors are fractions, blank without a pair. The script checks float64 block sums against float32 differentiation through repeat on CPU.

We used the [target stencil and loss reductions](graph_vector_shading.py) and [OKLab conversion](../../palette.py#L63-L71) from the [original checks](replication.md#sources-and-related-work). The width and depth checks are ours. The [table above](#whose-idea-is-what) lists the closest known losses. We read them but did not run or port their code. Other related work, also not run:

- Hoogeboom, Heek and Salimans, [Simple diffusion](https://arxiv.org/abs/2301.11093), §3.2, evaluate losses at downsampled resolutions. We never downsample the prediction.
- Du et al., [DemoFusion](https://arxiv.org/abs/2311.16973), §3.4, discuss independent paths in dilated sampling. Their [code](https://github.com/PRIS-CV/DemoFusion/blob/6aa190a850da11a5f07627b13942471b1d85b6ec/pipeline_demofusion_sdxl.py#L1206-L1240) uses all 2D offsets and Gaussian filtering for denoising. Our stride comparison uses unfiltered 1D lightness errors, not their sampler.
