# Graph-vector shading: gradient normalization and local ramps

*Supplement to [Graph-vector shading](README.md). [CPU code](prior_gradients.py) · [Tests](test_prior_gradients.py) · [Inputs](prior_subset.csv)*

**Does adding transparent space change the balance between shading and pixel losses?** Yes. Padding a 32 px sprite to 64 px quadrupled the ratio of their gradient norms. Scaling the shading term by inverse canvas area cancelled that change.

**Does a local shade ramp give a stronger signal than a whole-sprite palette when a bright pixel disappears?** Usually not here. The whole-sprite signal was stronger along the error direction on 33 of 35 sprites by median paired difference. The local signal stayed inside the estimated patch, but missed every one-pixel patch. The pixel loss still covered those edits.

These are two different probes, not a comparison of trained models. Neither tells us which drawing looks better.

## Inputs and baseline

We used 35 distinct native 32 × 32 PNGs from the [Solstice 1.0 Regular priors](https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1224-dataset/tree/5a966319e1dcf13e8a175aa19103425f266693d7), by thalismind (Apache-2.0). The [fixed list](prior_subset.csv) gives each filename, padding probe and SHA256. All 35 public files matched the original inputs byte for byte. The filename number is the seed, one draw per prompt. This was an object-focused, SFW selection by prompt, hash order and manual review before scoring, not a random sample. Repeated edits on one sprite aren't independent trials.

Both probes use the [same baseline B](README.md#how-we-compared-the-edits): binary alpha, zero hidden RGB in [−1, 1], `t = 1`, `zt = 0`. For target `x` and edit `y`, velocity error `e = x − y`. B averages `channel_weights(x) × e²` over `4HW` elements. All gradients below are with respect to predicted velocity. The ramp code computes `∇B = 2 × channel_weights(x) × e / (4HW)` directly.

## Padding without changing the drawing

Take one pixel belonging to exactly one swatch-pair group of the [contact graph G](README.md#how-it-works). We chose the site by hash without scoring it. `padding_pixel` pins the zero-based row-major index; `00349.png` had no eligible site (`-`). Increase blue by 0.125 if negative, otherwise decrease it by 0.125. Repeat on the same pixel after adding 16 transparent cells on each side. No scaling, redrawing or site reselection.

For `J = (G + V)/2`, where V checks contours, ink and inward profiles, measure `‖w∇J‖₂ / ‖∇B‖₂`. The numerator uses the **combined gradient**, not the average of two norms. Here are the medians for the same 34 pairs ([all measurements](padding.csv)). A is the opaque pixel count.

| Weight w | Original 32 | Padded 64 |
|---|---:|---:|
| Fixed: 1 | 0.3952 | 1.5809 |
| Canvas: 1024 / (HW) | 0.3952 | 0.3952 |
| Occupancy: 1024 A / (100 HW) | 1.4624 | 1.4624 |

B's denominator grew fourfold. The contacts and profiles didn't change. For each corrected weight, four times the padded gradient of `B + wJ` matched the original gradient embedded in the larger canvas (maximum relative L2 error zero over the **entire** field). Both corrections include the same inverse area factor. This control can't distinguish them when A stays fixed. The anchors 32² and 100 are reference scales, not tuned training coefficients. **Padding is not a second native resolution.**

## Erasing one-pixel peaks

Use the unpadded originals. Consider visible non-ink pixels (target OKLab lightness at least 0.2). A peak must have a side neighbour in this set and be strictly lighter than every such neighbour. Replace its RGB with the lightest neighbour's RGB, breaking ties by earliest row-major position. Keep alpha. This includes small colour fluctuations and some material boundaries, misses flat tops and doesn't identify intentional glints.

The original G compares signed steps at individual contacts. **Neither alternative below is G.** Each node averages the predicted minus target OKLab vectors at its target swatch. For each dark-to-light edge, square the L2 norm of the difference between those means. Only the detached target defines membership.

- **Global:** one node per exact swatch across the sprite. Count side contacts between swatches of different lightness, even across patches. Weight each edge by its share of all such contacts.
- **Local:** link side neighbours within 0.065 in the OKLab `(a, b)` plane. Within each connected patch, order swatches by lightness and compare successive means even when the swatches don't touch. Average equally over steps, then over ramps. Omit single-shade patches and patches with tied lightness between distinct swatches.

For each auxiliary L, take `g = ∇(B + L)`. Gain is `g·e / (∇B·e)` (baseline alone = 1). Cosine compares g with e. Other energy is the fraction of `‖g‖₂²` on unchanged pixels. Take medians over peaks within a sprite, then across sprites. Counts below are totals, not medians.

| All 2,024 peaks on 35 sprites | Global | Local |
|---|---:|---:|
| Gain | 2.083 | 1.377 |
| Cosine | 0.889 | 0.954 |
| Other energy | 10.46% | 6.00% |
| Peaks with gradient outside the estimated patch | 450 | 0 |
| Peaks with zero auxiliary gradient | 0 | 81 |

Subtracting **local minus global gain per peak** before either median gives −0.475. Local was higher on 2 sprites, tied on 0 and lower on 33 ([per-sprite results](ramps.csv)). The donor lay outside the estimated patch in 112 edits. The 81 local misses were exactly the singleton patches. We kept them in the comparison: baseline alone can give a cosine of one.

Local confinement follows from the construction, not from evidence that the inferred patches match materials. Grouping, edge selection and weighting change together. A larger gain can reflect loss scale alone, and gradients on other pixels aren't necessarily harmful.

## Replay on CPU

From the repository root, use Python 3.10+ with PyTorch, NumPy, Pillow and pytest. The recorded CPU replay used PyTorch 2.15.0, NumPy 2.5.5 and Pillow 13.0.0. Fetch only the listed PNGs, not fresh draws. No model weights or login required.

```sh
set -e
d=research/graph-vector-shading
rev=5a966319e1dcf13e8a175aa19103425f266693d7
base=https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1224-dataset
mkdir prior-inputs
tail -n +2 "$d/prior_subset.csv" | while IFS=, read -r png pixel sha; do
  curl -fsSL --retry 2 --max-time 30 "$base/resolve/$rev/data/train/$png" -o "prior-inputs/$png"
done
python "$d/prior_gradients.py" replay prior-inputs prior-replay
python -m pytest -q "$d/test_prior_gradients.py"
```

`replay` verifies all hashes and sizes before scoring. Use a new output directory. Compare its `padding.csv` and `ramps.csv` with the files here; floating-point rounding can vary by platform. It also writes `peaks.csv` with each edit, donor, patch size and response. `spread` counts nonzero outside-patch responses and `zero` counts zero auxiliary gradients. The offline tests use [00629.png](00629.png), an unchanged file from the same release.

### Separate size diagnostic, no reported result

The inputs above don't supply independent 16, 32 and 64 px drawings of the same subject. With your own such SFW PNGs, run:

```sh
python research/graph-vector-shading/prior_gradients.py sizes small.png medium.png large.png
```

This checks dimensions without resizing. `free` chooses an eligible contact site per size by hash. `matched` requires the same incident degree, swatch-pair contact count and RGB weight across all three, with no fallback. The hash uses the middle filename stem, so keep it fixed. Each JSON line gives available rows and, for complete triples, max/min gradient ratios (`null` for nonpositive minima). Even matched contacts can differ in position, colour, patch count and profile geometry. The tool cannot verify that drawings are native.

## Sources

The two diagnostics are our own. They reuse [graph and vector losses](graph_vector_shading.py), [OKLab conversion](../../palette.py) and [pixel weights](../../solstice_data.py); see the [main page's credits](README.md#sources). The [dataset card](https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1224-dataset/blob/5a966319e1dcf13e8a175aa19103425f266693d7/README.md) documents the native draws and seeds.
