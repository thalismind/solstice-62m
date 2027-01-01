# Graph-vector shading: unsigned profiles across traced seams

*Supplement to [Graph-vector shading](README.md). [Code](traced_seam_profiles.py) · [CPU tests](test_traced_seam_profiles.py) · [Inputs](prior_subset.csv) · [Geometry](seam_geometry.csv) · [Per sprite](seam_sprites.csv) · [Per edit](seam_edits.csv)*

**Can a loss see where two shade bands meet, how far apart they are and where one ends?** The unsigned profiles changed on every tested edit. But a positive loss didn't always mean a useful gradient. On 231 of 1,956 spacing edits the auxiliary gradient opposed the correction. Splitting the weight with local ramp means reduced that count to 54, but also reduced the median projection along the correction. These are responses to edits, not evidence of better drawings.

## How it works

The [earlier vector term V](README.md#how-it-works) compares **signed** differences on inward rays from individual pixel sides, with separate silhouette and ink terms. This is a different loss **U**. It traces connected internal seams and samples **unsigned** lightness steps on both sides. No silhouette or ink term, no swatch identity in the profiles. Geometry is fixed from the detached target; only the predicted colours receive gradients.

1. Use the [local ramp patches](prior-gradients.md#erasing-one-pixel-peaks). Link visible four-neighbours with OKLab lightness L ≥ 0.2 and chroma distance ≤ 0.065. Keep patches with at least two shades and no tied L between distinct swatches.
2. Trace ridges on the cell boundaries. A side's `|ΔL|` must be positive and strictly greater than each available parallel step immediately before and after it across the seam in the same patch. Join sides at corners of degree two, stop at junctions and omit isolated sides.
3. At each segment midpoint take the normal to the chord spanning that segment and its available neighbours along the path. Skip normals tangent to the segment. Walk both ways to the patch boundary, stopping at exact corner hits to avoid choosing between cells. Record each cell crossing's distance in pixels. At a free end continue the last segment straight for one more cell if both sides are in the patch. Sample this extra station with the terminal normal.
4. At each crossing square the difference between predicted and target `|ΔL|`. Average over crossings within a station, stations within a path and paths within the sprite. Empty support contributes zero. Each crossing has a fixed location: moving an edge can change the profile even if its magnitude stays the same. The distances and tip contrast drops below describe the probes, not separate fitted loss weights.

Compare **B + U** with **B + (U + R)/2**. R averages squared errors in signed OKLab steps between successive local shade means, equally over steps then ramps. It's not the original contact graph G. Both terms stay within the same inferred patch boundaries. The pixel baseline B retains ink and alpha supervision.

## Two probes

We used the same [35 SFW native 32 × 32 PNGs](prior-gradients.md#inputs-and-baseline), one Regular draw per prompt with seed given by filename. This is a selected sample. For each probe we copied RGB within one patch and kept alpha fixed. We kept the first instance of each distinct edit per sprite and excluded duplicates of the previous peak erasures. All medians below are over per-sprite medians. Neither probe selects by loss.

- **Spacing.** Where the seam crossing is a strict interior maximum of the sampled contrast profile, measure the distance to the nearest other strict interior maximum on each available side. Copy the farther cell's colour over the nearer at that second edge. Measure the new nearest gap on the same side, without retracing. The nearest maximum moved closer in 960 edits and farther away in 565. In 242 cases the central maximum disappeared; in 189 the central maximum remained but the secondary one disappeared. All four outcomes count. Median starting gap: 2.179 px.
- **Ending.** Measure `|ΔL|` at the terminal side minus `|ΔL|` one side beyond it. Where positive, extend the band by copying the terminal cell pair to the next pair. Median starting drop: 0.06054 L. Every tested drop became zero by construction. This is a local fade proxy, not an annotated band ending.

All 35 sprites had paths. Of 7,009 ridge sides, 2,513 were isolated. The rest gave 1,456 paths with 5,089 stations, including 3,010 oblique on-path stations and 593 continuations. The paths stopped at 1,576 junction ends or 743 clipped ends. There were 2,180 candidate gaps and 506 fading tips; deduplication removed 224 proposals. One sprite had neither eligible edit.

## Results

At `t=1, zt=0` the velocity error is `e = target − edit`. B is the mean of `channel_weights(target) × e²` over 4×32×32 elements. For each total loss, gain is `∇loss·e / (∇B·e)` in velocity space. B alone gives 1. Below 1 the auxiliary opposes the baseline along e; below 0 even the combined gradient does. Other energy is the fraction of total squared gradient on unchanged pixels. We subtracted gains **before** taking either median. Counts are totals.

| Probe | Sprites | Edits | Gain unsigned / joint | Paired joint − unsigned | Other energy unsigned / joint | Gain < 1 unsigned / joint | Gain < 0 unsigned / joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spacing | 34 | 1,956 | 1.689 / 1.613 | −0.132 | 13.81% / 7.96% | 231 / 54 | 13 / 1 |
| Ending | 34 | 506 | 1.840 / 1.738 | −0.117 | 8.14% / 5.60% | 13 / 1 | 2 / 0 |

For each probe, the median paired difference favoured joint on 9 sprites, tied on none and favoured unsigned on 25 (9/34 = 26.5%; descriptive 95% Wilson interval 14.6–43.1% assuming independent sprites). Both auxiliary gradients were nonzero on every edit. Three spacing edits gave gain exactly 1 in both arms. Multiple edits on one sprite are dependent and the selection isn't representative.

**Limits.** Unsigned steps cannot distinguish contrast reversal. PyTorch's derivative of `abs` at zero is zero, so flattening a crossing can leave its own penalty with no slope there. Other crossings may still respond. A new nearest maximum may belong to a different band. Noise can create ridges; a patch can combine materials or split one surface. Weighting paths equally gives short traces substantial influence. Adding R also halves U's coefficient; larger gains or smaller off-site energy aren't quality scores. No training, new sampling, blind ratings or resolution comparison.

## CPU replay

From the repository root, use Python with PyTorch, NumPy, Pillow and pytest. Recorded: Python 3.14.3, PyTorch 2.15.0 on CPU, NumPy 2.5.5 and Pillow 13.0.0. Use a fresh output directory. The script checks the manifest, PNG hashes and sizes before scoring. No weights or redraw required.

```sh
set -e
d=research/graph-vector-shading
python -m pytest -q "$d/test_traced_seam_profiles.py"
rev=5a966319e1dcf13e8a175aa19103425f266693d7
base=https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1224-dataset
mkdir seam-inputs
tail -n +2 "$d/prior_subset.csv" | while IFS=, read -r png pixel sha; do
  curl -fsSL --retry 2 --max-time 30 "$base/resolve/$rev/data/train/$png" -o "seam-inputs/$png"
done
python "$d/traced_seam_profiles.py" seam-inputs seam-replay
for f in seam_geometry.csv seam_sprites.csv seam_edits.csv; do diff -u "$d/$f" "seam-replay/$f"; done
```

Rounding may vary by platform. JSON records preserve vertices, stations, crossing offsets, tips and edits. Indices are zero-based, pixels row-major; `copies` lists destination/source pairs. `before` and `after` are distances in pixels or drops in L; blank `after` means a missing maximum. `zero` counts zero auxiliary gradients, `opposed` counts gains below 1. Empty count fields in geometry mean zero; absent medians are undefined.

**Sources.** Our tracing, loss and edits build on the [prior loader and patch means](prior_gradients.py), [OKLab conversion](../../palette.py) and [channel weights](../../solstice_data.py). See the [main credits](README.md#sources) and [pinned public PNG source](prior-gradients.md#sources). The offline tests use [00629.png](00629.png) from that subset.
