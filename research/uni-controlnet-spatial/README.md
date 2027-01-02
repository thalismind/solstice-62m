# Uni-ControlNet: shared spatial conditioning

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can one branch take an edge map, a rough colour map or both, and still tell a blank map from no map? **Yes, if we say which maps are present.** With the output links at zero, nothing changed. When we set a path by hand, a blank edge map changed the output even with the same rough map present. Rows with no maps stayed exactly as they were, even with a bias on every link.

**No model was trained, and no sprites were drawn or tested.** Random weights show what can happen, not what a trained network does. This is a wiring check on CPU: we ran the **actual decoder and control hooks** at a tiny size, without released weights. It doesn't tell us whether a network would learn to use those flags or follow two conflicting maps. Ordinary addition of separate controls remains the comparison, not something we beat here.

Three sister pages look at the same problem from other sides. [MIControlNet](../micontrolnet-balancing) shows a blank map changing the output of a toy branch; here we see it with the real hooks and weights set by hand. [MixDiffusion](../multicontrol-velocity) mixes the velocities of separate controls, and [MaxFusion](../maxfusion-variance) picks between their features. This page instead puts both maps into one branch.

**See also:** [AnyControl visibility](../anycontrol-visibility) checks which values of two overlapping maps are still right where one object covers another. [Cocktail](../cocktail-spatial-guidance) checks where an edit to the attention of one spot can spread. [UniControl routing](../unicontrol-routing) checks what one network that is told both tasks can do when two maps conflict.

## How it works

[Zhao and colleagues, *Uni-ControlNet: All-in-One Control to Text-to-Image Diffusion Models*](https://arxiv.org/pdf/2305.16322v3) concatenate seven local controls. Their shared extractor supplies a spatial scale and shift to normalized features at four resolutions of a copied encoder (§3.2, Fig. 3, Eqs. 3–4). They zero the channels of dropped conditions, with individual and group decisions (§3.3; §4 notes an exception for pose). Zero fill alone can't distinguish omission from a supplied all-zero map.

**Earlier work:** Park and others, [SPADE](https://arxiv.org/abs/1903.07291), set the scale and shift of normalized features at each position from a map. Zhang, Rao and Agrawala, [ControlNet](https://arxiv.org/abs/2302.05543), introduced the copied encoder with zero-initialized links, and add the outputs of several controls.

**Where ours differs.** We keep the shared extractor and the scale and shift, and change the rest:

| | Paper and [authors' code](https://github.com/ShihaoZhaoZSH/Uni-ControlNet) | This page |
|---|---|---|
| Missing map | zeros, without a flag | zeros, plus flags for "map present" and "pixel known" |
| No maps at all | zeros still go through the adapter | the row skips the adapter and adds nothing |
| Smaller grids | learned convolutions with stride 2 | 2×2 averages |
| Where it acts | inside the first block at each of four resolutions, so later blocks see the result | on three finished outputs of the copied encoder, side by side |
| Copied part | encoder and middle block | encoder only, without the core |
| Global image tokens | a second adapter | left out |

Our [adapter](uni_controlnet_spatial.py) has two fixed slots, in this order:

| Map | Values at 32×32 | Pixel known | Map present |
|---|---|---:|---:|
| Edge | 0–2: line, fill, reserved zero | 3 | 4 |
| Rough | 5–8: RGB, fill | 9 | 10 |

Numbers are channel indices. `pack` checks target and transform keys in order. Dropping a slot clears all its planes. A blank has known zeros. An unknown pixel has zero values and a clear validity bit, but doesn't erase the map's presence. These bits describe the input, not an output mask. We set the keep decisions explicitly, without sampling dropout (`draw_keep` in the adapter file could draw them; nothing here uses it).

A shared 3×3 convolution and SiLU read all 11 planes. Two successive 2×2 averages give the coarser grids. At each scale a zero-initialized projection followed by a bias-free convolution produces scale and shift. A separate zero-initialized link returns `link(GroupNorm(tap) × (1 + scale) + shift)`. GroupNorm has one group and no learned affine terms. Only rows with at least one present slot enter this modulation; the rest get zero residuals.

The [probe](uni_controlnet_decoder.py) uses the copied encoder in [Branch](../../solstice_control.py) with its ordinary map reader's last layer zeroed and its three links replaced by identities **on the fixture instance**. This gives the adapter real taps, not a second path for the map. This is our adaptation of the equations, not the authors' code or a checkpoint for [the usual ControlNets](../controlnet).

## What we measured

One seed (18), no subjects. Eight copies of one random input, pool and token sequence in one batch. We use [SolsticeGenerator](../../model.py) at 32×32, widths 8/16/24, one block each in the outer encoder, core and outer decoder, time 0.5 and velocity prediction. We give the normally zero output convolution random Xavier weights; otherwise every output would be zero regardless of the controls. The transformer blocks keep their usual starting weights, whose gates are zero, so **attention and the text tokens do nothing here**: the controls act through the convolutions only. The model stays frozen.

We compare against a forward without `Control`. We also record each input immediately before and after `Control.add`. That distinction matters: a change at 8×8 can already have changed the decoder half of a later fuse. We require the local addition to leave that half alone, and the target to equal its incoming value plus exactly **0.5 times** its link, in the site's precision.

| Return order | Shape per row | Actual addition, in reverse execution order |
|---|---|---|
| 0 | 8×32×32 | `fuse_32`, skip channels 8–15 only |
| 1 | 16×16×16 | `fuse_16`, skip channels 16–31 only |
| 2 | 24×8×8 | `up_16`, the whole core output |

**Positive control.** Open one link at a time, then all three. In channel zero we add the normalized tap, a shift and a bias of 0.25. The shift is SiLU of the following code, averaged after SiLU for smaller grids. Each edge flag contributes 1, each rough flag 4, edge line 1 and rough red 2. Other residual channels stay zero. These are diagnostic weights, not recommended strengths.

| Row | Edge | Rough | Code before SiLU | Final velocity with links open |
|---:|---|---|---|---|
| 0 | absent | absent | bypass | unchanged |
| 1 | blank | absent | 2 | changed |
| 2 | absent | blank | 8 | changed |
| 3 | blank | blank | 10 | changed, unlike either single map |
| 4 | unknown | blank | 9 | changed, unlike two blanks |
| 5 | blank | unknown | 6 | changed, unlike two blanks |
| 6 | dropped | dropped | bypass | unchanged |
| 7 | marker | marker | 10, or 13 on the marker | changed, unlike two blanks |

The marker occupies rows 4–7 and columns 12–15, aligned to all three grids. In FP32 we independently recompute each expected residual from the copied features and these codes. Differentiating the sum of velocity channel zero at (5, 13) over the batch reached all three output links even at initialization, but neither map. With all links open it reached the original edge values only on rows 1, 3, 5 and 7 and rough values only on 2, 3, 4 and 7. No optimizer step.

## Precision and results

**The adapter alone rejects FP16 and BF16 maps or taps.** The three inputs need not share a dtype under autocast. The fixture measures each site in the run without control, runs the copied branch and adapter in FP32 with autocast off, and casts each residual to its own destination type. Explicit low precision converts the model before we copy its encoder; converting back doesn't restore rounded weights. `Control.run` also casts maps to the input dtype first. This preserves our binary maps exactly but could round arbitrary colours.

| CPU setting | 32 / 16 / 8 input | Changed rows: initial / 32 / 16 / 8 / all | Max output change | Max gap to FP32 |
|---|---|---|---:|---:|
| FP32 | FP32 / FP32 / FP32 | 0 / 6 / 6 / 6 / 6 | 0.6401 | 0.0000 |
| BF16 | BF16 / BF16 / BF16 | 0 / 6 / 6 / 6 / 6 | 0.6289 | 0.0339 |
| FP16 | FP16 / FP16 / FP16 | 0 / 6 / 6 / 6 / 6 | 0.6396 | 0.0045 |
| BF16 autocast | BF16 / FP32 / FP32 | 0 / 6 / 6 / 6 / 6 | 0.6289 | 0.0373 |

Changed means at least one unequal velocity element relative to that setting's uncontrolled run. Both maxima use all links open and all rows: absolute difference from that same baseline, then from the controlled FP32 output. These are observations on one CPU, not tolerances or rates. All outputs were finite. A missing batch map, zero strength and removing the hooks also recovered the baseline exactly. We didn't test a sampler, independent strengths, trained controls or GPU precision.

## Run it

From this folder in the repository (tested at `c11c043`, Python 3.14.3, PyTorch 2.15.0, NumPy, Pillow and pytest). Only the repository's `model.py`, `solstice_control.py` and its [palette dependency](../../palette.py) are needed outside this folder. No downloads. Use a CPU build with FP16 and BF16 kernels. Floating-point maxima can vary with the build.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python uni_controlnet_decoder.py
python -m pytest --confcutdir=. -q .
```

The script prints the precision table. The [tests](test_uni_controlnet_decoder.py) also check the FP32 residual calculation, rejection of direct low-precision inputs and gradients through the decoder.
