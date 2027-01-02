# Cocktail: spatial guidance in cross-attention

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can we make one part of the decoder pay more attention to one text token? **Yes at that layer, but the change can reach other pixels.** On a small, randomly initialized Solstice, biasing a single query changed the predicted velocity through both the 16×16 decoder and the 32×32 pixel blocks. Closing the corresponding attention gate stopped the change. Copying attention from a control branch took a different route: it could bypass all three zeroed control links.

**No model was trained, and no sprites were drawn or tested.** This is a CPU check of which paths exist in a tiny network with random weights, **not** a test of prompt following or of Cocktail's trained model. It uses no downloaded weights and no text encoder.

Three words used below. An attention **gate** is the learned number that multiplies a block's cross-attention before it is added; zero means the attention has no effect. A control **link** is the last convolution of the control branch before its features are added to the decoder; zero means the branch has no effect that way. A **bias** is a number added to one attention score before softmax.

Our local bias differs from Cocktail's printed rule. Neither edit is a feature of [generate.py](../../generate.py); its ordinary [ControlNet](../controlnet) adds scaled features. That remains our reference.

**See also, on combining controls:** [MixDiffusion](../multicontrol-velocity) mixes the velocities of separate controls, [MaxFusion](../maxfusion-variance) picks between their features, [MIControlNet](../micontrolnet-balancing) balances features and blank maps, [Uni-ControlNet](../uni-controlnet-spatial) puts all maps into one branch, and [AnyControl visibility](../anycontrol-visibility) checks maps that overlap. [UniControl routing](../unicontrol-routing) checks what one network that is told both tasks can do when two maps conflict.

## What Cocktail says

Minghui Hu, Jianbin Zheng, Daqing Liu, Chuanxia Zheng, Chaoyue Wang, Dacheng Tao and Tat-Jen Cham, [*Cocktail: Mixing Multi-Modality Controls for Text-Conditional Image Generation*](https://arxiv.org/pdf/2306.00964v1), separate **learning to combine controls** from **editing attention while sampling**. We checked the v1 equations and read the [authors' public code](https://github.com/mhh0318/Cocktail/tree/5be1099) (revision `5be1099`), but didn't run it.

| Part | Whose |
|---|---|
| One branch for several maps, ControlNorm, Eqs. 1–8 | The paper's. We didn't build or train the branch or ControlNorm; we only checked the arithmetic of Eqs. 2 and 6–8 on tiny examples |
| Adding a mask to the attention scores inside softmax | [Paint-with-words](https://arxiv.org/abs/2211.01324) in eDiff-I (§4.3), which the Cocktail paper cites. We use it without their noise-dependent weight |
| Copying one attention column from the branch | The paper's Eq. 8, in our simplified version: no mask terms, one layer, random weights |
| The test with gates, links and one marked pixel in Solstice | Ours |

**Training (§3.1, Fig. 3, Eqs. 1–4, Appendix A).** One trainable branch takes several kinds of maps alongside frozen Stable Diffusion 2.1. ControlNorm uses the combined signals to produce a scale and shift for features standardized across channels at each position. The objective is latent noise prediction. Results aren't uniformly better: in the authors' Table 1, adding ControlNorm raises segmentation mIoU from 32.66 to 33.27 but worsens sketch L2 from 7.18413 to 7.28929. Those are their point estimates, not scores for spatial guidance or Solstice.

Zeroing the affine corrections in Eq. 2 leaves `(1 + 0) × standardize(x) + 0`, **not generally `x`**. At one pixel `[2, 4]` becomes `[-1, 1]` using population standard deviation. That's different from a zero output link in Eq. 1, which leaves the backbone untouched. Eq. 3 normalizes `z` and takes the affine parameters from `h`; the prose on either side reverses which stream the letters denote. We checked the arithmetic, not a trained normalization layer. **The released code differs here.** In the model its [configuration](https://github.com/mhh0318/Cocktail/blob/5be1099/configs/cocktail_v21.yaml) names, the backbone features get `h × (1 + γ) + β` [without any normalization](https://github.com/mhh0318/Cocktail/blob/5be1099/cocktail/ccldm_cocktail.py), so zero corrections do leave the backbone untouched. Only the branch's own features are normalized, with BatchNorm, not across channels at each position.

**Sampling (§3.2, Eqs. 5–8).** Each row is an image query, each column a text token. Write `L` for the inner products and `Zᵢ = Σₖ exp(Lᵢₖ)` for the original row sum of exponentials.

1. Eq. 5 gives `Aᵢⱼ = exp(Lᵢⱼ) / Zᵢ`.
2. Eq. 6 as printed gives `Ãᵢⱼ = (exp(Lᵢⱼ) + ω⁺ M⁺ᵢⱼ − ω⁻ M⁻ᵢⱼ) / Zᵢ`. The positive and negative masks act **outside** the exponential, with the **old denominator**. Eq. 7 sets each weight to `ω′ log(1 + σ) max(A)`.
3. Eq. 8 **replaces** the selected object column of `Ã` with the corresponding branch column of `A` before mixing the backbone values. That overwrites any mask edit in that column. The other columns retain their edits. No final normalization is printed.

With logits `[0, 0]`, a negative mask only on the second token, `σ = 1` and `ω′ = 4`, the weight is `2 log(2)`. By hand: both exponentials are 1, so the row sum is 2, each attention weight is 1/2 and `max(A) = 1/2`. That gives `4 × log(2) × 1/2 = 2 log(2) ≈ 1.386`. Eq. 6 then makes the second entry `(1 − 1.386)/2 = −0.193`. Inside softmax the same bias turns the second exponential into `exp(−1.386) = 1/4`, so the row is `1/(1 + 1/4) = 0.8` and 0.2. Here is why the placement matters:

| Arithmetic check | Resulting row | Sum |
|---|---|---:|
| Ordinary softmax of `[0, 0]` or `[2, 2]` | `[0.5, 0.5]` | 1 |
| Printed Eq. 6 on `[0, 0]` | `[0.5, −0.193147]` | 0.306853 |
| Printed Eq. 6 on `[2, 2]` | `[0.5, 0.406193]` | 0.906193 |
| Put the same negative bias inside softmax instead | `[0.8, 0.2]` | 1 |
| Replace the second entry of the first Eq. 6 result with 0.8 | `[0.5, 0.8]` | 1.3 |

The printed rule can give a negative weight. Even shifting both logits by a constant can change it. **The authors' public code, as far as it goes, doesn't do this.** Two attention helpers ([one](https://github.com/mhh0318/Cocktail/blob/5be1099/cocktail/mcldm.py), [two](https://github.com/mhh0318/Cocktail/blob/5be1099/cocktail/psample.py)) add the mask term **inside** softmax, as paint-with-words does, so their rows sum to 1. The released configuration doesn't use either, we found no code that copies branch attention (Eq. 8), and the README still lists the sampling code as not released. So we can't say which form made the paper's pictures. Their spatial comparison is qualitative (§4.2, Fig. 7); §5 notes that users must pair descriptions with regions and that guidance can destabilize the latent.

## What we changed in Solstice

**A spatial bias inside softmax, not Eqs. 6–7.** This is the paint-with-words form with our own fixed strength. Add the fraction of each cell covered by a mask to the scaled logit of key index 2 (the third of five synthetic keys), then softmax across valid keys. Unit strength, no schedule. We assign that index directly; the mask does not identify a word on its own. Solstice's rectified-flow time `t` isn't the paper's `σ`. This is also different from [regional prompting](../regional-prompting/regions.py), which blends predictions from different prompts.

We used a single marked pixel at zero-based `(row, column) = (7, 19)` so the correct cell and coverage were known. Average over non-overlapping cells and flatten row by row: the 32, 16 and 8 grids give indices 243, 57 and 12 with coverage 1, 1/4 and 1/16. Reflection gave the reflected cells; transposition did not match. Moving right one pixel crossed both coarse boundaries and changed every open-site result. Moving left one pixel was invisible on both coarser grids.

The [probe](cocktail_spatial_guidance.py) reconstructs attention from the layer's RMS-normalized queries and keys. It checks that the projected value mix matches native scaled dot-product attention (peak error below 0.000001 in the [recorded run](results.txt)). It adds only `project((A′ − A)V)` to the native result. The projection has no bias, so an empty edit adds exactly zero rather than switching attention kernels. Only the first visit to block 0 at one site is edited; the same gate stays open or closed across all visits.

## Results

**Settings and judgment:** no subjects, one CPU seed (18), four synthetic rows reused across paired forwards. FP32, one thread, evaluation mode, no gradients. We keep the public block and repeat counts, reduce stem/outer/core widths to 8/16/24 and use five random text keys. The self-conditioning input is zero. We set the selected cross-attention gate to 0 or 1 by hand. All other transformer gates stay at zero. Except for the zero-head check, we give the output convolution Xavier uniform weights.

The table gives **peak absolute changes** against the same forward without the edit. Before the gate we measure the projected attention change. `D` is the raw clean prediction, `v` the returned velocity. The velocity peaks come from the second row, at `t = 0.02`, where the change in `D` is divided by 0.05. The last column is from the first row, at `t = 0.5`, so don't compare those two columns. **In that first row the largest change lay outside the marked pixel at all four sites.** The peaks aren't a ranking of layers or independent trials.

| Bias site | Blocks × visits | Before gate | Δv gate 0 | ΔD gate 1 | Δv gate 1 | Δv outside marker, gate 1 (row 0) |
|---|---:|---:|---:|---:|---:|---:|
| Encoder 16×16 | 4 × 1 | 0.14242 | 0 | 0.02932 | 0.55957 | 0.05864 |
| Core 8×8 | 8 × 3 | 0.02601 | 0 | 0.00890 | 0.08126 | 0.01779 |
| Decoder 16×16 | 4 × 2 | 0.14176 | 0 | 0.02656 | 0.23267 | 0.05312 |
| Pixel 32×32 | 2 × 1 | 0.28798 | 0 | 0.03675 | 0.72738 | 0.07349 |

- **Local attention, nonlocal output.** Only the chosen query changed before the gate in each row allowing key 2. Even the pixel blocks feed spatial convolutions and group normalization. None of these edits holds the rest of the image fixed.
- **Null controls.** An empty bias mask gave identical velocity even with the gate open. With all gates closed, rolling the tokens while fixing the pooled input did nothing. Leaving the head zero blocked the open decoder edit despite a 0.14176 pre-gate change.
- **Padding and time.** The two rows allowing key 2 changed on the open paths (`t = 0.5, 0.02`). The row masking key 2 and the initially all-false row stayed exactly unchanged. The model restores key 0, not key 2. We checked `v = (xₜ − D) / max(t, 0.05)` and `max(t, 0.05) Δv = −ΔD` elementwise, including below the floor. There `xₜ − t v` need not equal `D`.

### Which control links matter?

The [control branch](../../solstice_control.py) runs before the backbone. It returns **features**, not attention, in order 32, 16, 8. The hooks add them in reverse order: 8 to the input of `up_16` after the core, then 16 and 32 to the skip halves of `fuse_16` and `fuse_32`. Branch attention can feed the 16 and 8 links, not the earlier 32 tap. **Only the 16×16 encoder has matching branch attention.** The branch has a convolutional stem and downsamples to 8, but has no core, decoder or pixel attention. Equal grid size doesn't make the encoder and decoder interchangeable.

We put the marker in channel zero of a three-channel map and kept the inference branch's random reader. The [training constructor](../controlnet/controlnet.py) instead zeroes the reader's final projection and the links at initialization. We zeroed all three links and biases, then opened only the 16 link as an identity where indicated. Control strength was 1. Each comparison holds the ordinary residual path fixed.

| Edit at first encoder block | Branch gate | 16 link | Backbone gate | Peak Δv |
|---|---:|---|---:|---:|
| Bias branch only | 0 | zero | 0 | 0 |
| Bias branch only | 1 | zero | 0 | 0 |
| Bias branch only | 0 | identity | 0 | 0 |
| Bias branch only | 1 | identity | 0 | 0.34153 |
| Copy column to backbone | 0 | zero | 0 | 0 |
| Copy column to backbone | 0 | zero | 1 | 1.00079 |
| Copy identical column | 0 | zero | 1 | 0 |

**Branch bias** needed both its gate and the 16 link in this setup. Omitting the map or setting strength to zero skipped the branch completely and recovered the uncontrolled velocity. That's not the same as running a branch with zero output links.

**Column transfer alone** is our analogue of Eq. 8, with no mask bias. We copied the entire key-2 column per head from the corresponding branch encoder, matching batch, queries by position, text and validity. The branch computes weights from map-conditioned queries *before* its gate. Replacing the backbone column changed row sums by up to 0.144 and reached velocity through the recipient gate even with every residual link zero. Zeroing the reader's final projection made donor and recipient weights identical and the transfer neutral. A transfer would need its own off switch: scaling feature additions doesn't scale this route.

## Run it

From this folder, with Python, NumPy, PyTorch and pytest installed. Recorded with Python 3.14.3, NumPy 2.5.5 and PyTorch 2.15.0 on CPU. No Git history, checkpoint or network needed.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python cocktail_spatial_guidance.py
python -m pytest -q --confcutdir=. .
```

The [tests](test_cocktail_spatial_guidance.py) check the printed arithmetic separately from the decoder, compare the recorded peaks allowing for CPU rounding and require exact nulls. [cocktail_decoder.py](cocktail_decoder.py) packages the [generator](../../model.py) and the copied modules and hooks from [solstice_control.py](../../solstice_control.py) at `e67a652` for standalone replay. The probe lists the reduced constructor explicitly. We did not test cached keys, a sampling trajectory, a trained model or visual quality.
