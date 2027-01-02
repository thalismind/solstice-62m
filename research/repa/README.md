# Representation alignment (REPA): matching patches

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

REPA adds a second lesson while an image model trains. The model sees a noisy picture. A separate, already trained image encoder sees the clean one. Patch by patch, the model's inner numbers are pushed to agree with the encoder's.

Does it matter which patch is compared with which, if the patch count and the average target stay the same? **Yes.** Shifting the clean targets one column changed the gradient (the numbers that tell training how to change the weights) at the first layer, and the usual denoising loss couldn't notice. Moving one pixel *inside* a patch was invisible to our stand-in targets.

**No model was trained or run, no image encoder was loaded, and no sprites were drawn or tested.** We used two made-up arrays of numbers. They show what this loss can and can't notice, not what a trained model does or whether pictures improve.

**See also:** [SigLIP teacher screen](../siglip-teacher-screen/README.md) asks whether a real encoder's patch features notice sprite details. [Self-Flow](../self-flow/README.md) matches patches to a slower copy of the model instead of an outside encoder.

## What REPA does

[Representation Alignment for Generation](https://arxiv.org/abs/2410.06940v4) (Sihyun Yu and others) trains with two losses at once:

1. **Denoising.** The model gets a mix of picture and noise and predicts the velocity, the direction from picture to noise. This is the usual loss. We call it `B`.
2. **Alignment.** An early layer holds a list of numbers (a *vector*) for each patch of the noisy picture. A small extra network, the *projection*, turns each one into a prediction of the vector that a fixed encoder such as DINOv2 gives for **the same patch of the same clean picture**. We call this loss `A`.

Training minimizes `B + 0.5 A` in the authors' example. The encoder never changes. Drawing a picture needs neither the encoder nor the projection.

**How patches line up.** The two sides can cut up pictures of different sizes, as long as both end with the same number of rows and columns. Row 3, column 4 on one side is then compared with row 3, column 4 on the other, and both must cover the same part of the picture. The loss itself can't check that: it only sees two equally sized grids.

| Part | Whose |
|---|---|
| Noisy input, projection, fixed clean targets, cosine score per patch, `B + 0.5 A` | REPA |
| Patch vectors from DINOv2 | REPA; **not used here** |
| Mean-colour targets, tiny stand-in network, wrong pairings, one-pixel test | Ours, to check the loss |
| Transparency handling and velocity weights | [Solstice](../../train_model.py) |

**None of our public trainers has this loss.** The trainers for the [base model](../../train_model.py), [LoRAs](../../train_lora.py), [larger heads](../../train_head.py), [fast models](../../distill.py) and [ControlNets](../controlnet/train_controlnet.py) don't load an image encoder or compare inner layers with one. [`train_prism.py`](../../train_prism.py) does match features with cosine, but between two *text* encoders.

## The alignment score

We took the paper's cosine version (§3.3, equations 8–9 and p. 8). Give each predicted patch vector and its target unit length, take their dot product and negate it. Average those scores over patches and examples to get `A`. An exact match scores −1, a right angle 0 and opposite directions +1. We used one projection of one layer, as in the authors' [SiT branch](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/models/sit.py#L265-L287), [loss](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/loss.py#L80-L90) and [combined objective](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/train.py#L295-L314). The velocity branch takes the original hidden features, not the projection.

## Why 32 px needs a different input

The authors' [SiT-XL/2 example](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/README.md#L40-L65) has two different grids that meet at 16×16:

- The noisy side starts with a 256×256 RGB picture encoded into a **32×32 latent**. Patches two latent cells wide give 16 per side. Those four latent channels aren't RGBA.
- The clean side uses the RGB picture, not the latent. The [DINOv2 preprocessing](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/train.py#L48-L51) applies ImageNet normalization and bicubic resizing to `224 * (width // 256)`. At 256 px, a 14 px patch gives `224 / 14 = 16` patches per side. **At 32 px the formula requests width zero.** The [loader](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/utils.py#L52-L65) expects 256 or 512. It adjusts the [position embeddings](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/utils.py#L88-L101), not the output patch features.

Here the input is **32×32 pixels with transparency**, so a 16×16 grid has patches of 2×2 pixels. We use the grid size just after `outer_encoder` and before `down_16` in [Solstice](../../model.py#L331-L335), not the smaller 8×8 grid. That only tells us which grid size to copy; we didn't change or run the model.

For a target we can check exactly, we replace transparent RGB with zero on the −1 to +1 scale, repeat each pixel seven times along each axis to reach 224×224, then average each 14×14 square. We append a constant 1, not alpha, so even a blank square has a direction. Each target now covers exactly **one native 2×2 cell**. We checked every cell against the native mean. Switching the fill to white added the transparent fraction to each mean colour channel; changing hidden RGB bytes did nothing.

This construction uses neither ImageNet normalization nor learned features. The real [DINOv2](https://arxiv.org/abs/2304.07193v2) output used in REPA is [the patch sequence after the final normalization](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/models/vision_transformer.py#L257-L272), excluding class and register tokens. Matching its grid size doesn't reproduce what each patch sees.

## How we checked the gradients

Two fixed asymmetric RGBA arrays, one CPU noise seed (31), noise levels ¼ and ¾ respectively, double precision. These are paired arithmetic checks with reused inputs, not independent trials. There are no visual ratings, success rates or confidence intervals.

- Like the [pixel conversion](../../solstice_data.py#L349-L365), we take alpha above 127 as opaque, map alpha to ±1 and zero hidden RGB. Following [the velocity calculation](../../train_model.py#L1241-L1263), mix `x` with noise `e` as `(1−t)x + te` and predict `e−x`. The flow loss `B` is the mean of `weight × (prediction − (e−x))²` over all entries, not divided by the sum of weights. [RGB weights](../../solstice_data.py#L415-L421) are 1 on opaque pixels and 0.15 elsewhere, alpha weight 1. A 3×3 neighbourhood containing opaque and transparent pixels adds 0.5 to RGB and 1 to alpha. These weights never enter `A`.
- A fixed matrix and tanh take each noisy 2×2 RGBA cell and time to seven numbers. A linear branch predicts velocity. A separate 7→9→9→4 projection with two SiLUs predicts the patch vector. No optimizer runs.
- `B = 1.176910`, `A = −0.095193`, **`B + 0.5 A = 1.129314`**. We checked the sum of the two gradient contributions element by element, including the factor 0.5. Both losses reached the first matrix. Only `B` reached the velocity decoder, only `A` reached the projection, and we stopped gradients through the clean target. We also checked the cosine derivative directly. The coefficient is an example, not a recommendation.

## Results

We changed **only the targets**. For the first score we started with a perfect prediction, a copy of the correct targets. For the second we used the noisy calculation above. The last column is the length of the change in the first matrix's gradient of the **total** loss, relative to correct pairing.

| Target pairing | A from perfect prediction | A from noisy input | Gradient change (L2) |
|---|---:|---:|---:|
| Matched | −1.000000 | −0.095193 | 0.000000 |
| Swap the two examples | −0.883268 | −0.088134 | 0.055739 |
| Flip left to right | −0.877836 | −0.079222 | 0.077788 |
| Swap rows and columns | −0.888751 | −0.078339 | 0.071954 |
| Shift right one cell, wrapping around | −0.952067 | −0.071476 | 0.053852 |

Every mismatch passed the shape check and preserved the average target vector across both examples and all positions. Undoing each change, or reordering **both** sets of vectors together, restored the score and gradient. That checks the loss, not whether a network respects reflections. A wrong pairing needn't score worse for an arbitrary prediction; that's why we also started from a perfect match.

**One pixel, same area.** We held the prediction at the exact target for a single red pixel at `(9, 6)` on an otherwise transparent canvas. Patch numbers start at zero, left to right, then top to bottom. We counted gradients with length above `1e-14` with respect to the predicted vectors.

| Target pixel | A | Patches with a gradient |
|---|---:|---|
| (9, 6), unchanged | −1 | None |
| (8, 6), same cell | −1 | None |
| (10, 6), across the boundary | −0.99935674 | 52 and 53 |

Positions are `(x, y)`, counted from zero at the top left.

**The last row by hand.** Pixel (9, 6) lies in patch column 4, row 3: number 3 × 16 + 4 = 52. Pixel (10, 6) lies in column 5: number 53.

- Red is (1, −1, −1) on our scale. Averaged with three transparent pixels it gives (¼, −¼, −¼), plus the constant 1. The vector's length is √(3/16 + 1) = √(19/16) = 1.089725.
- An empty patch gives (0, 0, 0, 1). The cosine between the two is 1 / 1.089725 = 0.917663.
- Patch 52 lost the red pixel and patch 53 gained it, so both score 0.917663. The other 254 score 1.
- `A` = −(254 + 2 × 0.917663) / 256 = **−0.999357**.

The first move kept the mean exactly. The second changed two patches out of 256, so the average barely moved. **This blind spot belongs to our mean-colour target.**

## Earlier work, follow-ups and pixel-space examples

- **Matching inner features is older than REPA.** [FitNets](https://arxiv.org/abs/1412.6550) (Romero and others, 2014) trained a small network to predict a larger one's middle layer through an extra mapping.
- **Which patch is which has been studied on real models.** [iREPA](https://arxiv.org/abs/2512.10794v1) (Singh and others) compared 27 encoders. How patches relate to each other within a picture predicted image quality far better than how well the encoder classifies. They swap the projection for a [3×3 convolution](https://github.com/End2End-Diffusion/iREPA/blob/99ad4ac234efe8de52ce157120f72856e836d09f/jit/projectors.py#L36-L38) and normalize the encoder's patches. We tested neither. Our checks only show that the loss reacts to a wrong pairing.
- **Models that shrink their grid need another choice.** [U-REPA](https://arxiv.org/abs/2503.18414v3) (Tian and others) aligns U-Nets. The middle layers worked best even at 8×8, with the projected grid [enlarged](https://github.com/YuchuanTian/U-REPA/blob/376c1df54255c955c9d0499edd9a36c615522a0d/models_urepa.py#L622-L640) to the encoder's 16×16. Solstice also shrinks to 8×8 in the middle. Our 16×16 grid is the simplest to check, not a finding about the best layer.
- **More alignment isn't always better.** [HASTE](https://arxiv.org/abs/2505.16792v1) (Wang and others) reports that REPA helps early, then levels off or hurts, and [switches it off](https://github.com/NUS-HPC-AI-Lab/HASTE/blob/eb7b1f1f0210abc5e533685ce1b386588be503bd/train.py#L293-L303) partway.
- [I-JEPA](https://arxiv.org/abs/2301.08243v3) (Assran and others) predicts hidden regions from context using a [moving target encoder](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/train.py#L332-L336). [MaskDiT](https://arxiv.org/abs/2306.09305v2) (Zheng and others) adds [masked reconstruction](https://github.com/Anima-Lab/MaskDiT/blob/73cfb96ca9c6d1d78ab567ffeea099f96692a6e4/train_utils/loss.py#L88-L101) to denoising. [SD-DiT](https://arxiv.org/abs/2403.17004v1) (Zhu and others) compares visible tokens with a moving teacher. These differ from matching every patch to a fixed clean target.
- We use the data-to-noise time convention of [SiT](https://arxiv.org/abs/2401.08740v2) (Ma and others, §§2.2–2.3) and REPA equation 4. The [SiT repository](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/path.py#L23-L29) runs the linear path in the other direction, reversing the velocity sign.
- **REPA in pixel space already exists.** Wang and others' [PixNerd](https://arxiv.org/abs/2507.23268v2) (§4, Fig. 6) and Yongsheng Yu and others' [PixelDiT](https://arxiv.org/abs/2511.20645v2) (§3.4, Table 11) both use it. On 256 px ImageNet pictures PixelDiT reports an FID (lower is better) of 2.36 with REPA and 6.58 without after 80 epochs, and 1.97 against 4.33 after 160. Their [PixNerd XL](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_c2i/pix256std1_repa_pixnerd_xl.yaml#L46-L72) and [PixelDiT XL](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/configs/pix256_xl.yaml#L47-L69) examples use 16 px patches on 256 px RGB and project after block eight. Both use `1 − cosine`, which adds a constant to our `−cosine` for the same vectors and normalization, leaving its gradient unchanged.
- On a length mismatch [PixNerd](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/diffusion/flow_matching/training_repa.py#L83-L113) takes the start of the projected sequence, which can discard extra tokens but cannot remap positions. [PixelDiT](https://github.com/NVlabs/PixelDiT/blob/f7d7c35f71893d81c6e71d2576ea80601a1e8529/c2i/src/diffusion.py#L475-L512) pools or upsamples the projected grid. We do neither. Even a perfect shape match can't check the example, crop or patch order.

## How to run

From the repository root with Python 3.10+, PyTorch and pytest. The [calculation](repa_alignment.py) prints JSON. The [tests](test_repa_alignment.py) compare against [the recorded values](results.json) and check the controls independently. No downloads or weights are needed. The external code links above are for comparison; the calculation is our own.

```sh
python research/repa/repa_alignment.py
python -m pytest -q --confcutdir=research/repa research/repa
```
