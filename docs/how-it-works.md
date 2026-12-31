# How Solstice 62M 1.0 works

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](README.md).*

Architecture, training data, captions, schedule, how the teacher was picked, and the distillation ladder of Solstice 62M 1.0, the Christmas edition (d62-1224).

![Solstice 62M 1.0 architecture](../images/architecture-d62-1224.png)

Solstice 62M is a rectified-flow hourglass diffusion transformer with a frozen T5Gemma-2b text encoder, working directly on 32×32 RGBA pixels. 1.0 (d62-1224) has exactly the beta's architecture (`configs/d62-1224.json`, the same model as `configs/d62-1211.json`); only the data, the schedule and the weights are new:

1. **Looped core.** The 8×8 core is 8 DiT blocks run **3 times** per forward (`core_loops: 3`), with a learned loop
   embedding added to the conditioning on each pass: 24 core block evaluations from 8 blocks of weights.
2. **Looped decoder.** The 16×16 decoder's 4 DiT blocks run **twice** (`dec_loops: 2`), with their own pass
   embedding. The 16×16 encoder runs once (4 blocks).
3. **Pixel blocks.** Two small DiT blocks run at full 32×32 resolution (128 wide) before the head, for outlines and
   single-pixel detail.
4. **Size.** 61.56M parameters (excluding the text encoder): stem and head 2.63M, the 16×16 stages 29.0M, the 8×8 core
   26.59M, conditioning 3.35M; 28.8 GFLOP per forward.

The text encoder (frozen T5Gemma-2b, 64 tokens × 2304, mean-pooled for the conditioning), the prompt template `pixel art, 32px, <caption>`, clean-sprite (x0) prediction with self-conditioning, and the RGBA output are the same as the beta's. A Solstice Prism encoder can stand in for T5Gemma-2b at inference.

**Training data.** 32×32 pixel-art sprites drawn at that size, nearly three times as many as the beta's, from two sources: Krea 2 renders made for the project with our own pixel-art LoRA, and the MIT-licensed [azygod/pixelart-172k](https://huggingface.co/datasets/azygod/pixelart-172k) set. Every caption was written by looking at the sprite. Sprites flagged by Solstice Sieve were removed before training. About 0.5% of designs, and a few single sprites from trained designs, are held out for evaluation. The model was trained on adults.

**Captions.** Each training sample uses one of five forms of its sprite's caption: the full caption, the shorter design-level row, a short name cut from the caption such as "red potion bottle", a reordered version of the caption with the same meaning (new in 1.0), or no caption at all (10%, for classifier-free guidance). The shares per sample are full 54%, design row 13.5%, short name 13.5%, reordered 9% and none 10%. Sprites are also trained mirrored, with left and right swapped in the caption, unless the sprite has readable text or another detail that must not flip.

**Schedule.** Trained from scratch for 336,000 steps at batch 256 on one RTX PRO 5000 Blackwell, Muon (lr 0.015) and AdamW (lr 3e-4), 1k warmup, two EMAs of the weights (0.9995 and a slower 0.999875). Training noise levels are shifted toward noisier steps (logit-normal mean 0.25, t = 1 is noise) until 40k steps, then the shift ramps linearly to 0 by 90k. The learning rate stays flat to 228k, then decays (cosine) to 0.1× by 336k (the beta: 280k steps, decay to 0.2×). Training took about 50 hours, evaluations included. Config: [`configs/d62-1224.json`](../configs/d62-1224.json) (the same model as [`configs/d62-1211.json`](../configs/d62-1211.json)).

**Picking the teacher.** The released teacher is the **slow EMA (0.999875) at step 332,000**. After a first look at fixed sheets, three finalists (the 0.9995 EMA at 328k, the slow EMA at 332k and a blend of late 0.9995 EMA saves) each drew 1,000 prompts from held-out designs, 4 seeds each, with the same noise. Reviewers saw unlabelled contact sheets with the order shuffled in every row: the author, with double weight, and model judges. The finalists were very close: the combined vote was 31.2% (328k), 35.1% (slow EMA 332k) and 33.7% (blend), and only one judge separated them, placing 328k lowest. The author picked the slow EMA at 332k.

![Solstice 62M 1.0 training schedule: learning rate, noise shift, where training noise levels land, caption forms](../images/schedule-d62-1224.png)

![Solstice 62M 1.0 distillation ladder](../images/distillation-d62-1224.png)

Distillation is progressive, with the beta's recipe for every stage it shares. A guidance stage (10k steps at flat LR, then a 10k cosine cooldown) folds classifier-free guidance into one pass with the scale as an input. The 20-step student learns from the guidance model (3k flat + 2k cooldown). Then two ladders: the 10-step student from the guidance model starting as the 20-step student (3k flat + 2k cooldown) and the 5-step student from the 20-step student starting as the 10-step student (4k steps with the colour-palette and outline loss terms), and, new in 1.0, the 8-step student from the guidance model starting as the 20-step student (3k flat + 2k cooldown) and the 4-step student from the 20-step student starting as the 8-step student (4k steps, same extra terms). The 2-step student comes from the 4-step student over 6k steps; a 2-step distilled from the 5-step student was trained alongside it, and the one from the 4-step was picked by eye on the same sheets and by held-out distillation loss (0.0083 against 0.0108). That makes 40 → 20 → 8 → 4 → 2 the recommended ladder of this release. Each stage keeps the checkpoint with the lowest held-out distillation loss (ties within 0.0005 go to the later step): the guidance model, the 20-step and the 8-step students each kept the last step of their cooldown (10,000, 2,000 and 2,000). The 4-step student, picked by cleanliness score, kept its last step (4,000), and the 2-step student its last (6,000). Distillation uses the same training captions as the base run, short names included.

**Explore the model space.** The [Prompt Library](https://thalismind.github.io/solstice-prompt-library/) lists the words and phrases from the training captions, sorted into categories and searchable, with example sprites. The [Embedding Atlas](https://thalismind.github.io/solstice-embedding-atlas/) maps prompts through the text encoders, and the [LoRA Atlas](https://thalismind.github.io/solstice-lora-atlas/) shows where each LoRA changes the model and which way it points.

## What's new in 1.0

**1.0 is the Christmas edition (d62-1224): the beta's architecture, trained again from scratch on a new, much larger and cleaner set of sprites.** Size and inputs are unchanged, so it runs with the same code, nodes and ONNX tooling.

- **Better shapes, shading and lighting.** By eye, against the beta on the same prompts and seed, all three are better throughout, down to careful dithering on a turtle's shell, a croissant that looks toasted and pizza cheese that reads as melted cheese. The comparison sheet is below; the notes are under [Evaluation](evaluation.md).
- **3 of 4 frontier vision models prefer 1.0 in a blind test** (144 sprite pairs at four seeds, model names removed, sides shuffled for every pair and every sheet also shown mirrored): about 58/42 overall.
- **A new step ladder: 40 → 20 → 8 → 4 → 2.** Turbo 20-step for finished sprites, 8-step for quick iteration, 4-step for previews and 2-step for bulk drafts. The new 8-step and 4-step students replace the beta's 10-step and 5-step as the recommended Turbo models, and the 2-step is now distilled from the 4-step. Beta-style 10-step and 5-step students were distilled for 1.0 as well and stay in this repository for older workflows (see [Pick a model](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#pick-a-model)).
- **Quick on every rung:** with ONNX on one GPU, a sprite takes 0.49 s on Turbo 20-step, 0.18 s on 8-step, 0.094 s on 4-step and 0.047 s on 2-step (see [Speed](speed.md)).

- **Nearly three times as many training sprites as the beta,** from two sources only: Krea 2 renders made for the project with our own [pixel-art LoRA](https://huggingface.co/ThalisAI/Krea-2-Pixel-Art-LoRAs), and the MIT-licensed [azygod/pixelart-172k](https://huggingface.co/datasets/azygod/pixelart-172k) set. Sprites from the beta's other sources were redrawn from their captions, which removes the uneven shading some beta sprites learned from them.
- **Cleaner sprites in, cleaner sprites out.** Sprites flagged by [Solstice Sieve](https://huggingface.co/ThalisAI/solstice-sieve) were taken out before training, which mostly removed uneven shading and double-thick borders.
- **Captions written from the pictures,** naming the view and the facing, with a view classifier checking the view words. Short forms ("a corgi", "iron sword") and, new in 1.0, reordered versions of each caption are mixed into training, so short and rearranged prompts work.
- **Longer training:** 336,000 steps at batch 256 (the beta had 280,000), with a learning-rate cooldown from step 228,000 to a lower floor, and a second, slower EMA of the weights.
- **The teacher was picked blind:** the slow EMA at step 332,000, chosen from three finalists on 1,000 held-out prompts (see [How it works](how-it-works.md)).
- **Prism v3 text encoders,** in 60M and 140M sizes, trained on the same caption strings as 1.0, covering the 50,000 most common English words and with 32 reserved tokens for LoRA triggers.

The beta (d62-1211) keeps its files and folders in this repository; see [Older releases](older-releases.md).

![The 36 everyday prompts on the d62-1211 beta Regular model (top) and the 1.0 Regular model (bottom)](../images/everyday-beta-vs-d62-1224.png)

*Top: the d62-1211 beta's Regular model. Bottom: the 1.0 Regular model (slow EMA at step 332,000). Same prompts, seed 42, 30 Heun steps, guidance 4, nothing cherry-picked.*

## Methods and sources

**Used**

- **Starting point:** the hourglass layout comes from [Nyx Image 36M](https://huggingface.co/Bhoidy/nyx-image-36m) by Bhoidy.
- **Rectified flow:** the model learns to go from noise to a sprite along straight lines. Liu, Gong and Liu, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003).
- **DiT blocks:** Peebles and Xie, [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748).
- **Rotary positions:** Su and others, [RoFormer](https://arxiv.org/abs/2104.09864).
- **Self-conditioning:** the model also sees its previous estimate of the sprite. Chen, Zhang and Hinton, [Analog Bits](https://arxiv.org/abs/2208.04202).
- **Classifier-free guidance:** Ho and Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598). The Regular model leaves it off while the picture is mostly noise. That is the noisy side of the interval in Kynkäänniemi and others, [Applying Guidance in a Limited Interval](https://arxiv.org/abs/2404.07724).
- **Logit-normal noise levels in training:** Esser and others, [Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206).
- **Text encoder:** Zhang and others, [Encoder-Decoder Gemma](https://arxiv.org/abs/2504.06225) (T5Gemma).
- **Optimizers:** [Muon](https://kellerjordan.github.io/posts/muon/) by Keller Jordan and others, and AdamW, from Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).

**Adapted**

- **The Turbo models:** Salimans and Ho, [Progressive Distillation](https://arxiv.org/abs/2202.00512). One student step learns to land where several teacher steps do. Ours works on rectified flow, doesn't always halve the steps, and adds the colour-palette and outline terms, which are our own.

**Related.** Published earlier by others, though our code names no source for these:

- **The guidance stage of distillation:** Meng and others, [On Distillation of Guided Diffusion Models](https://arxiv.org/abs/2210.03142), also trains one model to match the guided result, with the scale as an input.
- **Looped blocks:** Dehghani and others, [Universal Transformers](https://arxiv.org/abs/1807.03819), also run the same weights several times and tell the passes apart with an embedding.
- **Predicting the clean sprite, with the loss on the velocity:** Li and He, [Back to Basics](https://arxiv.org/abs/2511.13720).
