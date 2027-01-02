# Fine-tuning Solstice

Three ways to adapt a released Solstice model, from cheapest to most expensive:

1. **A LoRA** on anything from 20 to 10,000+ sprites: about 15 minutes on one GPU, with [`train_lora.py`](../train_lora.py) from this repository.
2. **A full fine-tune** of the Regular model on a larger data set: hours, with [`train_model.py`](../train_model.py) (see [Train your own](train-your-own.md)).
3. **Distillation** of a Regular model you trained or fine-tuned into the Guidance and Turbo models with [`distill.py`](../distill.py), then **ONNX export** with [`export_onnx.py`](../export_onnx.py).

Every number here was measured unless it says "estimate", "plan" or "not measured". Most were measured on the l62-1204 models, because the d62 versions were still being made when this was written.

## Contents

- [LoRAs](#loras)
- [Full fine-tunes](#full-fine-tunes)
- [Distillation: the Guidance and Turbo models](#distillation-the-guidance-and-turbo-models)
- [ONNX export](#onnx-export)
- [Prism text encoders](#prism-text-encoders)

## LoRAs

[Train your own LoRA](lora-quickstart.md) has the step-by-step guide (data, captions, triggers, commands), and [LoRAs on Runpod](runpod.md) covers a rented GPU. This section is the reference: the recipe, then every `train_lora.py` option and what it is for. `python train_lora.py train --help` (and `scan --help`, `sheet --help`, `leak --help`, `flip-slider --help`, `shared --help`) prints the full list.

**Options at a glance** (defaults in brackets; each links to its paragraph below):

| Option | What it does |
|---|---|
| [`--model`](#which-base-model), `--checkpoint`, `--config` | the base model to train on [`d62-1224`, 1.0] |
| `--data`, `--trigger`, `--out` | your sprites (a folder, a [pair folder](#paired-image-to-image-training) or a [Hub dataset](#datasets-on-the-hugging-face-hub)), the words put before every caption [none], the run folder |
| `--steps`, `--batch`, `--lr`, `--warmup`, [`--schedule`](#learning-rate-schedules), `--wd` | the schedule [2500 steps, batch 16, lr 1e-4, 100 warmup steps, constant, no weight decay] |
| `--rank`, `--alpha`, [`--rslora`](#high-ranks-rank-stabilised-scaling) | adapter size and scale [rank 16, alpha = rank]; `--rslora` scales by alpha / √rank |
| [`--blocks`, `--layers`](#which-layers) | where the adapters go [`all`, `attn+mlp`]; `all+pix` and `cross+pixfull` explained below |
| [`--prior-frac`, `--prior-dataset`, `--prior-dir`, `--prior-prompts`, `--prior-n`, `--prior-strip`](#prior-preservation) | the prior share of each batch and where it comes from [0.5; the published set drawn by your base, else drawn by the teacher from 400 prompts; `matched` draws your own captions] |
| `--p-empty`, `--flip` | share of empty captions, so guidance keeps working [0.1]; mirrored training [1 = on] |
| [`--val-frac`, `--val-list`, `--eval-every`, `--patience`](#validation-and-picking-a-step) | a held-out set, its loss every N steps (with a numbered save each time) and early stop [off] |
| `--text-encoder` | the [text encoders to train on](#train-on-several-text-encoders) [`mixed`: T5Gemma fp8, Prism 60M and Prism 140M]; `t5gemma` for the original encoder alone |
| [`--compile`](#speed-compile-and-the-text-encoder), `--text-encoder-dtype`, `--text-device`, `--precision` | speed and memory [`off`; `t5gemma` in bf16 on the GPU; bf16 autocast] |
| [`--fuse-ab`, `--ab-tiles`, `--triton-train`, `--triton-qk`, `--triton-norm`, `--triton-gate`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/FAST_LORA.md) | optional CUDA kernels for the LoRA adapters and transformer blocks [off] |
| [`--fast-bf16`, `--fast-prompt`, `--trim-prompt`, `--sparse-sc`, `--prefetch-sc`, `--train-graph`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/FAST_LORA.md) | frozen weights, text projections, self-conditioning and CUDA Graph replay [off] |
| `--log-step-losses` | include individual training losses and elapsed time in `log.jsonl` [off] |
| [`--epoch-shuffle`, `--caption-mix`, `--caption-forms`, `--text-cache`, `--extend-to`](#large-sets-and-long-runs) | shuffled passes, several wordings per sprite, a disk cache of the encoded captions, and going on while the run still learns [all off] |
| [`--score-images`, `--score-every`, `--score-levels`, `--score-draws`, `--flag-share`](#experimental-hard-example-mining) | experimental: the loss of every training image, with a report of likely wrong captions and other flags [off] |
| [`--adaptive-repeats`, `--repeat-by`, `--repeat-bands`](#experimental-hard-example-mining) | experimental: hard example mining, showing the images with the highest loss more often [off] |
| [`--init-lora`, `--start-step`](#continuing-a-run) | continue a run from a saved LoRA |
| `--save`, `--save-dtype`, `--numbered-save-dtype` | extra saves at given steps; file dtypes [fp32] |
| [`--neg-dir`, `--slider-names`, `--slider-range`](#double-ended-sliders) | a double-ended slider |
| [`--pair-mode`, `--t-lo`, `--t-hi`, `--p-ref`](#paired-image-to-image-training) | paired image-to-image training, e.g. doodle to sprite [`both`, 0.3, 0.9, 0.9] |
| [`scan`, `sheet`, `leak`, `flip-slider`](#checking-a-lora-scan-sheet-and-leak) | the other commands: strength scan, comparison sheet, drift check, swapping a slider's ends |
| [`lora_queue.py`](runpod.md#many-loras-the-queue) | many LoRAs, several at once on each GPU |

| Setting | Value |
|---|---|
| Data | **20 to 10,000+ sprites**, 32×32 RGBA, drawn at 32 px. In a size sweep (100 / 150 / 200 / 250 nested sprites), 100 already carried most of a style, and 200-250 were a little more consistent. A 12,500-sprite LoRA used 6,000 steps instead of 2,000 |
| Steps | 2,500 at batch 16 (the default). A style shows by about 500 steps, and later steps sharpen it. The published 1.0 LoRAs trained 2,500 to 5,000 steps with a save every 250 and were picked by eye (`--eval-every 250`, see [the 1.0 recipe](#character-loras-the-10-recipe)) |
| Batch | 16: 8 of your sprites and 8 prior sprites (`--prior-frac 0.5`) |
| Rank / alpha | 16 / 16 (the defaults). Ranks 8, 16 and 32 looked the same at this size |
| Learning rate | AdamW 1e-4 (the default, a safe start), 100 warmup steps; the published 1.0 LoRAs used 2e-4 (`--lr 2e-4`). The learning rate acts like a strength dial: on l62-1204, 5e-5 at strength 1.0 looked like 1e-4 at about 0.6 |
| Layers | attention and MLP linears in every DiT block. `--blocks all+pix` also adapts the two 32×32 pixel blocks and gave cleaner pixels and truer colour on every style we tried |
| Strength | 0.5-1.0 (`--lora-strength`) |
| File | about 12 MB |

**Pick a training setup** (1.0 teacher, the [quickstart](lora-quickstart.md#pick-a-training-setup) command, rank 16, `--blocks all+pix`, 1,000 steps, RTX A6000):

| | Default | Low memory (4 GB card) | Fastest |
|---|---|---|---|
| Flags | none | `--text-device cpu --batch 4` | `--compile reduce-overhead` |
| Peak GPU memory, whole process (`nvidia-smi`) | 3.9 GB | 1.6 GB | 3.5 GB |
| The same with `--text-encoder t5gemma` | 6.0 GB | 1.6 GB | 6.0 GB |
| PyTorch peak: encoding the captions once / training | 2.8 GB / 3.4 GB | none (on the CPU) / 1.2 GB | 2.8 GB / 2.2 GB |
| Time per step | 0.42 s | 0.42 s | 0.081 s |
| 1,000 steps (training only) | 7.0 min | 7.0 min | 1.7 min (0.081 s per step after a few seconds of compiling from the cache) |
| Whole run, 1,000 steps, start to finish | 7.3 min | 14.4 min (7.3 min of it encoding the captions on the CPU) | 2.0 min (after the first compile) |
| Sprites per step | 16 (8 yours, 8 prior) | 4 (2 yours, 2 prior) | 16 (8 yours, 8 prior) |

Memory in the first and third rows is with the default text encoder mix; the times were measured with `--text-encoder t5gemma`, and the training step is the same. The low-memory setup encodes the captions on the CPU once (about 4 GB of RAM with the mix; about 10.5 GB with `t5gemma`, 7.3 minutes for 1,410 captions here) and peaks at 1.6 GB on the GPU, leaving room on a 4 GB card; `--text-device cpu --batch 8` peaked at 2.3 GB. With the encoders on the GPU the peak is 3.5 GB at batch 8 or less, a tight fit. The fastest setup's peak is the fp8 T5Gemma, not the compile. The first compiled run at each batch size spends about 4 minutes compiling. Details: [Pick a training setup](lora-quickstart.md#pick-a-training-setup).

**Earlier measurements** (d62-1211 beta teacher, `--text-encoder t5gemma`, rank 16, batch 16, `--blocks all+pix`, alone on an RTX PRO 5000 Blackwell):

| Setting | 2,000 steps | Peak GPU memory |
|---|---|---|
| no other flags | about 14 min (0.42 s/step) | 4.9 GB (the bf16 text encoder, while encoding captions once); training itself 3.4 GB |
| `--compile reduce-overhead`, text encoder in fp8 | about 1.6 min (0.047 s/step); a real 1,500-step LoRA took 2.0 min start to finish | 2.8 GB (the fp8 text encoder, once); training itself 2.2 GB |

Other cards: not measured on d62-1211.

Steps are bound by kernel launches, not compute, so a faster card helps less than you'd expect, and `--compile reduce-overhead` (CUDA graphs) helps a lot: 0.047 s per step against 0.420 s uncompiled on the same card, with the same validation loss. With the text encoder on the CPU and `--batch 4`, a LoRA trains on a 4 GB card with room to spare (see the table above). See [Faster training, full precision and smaller files](lora-quickstart.md#faster-training-full-precision-and-smaller-files) and [4 GB cards](lora-quickstart.md#4-gb-cards).

### Train on several text encoders

**Recommended, and the default for a new LoRA: `--text-encoder mixed`.** Every caption is encoded by three text encoders, and each training row reads its caption from one of them, drawn at random: T5Gemma-2b fp8 for 50% of the rows, Prism 60M for 25% and Prism 140M for 25%. The LoRA then learns your captions as each of them reads them, including Prism 60M, the default in `generate.py`.

**Names and characters gain the most.** Prism gives a different vector than T5Gemma for a name, so a character LoRA trained on T5Gemma alone can lose the character when you draw with Prism. Held-out loss of one character LoRA at step 3,000, trained both ways:

| Trained on | T5Gemma-2b | T5Gemma-2b fp8 | Prism 60M | Prism 140M |
|---|---|---|---|---|
| T5Gemma alone | 0.0968 | 0.0968 | 0.1496 | 0.1308 |
| mixed | 0.0973 | 0.0972 | 0.0992 | 0.0987 |

By eye, the three characters we compared hold with all four encoders after mixed training. The table's mixed LoRA used T5Gemma in bf16 for its half of the rows; a second run with the option as shipped (fp8) reached 0.0980 with T5Gemma fp8, 0.0998 with Prism 60M and 0.0989 with Prism 140M, and looks as good. Styles are mixed too: many keep their look with Prism when trained on T5Gemma alone, but some lose part of it (limited palettes, painterly textures and tilesets were the weakest), so we recommend the mix for every LoRA.

```
python train_lora.py train --blocks all+pix --text-encoder mixed --data my-sprites --trigger "my style" --out runs/my-style
```

- **No gated download.** The three encoders are public and download on first use (about 3.5 GB together). They run one after another and each is unloaded before the next, so the peak is the fp8 T5Gemma's.
- **Your own mix:** `--text-encoder t5gemma-fp8=0.7,prism-60m=0.3` (shares add up to 1; names without shares are split equally). Any `generate.py` encoder name, Hugging Face repo id or local folder works. We have only tested the 50 / 25 / 25 mix.
- **One encoder:** `--text-encoder t5gemma` trains on the original encoder alone, exactly as before this option existed (gated: accept its terms and log in). Give it to repeat an earlier run. `--text-encoder-dtype` without `--text-encoder` also means `t5gemma` alone, so older commands that set it are unchanged.
- **Validation:** `val` and `train_fixed` use the first encoder in the list, and `val_by_encoder` in `log.jsonl` gives the held-out loss on each. Evaluations take about twice as long as with one encoder.
- **Continued runs** (`--init-lora`) keep the encoders their parent was trained on unless you pass `--text-encoder`.
- **`scan`, `sheet`, `leak` and `reduce`** run one encoder: the first one the LoRA was trained on, or `--text-encoder prism-60m` to check it with Prism.
- **Recorded** in the file's metadata as `text_encoders`, e.g. `t5gemma-fp8=0.5,prism-60m=0.25,prism-140m=0.25`.
- **Memory (RAM):** the encoded captions stay in RAM, about 0.3 MB for each caption and encoder (a caption that changes when mirrored counts twice). That is small for a few hundred sprites; for sets of ten thousand or more, plan for it or use one encoder.

### Learning-rate schedules

After the linear `--warmup` ramp, `--schedule` sets the learning rate. The three that decay use `--cooldown-shape` (`cosine` [default] or `linear`) down to `--cooldown-floor`, a fraction of `--lr`:

| `--schedule` | Learning rate after the warmup | Written to `ss_lr_scheduler` |
|---|---|---|
| `constant` [default] | full rate to the end | `constant_with_warmup` |
| `cosine` (or `--cosine`, the older flag) | decays from the end of the warmup to the floor [0.1] at `--steps` | `cosine_with_min_lr` |
| `hold-decay` | full rate for the first `--hold-frac` of the run [0], then decays to the floor [0.1]. The unified LoRAs (console-era-unified, scenes-unified) used `--hold-frac 0.4 --cooldown-floor 0.2` | `hold_cosine_with_min_lr` |
| `wsd` (warmup-stable-decay) | full rate until `--cooldown-from` (a step) or the last `--decay-frac` of the run [0.15], then decays to the floor [1/30]. The same definition and defaults as [`train_model.py`](#full-fine-tunes)'s cooldown | `warmup_stable_decay` |

The file also records `lr_schedule`, `lr_floor`, `lr_decay_shape` and the hold or decay setting. On a [continued run](#continuing-a-run) the fractions count from the start step.

### Prior preservation

**Prior preservation keeps untriggered prompts unchanged.** Half of every batch is ordinary sprites with their own captions and no trigger. Without it, flow loss on 256 held-out designs with no trigger rose 7-46% over the base; with it, the rise was under 1% for every LoRA. In an early test with no prior, a LoRA trained on 250 sprites raised that loss by 23% and one trained on 100 sprites by 31%.

Where the prior comes from: by default (`--prior-dataset auto`) the published prior drawn by the base you train on is downloaded once: [1,000 sprites](https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1224-dataset) for 1.0 (d62-1224), [400](https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1211-dataset) for the beta (d62-1211). The prior has to come from the same base: sprites drawn by another model pull the LoRA toward that model's look. `--prior-dataset OWNER/NAME[@REVISION]` picks another dataset, and `--prior-n` uses only its first N sprites. For a base without a published set, with `--prior-dataset none`, with an explicit `--prior-prompts`, or when the download fails, the teacher draws one sprite for each of the first `--prior-n` (400) lines of `--prior-prompts` (`prior_prompts.txt`), once, into `<out>/prior/`. The file has 1,000 prompts; `--prior-n 1000` uses all of them (the first 400 are the default set, unchanged). `--prior-dir DIR` uses a folder of captioned sprites instead (the same layout as `--data`; an earlier run's `prior/` folder works and skips the drawing), and a Hub dataset's `prior/` folder is used automatically. `--prior-frac` is the share of each batch [0.5]; `--prior-frac 0` turns the prior off, which only makes sense when you want untriggered prompts to change too. Sliders switch it off themselves.

**Matched priors for long runs and characters.** `--prior-dataset matched` has the teacher draw your training set's own captions instead, each distinct caption once, with the trigger removed, cached in `<out>/prior-matched-<hash>/`. The prior then covers exactly the subjects you train, so the LoRA learns the style or character and not the subjects. In our test it held long runs much closer to the base: at 5,000 steps, untriggered drift was 13.8% against 35.5% for a character and 19.1% against 26.7% for a style, with the same likeness. At 1,000 steps the two priors were equal. So use `matched` for long character runs (2,500 steps and up) and keep the default for style LoRAs. When the character's name is part of the captions (character sets train with `--trigger ""`), pass it with `--prior-strip "Mira"` (repeatable, for full names and short names) so no prior sprite carries the name; the trainer stops if a stripped word is still in a prompt. `--prior-n N` draws a seeded random N of the captions.

### Which layers

`--blocks` picks the transformer stacks: `all` [default] is every DiT block of the 16×16 and 8×8 stacks, `outer` only the 16×16 ones (outlines, shading, palette, texture), `core` only the 8×8 core (shape, proportions, subject), and `all+pix` adds the two 32×32 pixel blocks of the l62/d62 models, which gave cleaner pixels on every style we tried: use it on d62. `--layers` picks the linears inside them: `attn+mlp` [default] every attention and MLP linear, `cross` only cross-attention (the text-reading part), and `cross+pixfull`, with `--blocks all+pix`, cross-attention in every stack plus every linear of the pixel blocks. `cross+pixfull` files are about a third of the size and drift less on prompts without the trigger; try it when a style bleeds into everything.

```
python train_lora.py train --model d62-1224 --blocks all+pix --layers cross+pixfull --data my-sprites --trigger "my style" --out runs/my-style-small
```

### Validation and picking a step

`--val-frac 0.1` holds out a random tenth of the set (drawn with `--seed`), or `--val-list FILE` the PNG names in a file (hold out whole designs or characters, so the validation set is not near-copies of training sprites). With `--eval-every 250` the run scores the held-out sprites and a fixed sample of training sprites on fixed noise at nine noise levels, logs both in `log.jsonl`, saves `lora_000250.safetensors` and so on at each evaluation, and writes `val_best.json` naming the lowest-validation step. `--patience N` stops after N evaluations without a new minimum. The lowest validation loss is a guide, not the answer: compare the numbered saves on a sheet and pick by eye.

### Speed: compile and the text encoder

See [LoRA training optimizations](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/FAST_LORA.md) for the switches, supported combinations and numerical checks. All are opt-in. The [Blackwell benchmarks](lora-blackwell.md) compare steady-state throughput and total time for 1,000 steps, including compilation and validation.

`--compile reduce-overhead` runs the training step through `torch.compile` with CUDA graphs: about 9× faster per step on the card above, with the same validation loss, after a one-off compile at the start. `--compile default` compiles without CUDA graphs. Validation, saving and the LoRA file are unchanged. Each text encoder runs once at the start to encode every caption and is then unloaded; `--text-device cpu` takes that pass off a small card, and `--text-encoder-dtype fp8` shrinks it when you train on `--text-encoder t5gemma`. `--precision fp32` trains without bf16 autocast. `--compile blocks` has a much shorter start, for fast runs of up to tens of thousands of steps; it needs `--sparse-sc`.

### Large sets and long runs

Four options, each off by default:

- **`--epoch-shuffle`** goes through the set in shuffled passes: every sprite is seen once before any is seen again. Without it, each batch is drawn at random.
- **`--caption-mix`** trains each sprite on several wordings of its caption, for example a short one and one with its parts in another order. Put the wordings in a JSONL file with one line per sprite, and give each a share in steps of 0.05. `caption` is the set's own caption.

  ```json
  {"file": "001.png", "short": "red apple", "shuffled": "front view, red apple with a green leaf"}
  ```

  With `--epoch-shuffle`, a sprite's wordings rotate from pass to pass; without it, they are drawn at random. Validation always uses the set's own captions.
- **`--text-cache DIR`** keeps the encoded captions on disk (about 0.3 MB per caption and encoder), so a restart or another run with the same captions skips the text encoders. Any change to the captions or the encoder encodes them again.
- **`--extend-to N`** lets a run that is still learning go on. At `--steps`, the last three validation losses are compared with the three before them. Training continues to N if their mean is lower and one of them is the lowest so far; otherwise it stops there. It needs the constant schedule, a validation set and at least six evaluations by `--steps`.

```
python train_lora.py train --data my-sprites --trigger "my style" --val-frac 0.05 --eval-every 250 \
    --epoch-shuffle --caption-mix "caption=0.75,short=0.15,shuffled=0.1" --caption-forms wordings.jsonl \
    --text-cache runs/text-cache --steps 3000 --extend-to 10000 --compile reduce-overhead --out runs/my-style
```

They work for plain and character LoRAs, with or without a prior. `--epoch-shuffle` and `--caption-mix` don't combine with sliders, `--set-batch` or paired data.

### Experimental: hard example mining

**Which training images are not being learned, and does showing them more often help?** Both options are off by default and still being tested. We don't recommend adaptive repeats as a default.

**`--score-images`** measures the loss of every training image at the start, every `--score-every` steps (default: `--eval-every`) and at the end. Each image keeps the same noise at every scoring, so its numbers can be compared over the run. It only reports: it never drops an image or changes a caption, and the training is the same as without it.

| File in the run folder | What it holds |
|---|---|
| `image_flags.md` | the latest histogram, and the flagged images with their captions, worst first |
| `image_flags.jsonl` | the same flags, one per line |
| `image_scores.jsonl` | every image at every scoring: loss now, on the base model and with the trigger alone, and how often it has been shown |

| Flag | What it suggests | What to do |
|---|---|---|
| `wrong-caption` | the caption helps less than the others do, compared with the trigger alone | check the caption against the image |
| `stuck-image` | the loss fell less than for the others, and the two other explanations (`wrong-caption`, `already-known`) don't apply | look at it; similar images may help |
| `already-known` | the base model already draws it well, so it hardly changes | nothing |
| `odd-one-out` | harder for the base model than images with as much detail | look for damage or a different style |
| `exact-duplicate` | the same pixels, or a mirrored copy, occur more than once | count the copies together |

- **Flags are ranks, not verdicts.** `wrong-caption`, `stuck-image` and `odd-one-out` mark at most the worst 5% (`--flag-share`), so a clean set has some too.
- **`unsure`** beside a flag means that not every noise draw agrees. Wait for the next scoring, or raise `--score-draws`.
- **Swapped captions stand out before any training. Small mistakes**, such as one wrong colour, only do so later in the run, and not in every set.
- **Without a trigger**, captions are compared with the words they all start with (often a character's name), or with an empty prompt.

**`--adaptive-repeats`** is hard example mining: after each scoring, the images with the highest loss are shown more often until the next one, up to 3 times as often as those with the lowest.

```
python train_lora.py train --data my-sprites --trigger "my style" --val-frac 0.1 --steps 5000 --eval-every 500 \
    --adaptive-repeats --out runs/my-style
```

- **The range** is 1 to 3; `--adaptive-repeats 1-5` sets another one. The number of steps stays the same, so images with 1 repeat are shown less than in an ordinary run.
- **Bands:** the images are sorted into `--repeat-bands` equal bands (3) and move at most one band at a time. Until the first scoring after the start, every image is shown equally often.
- **`--repeat-by detail`** (default) ranks by the highest loss for an image's level of detail (its colours, edges and size). `--repeat-by loss` ranks by the loss alone, which mostly picks busy images.
- **Images flagged `wrong-caption`** stay at the lowest repeat. Validation images are never scored, and the prior keeps its share.
- **Large sets** need more steps between scorings; the trainer stops and says how many.
- **Continuing:** with `--init-lora`, the repeats and view counts go on from the `image_scores.jsonl` next to that file.

Neither option combines with sliders, `--set-batch` or paired data.

**Sources.** Comparing a sample's loss with and without its own text to find wrong text: [Self-Purifying Flow Matching](https://arxiv.org/abs/2509.19091) and [DiffusionITM](https://arxiv.org/abs/2305.16397). Correcting for detail: [Input Complexity and OOD Detection](https://arxiv.org/abs/1909.11480) and [Likelihood-based OOD Detection with Diffusion](https://arxiv.org/abs/2310.17432). Hard example mining, or picking training samples by their loss: [Online Hard Example Mining](https://arxiv.org/abs/1604.03540), [Online Batch Selection](https://arxiv.org/abs/1511.06343) and [Just Train Twice](https://arxiv.org/abs/2107.09044). Why wrong captions have to be held back: [RHO-LOSS](https://arxiv.org/abs/2206.07137) found that high-loss samples are often the mislabelled ones. The combination here is our own, and in the closest published test we found, [weighting images by their loss](https://arxiv.org/abs/2612.11542) made results worse.

### Continuing a run

`--init-lora runs/my-style/lora_001500.safetensors` loads a saved LoRA and keeps training it; `--steps` is the new total, and the step count continues from the file's `train_steps` (or `--start-step`). Pass the same `--rank`, `--alpha`, `--blocks` and `--layers` (and `--rslora` if it was used). The optimizer state is not saved, so the warmup runs again. The numbered saves are fp32 by default because they are what `--init-lora` continues from.

```
python train_lora.py train --model d62-1224 --blocks all+pix --data my-sprites --trigger "my style" \
    --init-lora runs/my-style/lora_001500.safetensors --steps 3000 --out runs/my-style-more
```

### Double-ended sliders

**One adapter that moves a property both ways (`--neg-dir`).** Strength +1 gives one end, -1 the other, 0 is the base model. Build two folders with the same subjects: `--data` holds the plus-end sprites (say, lit) and `--neg-dir` the minus-end versions (say, dark). The files must have identical names and identical caption text in both folders, so the only difference is the property you want to slide (a programmatic edit of each sprite works well, as does redrawing one sprite two ways with the same seed). Every batch is half plus sprites at +1 and half their minus partners at -1, with the same noise, noise level and mirroring for each pair (so `--batch` must be even). `--slider-names dark,light` names the ends in the file's metadata, minus first; `--slider-range -1,1.5` records the usable strength range [-1,1]. No trigger is needed, and prior preservation is switched off, because prior sprites would run with the adapter off and teach it nothing; the 0 point stays the base model by construction. With `--val-frac` or `--val-list` the log has `val_plus` and `val_minus`. The published sliders used rank 16, `--blocks all+pix`, `--lr 2e-4`, batch 16, `--eval-every 250`, 1,500 steps, and the 750- or 1,500-step save picked by eye. Use strengths from about -1.5 to +1.5 (`--lora-strength -1` is the `--neg-dir` end).

```
python train_lora.py train --model d62-1224 --blocks all+pix --data light --neg-dir dark --slider-names dark,light \
    --lr 2e-4 --steps 1500 --val-frac 0.1 --eval-every 250 --compile reduce-overhead --out runs/dark-light
python generate.py pytorch/d62-1224/teacher.safetensors --lora runs/dark-light/lora_000750.safetensors --lora-strength -1 \
    --prompt "red apple with a green leaf, front view" --output dark-apple.png
```

**Sliders from the Hub.** A slider dataset repo has one folder per end, `data/plus/` and `data/minus/`, each with `train/` and `validation/` (and optionally `data/plain/`, the unedited sources, which training ignores); the file names and captions match across the ends. `--data hf:OWNER/NAME` on such a repo trains a slider with no other options: `plus` is `--data`, `minus` is the `--neg-dir`, both validation folders are held out together, and `dataset_info.json`'s `"slider_names"` is the default `--slider-names`. Give `--val-frac` or `--val-list` to split the training folders yourself instead. `scan` takes the same `--data hf:...`.

```
python train_lora.py train --model d62-1224 --blocks all+pix --data hf:ThalisAI/solstice-light-slider-dataset \
    --lr 2e-4 --steps 1500 --eval-every 250 --compile reduce-overhead --out runs/light
```

**Swapping the ends (`flip-slider`).** `python train_lora.py flip-slider --lora shade.safetensors --out flatten.safetensors --range 0,1.25 --name flatten` writes the same slider with every B matrix negated, so strength +x of the new file is exactly strength -x of the old one. It swaps `slider_minus` and `slider_plus`, mirrors the strength range (or takes `--range`) and records `slider_flipped`. The published Flatten slider is the Shade slider flipped this way, so that positive strength flattens.

**What a set of LoRAs has in common (`shared`).** `python train_lora.py shared --lora a.safetensors b.safetensors c.safetensors --out shared.json` needs no model or GPU. It rebuilds each file's exact delta (alpha / rank × B A, rsLoRA-aware from the metadata), finds the top principal component of the set per layer and for the whole delta (uncentred, each delta at unit norm), and prints its share of each LoRA's energy. The shares always average at least 1 / N, so compare sets of the same size (or use the `excess` it reports: 0 = nothing shared, 1 = identical). `--probe` files are measured against the set's direction without joining it.

### Paired image-to-image training

**Teach the model to turn one picture into another (`--pair-mode`).** When `--data` is a pair folder, every training row is a pair: an input picture (a doodle, say) and the sprite it should become, under the sprite's caption. This is how the [Doodle LoRA](https://huggingface.co/ThalisAI/solstice-doodle-lora) was trained. A pair folder is either:

- `pairs.jsonl` with `{"key": "apple", "doodle": "doodle/apple.png", "sprite": "sprite/apple.png", "caption": "red apple with a green leaf, front view"}` per line (paths relative to the folder), or
- an imagefolder `metadata.jsonl` with `{"file_name": "sprite/apple.png", "doodle_file_name": "doodle/apple.png", "text": "...", "key": "apple"}` per line (`key` defaults to the sprite's file name without `.png`).

Both pictures are 32×32 RGBA (draw or reduce the input onto the sprite grid first). Either form may add `"flip": false`. `--val-list` names pair keys.

How the input goes in, per `--pair-mode`:

- `img2img`: the row starts from the input instead of the sprite, `x_t = (1 - t) · input + t · noise` with `t` drawn uniformly from `--t-lo` to `--t-hi` [0.3 to 0.9], and the target is still the sprite. This is the image-to-image sampler's situation (`generate.py --init-image ... --strength 0.7` starts at t = 0.7), so the LoRA learns to finish a sprite from a noised doodle.
- `ref`: the row trains as usual on the sprite, and the input goes into the self-conditioning slot, where the model reads its own previous estimate of the clean sprite, so it learns to treat the input as a guide.
- `both` [default; the published recipe]: rows that get the input read it through self-conditioning, and half of those also start from it.

`--p-ref` [0.9] is the share of pair rows that get the input at all; the rest are plain caption-to-sprite rows, which keep text prompts working. Prior rows (`--prior-frac`, 0.5 by default) train as usual. The validation loss (`--val-list`, `--val-frac` or a Hub dataset's validation folder) scores every held-out pair with the input, four noise draws each. The LoRA's metadata records `pair_mode`, `pair_t_lo`, `pair_t_hi` and `pair_p_ref`. Paired data does not combine with `--neg-dir` or `--set-batch`, and `scan` does not take it (the run's own `log.jsonl` has the pair loss).

The published Doodle LoRA's recipe (its card's `train-config.json`): rank 16, `--blocks all+pix`, lr 2e-4, batch 16, half prior, `--pair-mode both`, evaluated every 250 steps, the 1,500-step save (lowest validation loss).

```
python train_lora.py train --model d62-1224 --blocks all+pix --data doodle-pairs --val-list doodle-pairs/val.txt \
    --lr 2e-4 --steps 2000 --eval-every 250 --compile reduce-overhead --out runs/doodle
python generate.py pytorch/d62-1224/teacher.safetensors --lora runs/doodle/lora_001500.safetensors --lora-strength 0.6 \
    --init-image my-doodle.png --strength 0.7 --prompt "red mushroom with white spots" --output mushroom.png
```

A pair dataset on the Hub has `data/train/` (and `data/validation/`), each with `sprite/` and `doodle/` folders and a `metadata.jsonl` in the second form; `--data hf:OWNER/NAME` recognises it.

### Colour and outline styles from edited priors

**For a style that a script can draw exactly (black and white, outline only, a white rim, a film tint, a frame), edit the prior set and train on the edits.** You don't need new art. Take the [published prior set](https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1224-dataset) drawn by the base you train on, run every sprite through the same pixel edit, and train a LoRA on the edited copies, with the edit's trigger before each prior caption. Train with the unedited prior set as the prior (`--prior-dataset auto`). Every batch then shows the same subjects both ways, plain without the trigger and edited with it, so the only thing left for the LoRA to learn is the edit itself.

Why the prior set works well here:

- **The sources come from the base itself.** Each target differs from what the base already draws for that caption only by the edit. Edits of sprites from another source also teach that source's look, and that shows up as drift.
- **It is varied and already captioned.** The set covers people, animals, objects, plants, food and vehicles at the base's own captions, so no captioning is needed: the target caption is `<trigger>, <prior caption>`.
- **Redo it for each new base.** Rebuild from the new base's prior set; the edit stays the same.

What the edits do (all on the 32×32 RGBA sprite, in OKLab where they compare colours):

| Style | Edit |
|---|---|
| Black and white | line art: the line pixels (the silhouette edge, plus dark pixels next to something clearly lighter) in one dark ink, and the rest of the sprite white |
| Outline | the same line pixels in dark ink, with the inside left transparent |
| White outline | add a one-pixel white ring (8-neighbour) outside the silhouette; a sprite touching the canvas edge is moved one pixel in first, and one touching two opposite edges is skipped |
| Film | a two-dye print: a teal dye from the red channel and an orange dye from the green and blue channels |
| Flat shade | within each connected region of non-dark pixels (OKLab lightness 0.36 or more), group colours that differ mostly in lightness and replace each group with its pixel-weighted median-lightness colour; dark pixels stay as they are |
| Square frame | centre the sprite, unresized, on a dark tile with a 2 px frame; sprites bigger than 26×26 are skipped |
| Silhouette | every opaque pixel black, holes kept |
| Stained glass | group the colours into panes (OKLab clusters, then connected regions), cut big panes into smaller pieces, draw 1 px dark lead lines between panes and around the outside, and fill each pane with one flat jewel-tone colour (chroma raised, hue kept), with a slightly lighter centre in big panes |
| Neon sign | 1 px bright tubes along the silhouette, the borders between colour regions and small dark features, in a saturated version of the nearby colour (greys become cool-white tubes, browns and tans warm-white), with a 1 px soft halo; the inside of the silhouette goes very dark, and everything outside the sprite and halo stays transparent |

Rarity, the tier-glow LoRA, is made the same way: each sprite gets four copies, one per tier, and the tier words ("common rarity glow", "rare rarity glow", "epic rarity glow", "legendary rarity glow") start the caption in place of a trigger. Sprites wider or taller than 30 px are skipped, and sprites within 2 px of the canvas edge (or over 28 px) are centred first.

An edit may skip sprites it can't apply, such as the frame skipping big sprites (about seven in ten of the prior set), the white rim skipping sprites that span the canvas, or any of the first five edits leaving a sprite unchanged; that is the only filtering.

[`style_edits.py`](../style_edits.py) applies any of these edits to a whole prior set: `black-and-white`, `outline`, `white-outline`, `film`, `flat-shade`, `square-frame`, `silhouette`, `stained-glass`, `neon-sign` and `rarity`. It ports the scripts that built our style sets and writes the same files byte for byte; it needs only numpy and Pillow (and `huggingface_hub` for an `hf:` source). It writes the edited PNGs and a `captions.jsonl` with the prior captions, prints how many sprites were kept and skipped, and prints the trigger to train with. Then train with the [1.0 recipe](#character-loras-the-10-recipe) settings:

```
python style_edits.py white-outline --src hf:ThalisAI/solstice-prior-d62-1224-dataset --out edited
python train_lora.py train --model d62-1224 --data edited --trigger "white outline" --prior-dataset auto \
    --lr 2e-4 --steps 5000 --eval-every 250 --compile reduce-overhead --out runs/white-outline
```

**Measure drift on sprites outside the prior set.** The training sprites are edits of the prior, so `leak` on the prior set reads low. Use held-out sprites drawn by the same base that are not in the prior set.

What it gave on 1.0, against the same edits applied to a smaller set of other base drawings:

| Style | Drift, smaller set | Drift, edited priors | By eye |
|---|---|---|---|
| Black and white | +3.7% | +0.3% | edited priors keep more interior lines (armour, beards) |
| Outline | +3.3% | +2.0% | the smaller set's sword breaks into noise at every save; the edited priors draw it clean |

Drift is untriggered flow loss, measured on held-out 1.0 sprites outside the prior set. The black-and-white, outline, white-outline, film, flat-shade, square-frame, silhouette, stained-glass and neon-sign LoRAs for 1.0 are retrained this way; each card says which data its file was trained on.

### High ranks: rank-stabilised scaling

**Experimental: rank 128 with `--rslora` (alpha 4) is not the recommended recipe.** At the same step counts, the high-rank LoRAs we tried moved the base model further than rank 16 / alpha 16 and overcooked at strength 1.0. Use [the 16/16 recipe](#character-loras-the-10-recipe); the option is documented here for experiments.

**`--rslora` keeps the adapter's effect steady as the rank grows.** By default the adapter output is scaled by alpha / rank, which shrinks the adapter's effect as the rank grows, so a high-rank LoRA trained with a low-rank recipe behaves differently from it. `--rslora` scales by alpha / √rank instead ([Kalajdzievski 2023, "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA"](https://arxiv.org/abs/2312.03732)), and `--alpha` must be given with it (floats are fine). A rank-16 LoRA at alpha 16 has scale 1, and with `--rslora`, `--alpha 4` gives the same scale 1 at rank 16. At rank 128, `--alpha 4` gives scale 0.354 and `--alpha 11.31` gives scale 1. The paper keeps alpha and the learning rate fixed across ranks, so treat a switch as a new setting and check the validation loss and the sprites. The file stores alpha × √rank as its alpha, so alpha / rank gives the same scale. `generate.py`, the ComfyUI nodes and other loaders read the file unchanged. To continue a run with `--init-lora`, pass the same `--rslora --alpha`.

```
python train_lora.py train --model d62-1224 --blocks all+pix --rank 128 --rslora --alpha 4 --data my-sprites --trigger "my style" --out runs/my-style-r128
```

### Character LoRAs: the 1.0 recipe

The 1.0 LoRAs use the beta's proven settings: rank 16, alpha 16 (the defaults), trained past the expected stopping point and picked by eye:

```
python train_lora.py train --model d62-1224 --data my-character --val-list my-character/val.txt --trigger "" \
  --text-encoder mixed --rank 16 --alpha 16 --blocks all --layers attn+mlp \
  --lr 2e-4 --batch 16 --warmup 100 --steps 5000 --flip 1 \
  --prior-dataset matched --prior-strip "Mira" --prior-frac 0.5 --eval-every 250 --seed 0 --compile reduce-overhead --out runs/my-character
```

- `--trigger ""`: the character's name starts every caption ("Mira, game proportions, yellow raincoat, ..."), so no extra trigger is added. Check this before training: a caption without the name trains the look into the untriggered model. If the captions don't name the character, pass the name as `--trigger`, or set `"trigger"` in an `hf:` dataset's `dataset_info.json`, which the trainer picks up when `--trigger` is not given.
- `--text-encoder mixed` (also the default): the character's name has to work with whichever text encoder you draw with, and Prism reads names differently from T5Gemma ([numbers](#train-on-several-text-encoders)). LoRAs trained before this option used T5Gemma alone, which is `--text-encoder t5gemma`.
- `--rank 16 --alpha 16 --layers attn+mlp`: scale 1 on the attention and MLP layers. Characters use `--blocks all`; style LoRAs use the same command with `--blocks all+pix`, which adds the native 32x32 pixel blocks, and their style trigger.
- `--prior-dataset matched --prior-strip "Mira"`: half of each batch comes from the base model's own drawings of your captions, with the name removed, so the untriggered model drifts less over a long run (see [prior preservation](#prior-preservation)). Style LoRAs keep `--prior-dataset auto`, the published prior drawn by the same base. Either way, the prior must be drawn by the base you train on: a prior drawn by another model teaches that model's look.
- `--eval-every 250` runs validation and saves the LoRA every 250 steps. `--flip 1` trains mirrored copies with left and right swapped in the caption; `--val-list` holds out whole outfits or views rather than random sprites.
- Steps follow the 2,500 / 5,000 / 10,000 rule: overshoot on purpose, sheet the saves every 250 steps and pick by eye. Most LoRAs are slightly overcooked by 5,000 steps, and a slightly overcooked save is fine; go to 10,000 only if 5,000 still looks underdone. The lowest validation loss is a guide.
- A character that will not take (it keeps drawing the base's generic look) may need a short unique trigger word.

### Smaller files: SVD rank reduction

**`reduce` shrinks a trained LoRA to a lower rank and tells you how much each layer loses.** It factors every layer's delta (alpha / rank × B A, so rsLoRA files are handled through their stored alpha) with an exact SVD, then measures the activation-weighted truncation error of each cut, ‖(ΔW − ΔW_k) X‖ / ‖ΔW X‖, where X is what that layer really sees: the inputs captured with the LoRA applied, on the LoRA's own sprites (`--data`, with its `--trigger`) and/or sprites it draws from `--prompts`, noised at `--t` [0.2 0.5 0.8] with the caption and with the empty caption. 0 means lossless and 1 means the layer's whole effect is gone. Singular directions that the layer's real inputs never excite cost nothing to drop, which a plain weight-norm measure cannot see.

- `--report` prints the error of every layer at ranks 4 to 64, the pooled error over all layers, and for each `--report-targets` value the single rank and the per-layer ranks that meet it, with their parameter counts. It writes no LoRA; `--report-json FILE` saves the table.
- `--rank N` writes one rank for every layer. `--target E` writes the lowest single rank whose pooled error is at most E.
- `--per-layer --target E` gives each layer its own lowest rank whose error is at most E. The file lists the ranks in its `rank_pattern` metadata.
- `--floor` [4] and `--cap` [the file's rank] bound every layer's rank. Several `--rank` or `--target` values write one file each, with `{}` in `--out` replaced by the value.

The reduced file absorbs the scale (rank = alpha, so alpha / rank = 1) and drops the rsLoRA keys; `reduced_from_rank`, `reduced_from_alpha` and `reduce_pooled_error` record where it came from. `generate.py --lora` and `train_lora.py` (`scan`, `sheet`, `leak`) load uniform and per-layer files. Loaders that take the rank from each tensor's shape rather than the metadata need a uniform file. Check a reduced file like any other: `sheet` takes several `--lora` files (the full file first, then its reduced copies) and writes `<out>.json` with each row's pixel difference from the first file, and `scan` and `leak` take them all at once.

```
python train_lora.py reduce --model d62-1224 --lora runs/my-style/lora.safetensors --data my-sprites --trigger "my style" --report
python train_lora.py reduce --model d62-1224 --lora runs/my-style/lora.safetensors --data my-sprites --trigger "my style" --rank 8 16 32 --out runs/my-style/lora_r{}.safetensors
python train_lora.py reduce --model d62-1224 --lora runs/my-style/lora.safetensors --data my-sprites --trigger "my style" --per-layer --target 0.1 --out runs/my-style/lora_pl.safetensors
python train_lora.py sheet --model d62-1224 --lora runs/my-style/lora.safetensors runs/my-style/lora_r32.safetensors runs/my-style/lora_r16.safetensors runs/my-style/lora_r8.safetensors --strengths 1.0 --prompts sheet-prompts.txt --out ranks.png
```

### Colour preparation

**`--reduce-colours merge` trains on your PNGs after the same colour preparation the base model's training sprites had** ([`solstice_colours.py`](../solstice_colours.py), which must sit next to `train_lora.py`). Near-duplicate colours are merged within each sprite (radius 8 in RGB): the most used colour becomes a representative, and every other colour joins the nearest representative within the radius or becomes one itself. Representatives keep their value, so no colour is invented, and generated sprites go from a few hundred colours to about 50. Sprites whose caption names a shimmering or graded surface keep every colour.

`--reduce-colours despill+merge` first clears what a magenta key leaves outside a sprite's dark outline (light-pink rims and specks, dark-purple fringe), then merges. Use it for sprites drawn on plain magenta and keyed; on other art it can remove pink or purple detail at the outline.

Prepared sprites are cached in `<data>/.reduced` (`--reduce-cache` moves it), keyed by file content, mode and rule version, so a changed file or setting is prepared again and everything else is reused. A packed dataset folder also works as `--data`, trained on its stored pixels as they are; `--data-ids` picks its rows (a sprite id per line, or a JSON object `{"id", "caption", "flip"}` whose caption or flip replaces the pack's).

### Datasets on the Hugging Face Hub

**`--data hf:OWNER/NAME[@REVISION]` trains on a dataset repo instead of a local folder.** Add `@REVISION` (a branch, tag or commit) to pin it. The repo is downloaded with `huggingface_hub` into the Hugging Face cache, so a second run reuses it; `HF_TOKEN` (or `hf auth login`) gives access to private repos, and `HF_HUB_OFFLINE=1` uses the cached copy without contacting the Hub. The repo should be an imagefolder: 32×32 PNGs with a `metadata.jsonl` (`{"file_name": "apple.png", "text": "red apple with a green leaf, front view"}` per line, plus an optional `"flip": false` for sprites that must not be mirrored) in `data/train/`, `train/` or the repo root. A `validation/` folder beside the training folder becomes the validation set, unless you pass `--val-list` or `--val-frac`; a `prior/` folder becomes the default `--prior-dir`. If the repo has a `dataset_info.json` with a `"trigger"`, that is the default `--trigger`, and the script prints the trigger it used (`--trigger ""` trains without one). [Slider](#double-ended-sliders) and [pair](#paired-image-to-image-training) repos are recognised by their layout. The LoRA's metadata records the repo id and the exact commit as `dataset_repo` and `dataset_revision`. `scan` and `leak` take the same `--data hf:...`, and `sheet --prompts hf:OWNER/NAME` uses the repo's `prompts.txt`. Parquet-only datasets (as `datasets.push_to_hub` writes them) are not supported; local folders may also use `metadata.jsonl` instead of `captions.jsonl`.

```
python train_lora.py train --model d62-1224 --blocks all+pix --data hf:your-name/my-sprites --out runs/my-style
python train_lora.py sheet --model d62-1224 --lora runs/my-style/lora.safetensors --prompts hf:your-name/my-sprites --out sheet.png
```

### Checking a LoRA: scan, sheet and leak

- **`sheet`** draws a comparison grid: one row per prompt in `--prompts` (a file, or `hf:OWNER/NAME` for a dataset's `prompts.txt`), columns for the base model and the LoRA at each `--strengths` [0.5 1.0], `--seeds` per prompt [2]. Put some prompts without the trigger in the file to see drift.
- **`scan`** scores saved LoRAs on the run's held-out sprites at several `--strengths` [0.5 0.75 1.0 1.25 1.5] (0 is the base), with the same noise as training; pass the run's `--data`, `--trigger`, `--seed` and `--val-frac` or `--val-list`, and `--neg-dir` for a slider. The strength with the lowest loss tells you whether a save is under-applied (best above about 1.2) or overtrained (below about 0.85). `--leak-prompts FILE` also draws untriggered prompts with and without each LoRA and reports how much they changed.
- **`leak`** compares the teacher's flow loss with and without the LoRA on a folder of ordinary captioned sprites that were not in its set and prints the change in percent; a few percent is normal.

```
python train_lora.py scan --model d62-1224 --data my-sprites --trigger "my style" --val-frac 0.1 --lora runs/my-style/lora_0*.safetensors
python train_lora.py sheet --model d62-1224 --lora runs/my-style/lora.safetensors --prompts sheet-prompts.txt --out sheet.png
python train_lora.py leak --model d62-1224 --data held-out-sprites --lora runs/my-style/lora.safetensors
```

To train many LoRAs, several at once on each GPU, with their sheets and drift checks, see [the LoRA queue](runpod.md#many-loras-the-queue).

**Captions describe the subject, not the style.** A style named in the captions is learned by those words instead of the trigger, and captions that are only the trigger break the LoRA on described subjects. Pick a trigger the base model already half-understands. The README has the evidence for each rule.

**Train in AI Toolkit (web UI).** If you prefer a web UI or YAML jobs with sample previews and checkpoint resuming, [thalismind/solstice-ai-toolkit](https://github.com/thalismind/solstice-ai-toolkit) adds Solstice-62M to [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) as `model.arch: "solstice"`. The LoRAs it writes have the same tensors and metadata as `train_lora.py`'s and load unchanged in `generate.py --lora` and the ComfyUI nodes. The repository lists the few differences from `train_lora.py`.

### Which base model

**`--model` picks the release to train on, and defaults to 1.0 (`d62-1224`).** A LoRA records its base model in its metadata and works with that model's weights. LoRAs trained on the Regular model also work on the Turbo models, with an effect as strong or stronger, so lower the strength if it overshoots. With no `--model`, `train_lora.py` trains on the 1.0 teacher (weights in `pytorch/d62-1224/`, config `configs/d62-1224.json`), downloading `pytorch/d62-1224/teacher.safetensors` from this repository if it is not next to the script. Earlier releases can still be picked with `--model`: `d62-1211` (the beta, the same architecture), `l62-1204` and `r80-1202`. `scan`, `sheet`, `leak` and `reduce` take the release named in the LoRA's metadata when `--model` is left out. `--checkpoint FILE` trains on any Solstice teacher file instead, such as one you fine-tuned; its config comes from the file's metadata or `--config`. A LoRA does not carry over to a different release: every new base model means retraining its LoRAs. Every published Solstice LoRA has a 1.0 version, and the beta versions stay in each repository's `d62-1211/` folder.

## Full fine-tunes

A full fine-tune trains every weight of the Regular model (the text encoder stays frozen) on your data, starting from released weights. Use it when you have thousands of sprites, or want to change the model broadly, not add one style.

**What we know:**

- **Starting from pretrained weights is worth a lot at a small budget.** On the earlier Nyx-36M architecture, at 12k steps, a fine-tune of the pretrained model beat the same model trained from scratch by 6% on held-out designs (0.1260 against 0.1330) and by 12% on training loss.
- **A low learning rate works.** Fine-tunes of a released Nyx-36M model used one third of its training rates (Muon 0.005, AdamW 1e-4) with 500 warmup steps, batch 256, on about 248k sprites. A 25k-step fine-tune with a cosine decay from step 5,000 matched or beat a 129k-step from-scratch run on the same data: held-out sprites 0.0989 against 0.0995, held-out designs 0.1171 against 0.1177 (best checkpoints). It took 56 minutes on one L40S, using about 9.7 GB of GPU memory. That is a 36M model; the d62 model is about 1.7× larger.
- **For Solstice itself, full fine-tunes are not measured yet.** The released Regular models ended their decay at 0.2× the training rate, so a fine-tune needs a short re-warm (our plan: to 0.3-0.5× the training rate), then its own decay to 0.2× (see [the decay section](training-from-scratch.md#learning-rate-decay-when-to-start-it-and-where-to-stop)). Those values are a plan, not measured.
- **Do existing LoRAs still work on a fine-tuned model?** Not measured. Assume LoRAs need retraining on a fine-tuned model.

**What a fine-tune needs:**

- The same GPU memory as training from scratch: about 34 GB at batch 256 (see [Hardware and memory](training-from-scratch.md#hardware-and-memory)), or micro-batches on a smaller card.
- A text cache that holds every caption form of your data: full, design row, short form, and mirrored forms (see [Text cache](training-from-scratch.md#text-cache-cpu-ram-and-disk)). For a few thousand sprites this is a few GB, and encoding runs at about 110 strings per second.
- The same caption mix as the base run (full 63%, row 13.5%, short 13.5%, empty 10%), so the fine-tune keeps short prompts and guidance working.
- A held-out set of your own designs, scored at every eval, and fixed sample sheets to judge by eye.
- Then distil and export it like a from-scratch model (below), or use it as a Regular model only.

**The command.** [`train_model.py`](../train_model.py) with the `finetune` preset loads the released Regular model, builds the text cache for your sprites, and trains at one third of the base rates with a 500-step re-warm and a cosine decay to 0.2×:

    python train_model.py --data my-sprites --out runs/my-finetune --preset finetune

The same thing with every value given as a flag (here for a 25,000-step run):

    python train_model.py --data my-sprites --out runs/my-finetune --preset manual --model d62-1224 \
        --init d62-1224 --muon-lr 0.005 --adamw-lr 1e-4 --rewarm 500 --ema 0.9995 \
        --p-row 0.15 --p-short 0.15 --p-empty 0.1 --steps 25000 --cooldown-from 5000 --cooldown-floor 0.2 \
        --save-every 2500 --eval-every 2500 --images-every 2500

`--init` takes a release name or any Regular-model `.safetensors` file. The run evaluates the starting weights at step 0, so the first line of `metrics.jsonl` is the released model's loss on your held-out sprites. [Train your own](train-your-own.md) covers data layout, memory, resuming and every option.

**Starting from a mid-run step.** The full training states of the 1.0 run (d62-1224), one every 6,000 steps from 6,000 to 336,000, are in [ThalisAI/solstice-62m-d62-1224-states](https://huggingface.co/ThalisAI/solstice-62m-d62-1224-states). Each holds the raw weights, both EMAs, both optimizers and the step. `--init state_228000.pt` fine-tunes from a state's fast EMA; `--resume-state state_228000.pt` with the run's schedule flags continues it exactly, for example to try a different decay from step 228,000. The states repo's card has both commands and the full recipe.

### Other sizes

`--size 64` fine-tunes the whole model on 64×64 sprites instead of 32×32. The experimental [64 px model](https://huggingface.co/ThalisAI/solstice-62m-64px-experimental) was made with it, and its card has the settings:

    python train_model.py --data my-64px-sprites --out runs/my-64px --preset finetune --size 64 --t-mean 0.69
    python generate.py runs/my-64px/ema.safetensors --prompt "red potion bottle" --output potion.png

- **How it works.** No weight of the model belongs to one size, only its position encoding does. `--size` spreads the 32×32 positions over the larger canvas, in smaller steps, and training starts from there. The same method without training is on the page [Stretched position encoding](https://github.com/thalismind/solstice-62m/tree/main/research/stretched-position-encoding). We haven't measured how such a model still draws at 32×32.
- **Sizes.** A multiple of 4, from 32 up. The size is saved in the weights file, and `generate.py` draws at it.
- **Data.** A folder of PNGs at exactly that size, drawn on that grid. Enlarged 32×32 sprites only teach it to draw 2×2 blocks. Packs hold 32×32 sprites, so they don't work here. Captions keep the prefix "pixel art, 32px", which the model and the Prism encoders know; `"native": 64` in `captions.jsonl` changes it, but `generate.py` always uses the 32px one.
- **Memory and time.** 64×64 has four times the pixels: expect at least four times both per sprite. `--accum` is picked to match.
- **`--t-mean`.** Noise hides a large picture less than a small one, because neighbouring pixels average it out. Twice the width needs twice the noise-to-picture ratio to hide as much, which is a shift of ln 2 = 0.69 ([Esser and others](https://arxiv.org/abs/2403.03206), equation 23). A smaller value spends more of the training on fine detail.
- **What doesn't work at other sizes:** image to image, LoRAs, ControlNets, Flare, `--probes` and distillation. [`export_onnx.py`](../export_onnx.py) does work, and its files take pictures of the trained size. `train_lora.py` and the other trainers don't read the saved size.

## Distillation: the Guidance and Turbo models

[`distill.py`](../distill.py) turns a Regular model into the Guidance 40-step model and the Turbo 20-, 10-, 5- and 2-step models. It works on a released Regular model or on your own from `train_model.py`, reads the data and the text cache the same way the trainer does, and every file it writes loads in `generate.py`. It ran the same steps as our release scripts in a side-by-side test (see [Checked against the release scripts](#checked-against-the-release-scripts)).

### The whole ladder in one command

    python distill.py chain --teacher runs/my-model/ema.safetensors --data my-sprites \
        --splits runs/my-model/splits.json --out runs/my-distill --compile

    python distill.py chain ... --dry-run      # check the inputs, print every command, time and disk; trains nothing
    python generate.py runs/my-distill/models/student-5-step.safetensors --prompt "red potion bottle" --output potion.png

- **`--teacher`** is the Regular model. **`--data`** is the data it was trained on: a folder of captioned sprites or a pack, as in [Train your own](train-your-own.md). For a sprite folder, pass the base run's `splits.json` as **`--splits`**, so the held-out designs are ones the Regular model never saw. Checkpoints are picked on those.
- **The text cache** (`--cache`, default `<data>/text_cache`) is the trainer's. The 26 gate prompts are added to it at the start, which loads the text encoder once.
- **The caption mix** should match the base run. The defaults are d62's (`--p-row 0.15 --p-short 0.15 --p-empty 0.1`), which the trainer's `finetune` and `scratch` presets also use.
- **`--compile`** turns on `torch.compile`, as in our runs. It needs a C compiler and makes the first step of each stage slow.
- **Memory.** `--batch` stays 256. The micro-batch is picked from the free GPU memory, and a step that runs out of memory is retried with half the micro-batch. The step is the same either way.
- **Stopping and resuming.** Run the same command again. Finished stages are skipped, and an interrupted stage continues from its last eval. A resumed run ends with the same weights as an uninterrupted one (tested on the CPU).
- **A loss that is not finite** stops the run. Nothing from that step is saved.
- **`--scale 0.5`** halves every stage. Shorter ladders are not measured. **`--smoke 30`** runs every stage for 30 steps to test the setup. **`--only s5 s2`** runs named stages.

What you get in `--out`:

| Path | What it is |
|---|---|
| `models/guidance-40-step.safetensors`, `models/student-{20,10,5,2}-step.safetensors` | the picked models, with a `.pick.json` each |
| `gates/<stage>/` | gate sheets (`heldout.png`, `bind.png`, `accept.png`) and `gate.json` |
| `gates/ladder/` | every model side by side on the same prompts and noise |
| `<stage>/` | one run folder per stage: `metrics.jsonl`, `ema_<step>.safetensors`, `best.safetensors`, `ema.safetensors`, `pick.json` |
| `chain.log` | what ran, when, and which checkpoint each stage picked |

### How it works

**Stage 1, guidance distillation.** The Guidance model is the Regular model plus a guidance-scale input (an embedding of `w` added to the conditioning, with its last layer at zero, so it starts as the Regular model). It learns the guided velocity `v_u + w (v_c − v_u)` for guidance `w` drawn from 1 to 7, with guidance applied only at t ≤ 0.75 as in the Regular model's sampler. Afterwards one forward per step gives the guided result: 40 forwards per sprite instead of 70.

**Stage 2, step-halving rounds** (progressive distillation in rectified-flow form). A student with N steps learns to land in one Euler step where the teacher lands in two (or more) smaller steps. Each round starts from the previous student's weights.

The d62-1211 ladder, as run. `chain` runs exactly this:

| Stage | Teacher → student | Steps | Learning rates | Teacher substeps | Checkpoint kept |
|---|---|---|---|---|---|
| Guidance | Regular → Guidance 40-step | 10k flat + 10k cosine from the flat pick | Muon 3e-3, AdamW 6e-5 | | end of the cosine run |
| Turbo 20 | Guidance → 20-step | 3k flat + 2k cosine | Muon 1e-3, AdamW 2e-5 | 2 | end of the cosine run |
| Turbo 10 | Guidance → 10-step, starting from the 20-step | 3k flat + 2k cosine | as above | 4 | end of the cosine run |
| Turbo 5 | 20-step → 5-step, starting from the 10-step, with the palette term and outline weight | 4k, cosine over the second half | as above | 4 | step 3,500, lowest cleanliness score |
| Turbo 2 | 5-step → 2-step | 6k, cosine over the second half | as above | 3 | end of the run |

The 1.0 (d62-1224) ladder, as run. It repeats the beta's guidance and 20-step stages and the beta's 10- and 5-step stages (released, not promoted), and adds the 8-, 4- and 2-step stages below. `chain` runs the beta ladder; the new stages are `round` commands (see [Stage by stage](#stage-by-stage)):

| Stage | Teacher → student | Steps | Teacher substeps | Checkpoint kept |
|---|---|---|---|---|
| Guidance | Regular → Guidance 40-step | 10k flat + 10k cosine from the flat pick | | end of the cosine run |
| Turbo 20 | Guidance → 20-step | 3k flat + 2k cosine | 2 | end of the cosine run |
| Turbo 8 | Guidance → 8-step, starting from the 20-step | 3k flat + 2k cosine | 5 | end of the cosine run |
| Turbo 4 | 20-step → 4-step, starting from the 8-step, with the palette term and outline weight | 4k, cosine over the second half | 5 | end of the run (4,000), lowest cleanliness score |
| Turbo 2 | 4-step → 2-step, starting from the 4-step | 6k, cosine over the second half | 2 | end of the run |

A 2-step student from the 5-step was trained alongside; the one from the 4-step was picked by eye and by held-out distillation loss (0.0083 against 0.0108).

All stages use batch 256, an EMA of 0.999, 200 warmup steps (100 for a cosine run that continues a flat one) and the base run's caption mix including short forms. l62-1204 used longer rounds (5k + 5k) and distilled the 10-step from the 20-step.

**The two terms of the 5-step stage.**

- **Palette term** (`--palette-weight 8`). On the last step, each pixel of the student's sprite is pulled to the nearest colour that the teacher's sprite uses anywhere. It is zero when the student matches the teacher and never larger than the pixel's own error, so it usually pulls blended colours apart, but can pull a pixel towards the wrong colour (see [Nearest-palette reversal](https://github.com/thalismind/solstice-62m/tree/main/research/nearest-palette-reversal)).
- **Outline weight** (`--outline-boost 1 --outline-t-max 1`). The loss on the colour of the teacher's outline pixels counts double.

### Stage by stage

`chain --dry-run` prints these with your paths. Each stage can be run by hand:

    # guidance: a flat run, then a cosine run from its pick
    python distill.py guidance --teacher REGULAR --data DATA --out runs/g-flat --steps 10000 --eval-every 2000
    python distill.py pick runs/g-flat                                   # prints the checkpoint to continue from
    python distill.py guidance --teacher REGULAR --init PICK --data DATA --out runs/g \
        --steps 10000 --cooldown 1.0 --warmup 100 --eval-every 1000
    python distill.py pick runs/g --init PICK --copy-to models/guidance-40-step.safetensors

    # a round: 20 steps from the Guidance model (flat, then cosine, as above)
    python distill.py round --teacher models/guidance-40-step.safetensors --student-steps 20 --data DATA --out runs/s20-flat

    # the 4-step stage (1.0); the beta's 5-step stage is the same with --init models/student-10-step.safetensors,
    # --student-steps 5 and --target-substeps 4
    python distill.py round --teacher models/student-20-step.safetensors --init models/student-8-step.safetensors \
        --student-steps 4 --any-teacher --target-substeps 5 --steps 4000 --cooldown 0.5 \
        --palette-weight 8 --outline-boost 1 --outline-t-max 1 \
        --pick clean --clean-prompts 384 --clean-ref REGULAR:40 --data DATA --out runs/s4

    # compare a student with its teacher
    python distill.py gate --teacher models/student-20-step.safetensors:20 --student runs/s4/best.safetensors:4 \
        --data DATA --out runs/gate-s4

`--dry-run` on a stage checks its inputs and prints its plan. `--dry-run --bench 20` also times 20 steps and reports the peak GPU memory on your card.

### Picking checkpoints

- **Every eval** scores the EMA student on the held-out designs and on the same number of training sprites: the distillation loss on fixed sprites, noise, timesteps and guidance scales. Each eval saves its checkpoint.
- **`pick`** applies the release rule: the lowest held-out loss wins, differences under 0.0005 are ties, and among ties the latest step wins. A cosine run's starting checkpoint is a candidate too, so a cooldown that never beats its start keeps the start.
- **The 5-step and 4-step stages** are picked by the **cleanliness score** instead (`--pick clean`). At every eval the student and the Regular model draw the same 384 held-out prompts from the same noise. The score is the share of sprites with over 1.2× the Regular model's colours plus the share with a damaged outline (lost coverage, new breaks, or over 1.3× the outline colours). Lower is cleaner. In d62 it fell from 0.77 at the start to its lowest at step 3,500.
- **Then look.** The scores make a short list. We confirmed every d62 pick by eye on the gate sheets.

**The gate** draws three sheets with teacher and student side by side, on the same prompts and noise (8 seeds each): up to 24 held-out designs next to their original sprites, 16 colour-binding prompts ("a green slime with a blue hat on its head" and its swap), and 10 two-object prompts. `gate.json` holds the numbers: the binding score (the hat's colour is on top, the body's below), empty sprites, colours per sprite, seed diversity, and the student's distillation loss on held-out and training sprites. It flags a student that draws over 1% more empty sprites than its teacher or whose binding score is more than 0.10 lower. A flag is a reason to look at the sheets. It does not stop the ladder.

### What the runs showed

- **The guidance stage needs its full length.** In l62, held-out distillation loss fell through all 10k flat and all 10k cosine steps (0.0654 → 0.0608 over the cosine phase). In d62 the pick was again the last checkpoint of the cosine run.
- **Rounds plateau by 2-3k steps.** Every l62 flat phase had its lowest held-out loss at 2k-3k steps, and rounds overfit seen designs after about 2k. The 5k cooldowns gained 2-3%. That is why d62 shortened the rounds.
- **Halve the steps; don't jump.** In 2,000-step tests on an 11k-sprite subset, distilling 5 → 2 steps reached held-out distillation loss 0.0149 against 0.0207 for jumping 10 → 2 directly. By eye, both 2-step students kept the subject, colours and outlines, slightly softer, with a few stray pixels on fine detail.
- **Learn from the best teacher, not the last student.** The first l62 5-step student learned from the 10-step student and inherited its errors. The retrained one learned from the 20-step student (4 substeps per step) with the palette term and the outline weight. It had measurably fewer stray colours (1.07 against 1.12 colours per sprite relative to the teacher; paired difference −0.051, 95% interval −0.064 to −0.037).

### Time, memory and disk

The d62-1211 ladder as it ran: one RTX PRO 5000 Blackwell (48 GB), `torch.compile`, batch 256 in two micro-batches of 128, 421k training sprites. Wall time includes the evals.

| Stage | Steps | Wall time |
|---|---:|---:|
| Guidance, flat | 10,000 | 3 h 01 min |
| Guidance, cosine | 10,000 | 2 h 46 min |
| 20-step, flat + cosine | 3,000 + 2,000 | 45 + 26 min |
| 10-step, flat + cosine (4 substeps) | 3,000 + 2,000 | 52 + 35 min |
| 5-step (4 substeps, both terms, cleanliness evals) | 4,000 | 1 h 11 min |
| 2-step (3 substeps) | 6,000 | 1 h 33 min |
| Five gates and the ladder sheet | | 9-12 min each, 64 min in all |
| **Whole ladder** | 40,000 | **12 h 18 min** |

Training steps ran at 0.9-1.1 s each. Other cards, and runs without `torch.compile`: not measured. `--dry-run --bench 20` times your card.

**GPU memory** (peak, d62 model, bf16, measured on an RTX A6000). `torch.compile` nearly halves it:

| Micro-batch | With `torch.compile` | Without |
|---:|---:|---:|
| 256 | 34.2 GB | does not fit in 48 GB |
| 128 | 18.5 GB | 32.0 GB |
| 64 | 10.5 GB | 17.3 GB |
| 32 | 6.4 GB | 9.9 GB |

- These are for the guidance stage. The 5-step stage with both terms needs 0.1-0.4 GB more (18.8 GB at 128, compiled). The release run showed 18.4-19.0 GB at micro-batch 128.
- So a 24 GB card runs the ladder at micro-batch 128 with `--compile`, and a 12 GB card at micro-batch 64. Smaller micro-batches make the same steps, more slowly.
- **CPU RAM:** 3.8-4.9 GB per process, with the text cache memory-mapped (the default). `--cache-in-ram` reads the whole cache into RAM instead: about 152 KB per caption string.
- **Disk:** about 16 GB for the whole ladder: 63 checkpoints of 235 MB, the five picked models, and one resume state.
- **The gate** for one pair of models needed 4.3 GB of RAM. This script's gate draws three sheets where the release's drew five, so it is quicker than the times above: not measured on an idle card.

### Checked against the release scripts

The released d62-1211 models were made with our internal scripts. `distill.py` was run beside them on the d62 data: 120 steps at batch 32 of the guidance stage, of a 20-step round, and of the 5-step stage with both terms and the cleanliness evals, with the same seed.

- **Before the first step the two give the same numbers:** the training loss, the palette term, the cleanliness score, and the held-out distillation loss to nine digits.
- **After 120 steps their weights differ by as much as two runs of the same script do.** GPU arithmetic is not exactly repeatable, so two runs of one script already drift apart, and that drift is the floor.

| Stage | This script against the release script | The same script run twice |
|---|---:|---:|
| Guidance | 1.4e-4 to 1.6e-4 | 1.5e-4 to 1.6e-4 |
| 20-step round | 1.6e-4 to 2.1e-4 | 1.9e-4 to 2.5e-4 |
| 5-step stage | 8.9e-5 | 8.3e-5 to 9.5e-5 |

The numbers are the distance between the two runs' EMA weights, relative to the size of the weights. The runs themselves moved the weights by 1e-3 to 3e-3.

- **The gate gives the same numbers.** On the released 20-step student and Guidance model it reproduced the release gate's binding scores and distillation losses exactly.
- **Not tested side by side:** a whole stage at full length, and `torch.compile` runs.

## ONNX export

[`export_onnx.py`](../export_onnx.py) exports a Regular, Guidance or Turbo model and checks every file against PyTorch:

    python export_onnx.py runs/my-distill/models/student-5-step.safetensors --out onnx/my-model/student-5-step
    python export_onnx.py pytorch/d62-1224/student-20-step.safetensors       # default folder: onnx/d62-1224/student-20-step
    python export_onnx.py MODEL.safetensors --dry-run                        # what would be written; exports nothing
    python export_onnx.py MODEL.safetensors --skip-sampling                  # files and the one-forward check only
    python generate.py onnx/my-model/student-5-step/fp32.onnx --prompt "red potion bottle" --output potion.png

Each ONNX file is one model forward (opset 18, dynamic batch). The sampling loop and the text encoder run around it in `generate.py`. Inputs and outputs are listed under [ONNX](usage.md#onnx). Keep the folder name (`student-5-step`, `guidance-40-step`, `teacher`): `generate.py` reads the step count from it.

| File | Size (d62) | Runs on | What it is |
|---|---:|---|---|
| `fp32.onnx` | 240 MB | CPU, CUDA | the export |
| `bf16.onnx` | 122 MB | CUDA only | bfloat16 weights and compute, fp32 only at the inputs and the output |
| `bf16w.onnx` | 122 MB | CPU, CUDA | bfloat16 weights, fp32 compute |
| `int8_dynamic.onnx` | 70 MB | CPU | int8 weights in the linear layers |
| `report.json`, `sheets/` | | | the checks below, versions, sizes, peak memory; side-by-side sheets |

- **Install:** `pip install onnx onnxscript onnxruntime ml_dtypes`, or `onnxruntime-gpu` in place of `onnxruntime` to check the files on a GPU. `bf16.onnx` is always written, but it only runs, and is only checked, with the CUDA provider. Tested with torch 2.15, onnx 1.23.2, onnxscript 0.7.2, onnxruntime-gpu 1.32.0 and ml_dtypes 0.7.0.
- **A LoRA** cannot be applied to an ONNX file afterwards. Merge it at export: `--lora my-lora.safetensors --lora-strength 0.8`.
- **`--variants fp32 bf16w`** writes only some files. `--prompts FILE` uses your own prompts for the sampled check.

**The checks.** Both compare against PyTorch fp32 running the same weights.

- **One forward:** the largest and the mean difference of the output on fixed synthetic inputs, per file.
- **Sampled:** the full sampler per file, on fixed prompts and noise (26 prompts × 8 seeds by default). It reports the mean RGB difference over pixels that both draw (0-255), the share of those pixels off by more than 8 levels, and the share of pixels whose transparency flips. The prompts are encoded with the text encoder, which is loaded once and then freed, or read from a text cache with `--cache`.

Sampled check of the d62-1211 5-step model on the release's own grid (74 prompts × 8 seeds, 592 sprites), files run on the CUDA provider and int8 on the CPU:

| File | Mean RGB difference (0-255) | Pixels off by more than 8 | Transparency flips |
|---|---:|---:|---:|
| `fp32.onnx` | 0.05 | 0.05% | 0.004% |
| `bf16w.onnx` | 0.48 | 0.80% | 0.05% |
| `bf16.onnx` | 1.18 | 2.9% | 0.16% |
| `int8_dynamic.onnx` | 5.62 | 19.8% | 0.97% |
| PyTorch bf16, for scale | 0.85 | 1.75% | 0.10% |

`fp32.onnx` matches PyTorch almost exactly. `bf16.onnx` differs about as much as PyTorch's own bf16 mode does. `int8_dynamic.onnx` drifts visibly.

**Time and memory**, d62-1211 5-step model:

| Machine | What ran | Wall time | Peak RAM |
|---|---|---:|---:|
| 16-thread laptop CPU, no GPU | the four files and the one-forward check (`--skip-sampling`) | 1 min 14 s | 2.9 GB |
| the same | everything: files, both checks on 208 sprites, text from a cache (`--cache`) | 5 min 58 s | 3.3 GB |
| RTX A6000 | everything, with the text encoder loaded on the GPU for the prompts | not measured on an idle card | 8.0 GB |

- **The text encoder** is the largest part when it has to be loaded: about 5 GB of GPU memory and 6 GB of RAM for a few seconds on a GPU (measured). On a CPU it runs in fp32 and needs more RAM: not measured. `--skip-sampling` and `--cache` avoid it.
- **A Regular model** needs the same memory for the files and the one-forward check (3.2 GB of RAM). Its sampled check runs its own sampler, 30 Heun steps with guidance: 103 forwards per sprite against 5, so it takes about 20 times as long as the 5-step model's. Time for it: not measured. `--seeds 2` or `--cpu-seeds 1` shortens it.
- **ONNX Runtime uses every CPU core** by default. On a machine that is busy with other work, set `--threads`.

Our first release exports needed over 120 GB of RAM because they read the whole training text cache into memory. This script never does that: with `--cache` the cache is memory-mapped and only the prompts' rows are read.

**Checked against the released files.** On the machine that made the release, this script wrote the same files for the d62-1211 5-step model and for the Regular model: the same graph and the same weights in all four files, and the same outputs bit for bit on test inputs. Its sampled check reproduced every number in the table above, which is from the release's report, to the last digit. On another machine one constant came out different in its last bit, and `fp32.onnx` matched to 0.00002.

## Prism text encoders

The Solstice Prism text encoders (60M and 140M) are students distilled from T5Gemma-2b's encoder for Solstice's captions. They draw nearly the same sprites in about 1 GB of GPU memory instead of 6 GB (see [Speed with Prism](speed.md#speed-with-prism)). If your fine-tune adds many new words, the Prism encoders may need re-distilling on your captions. [`train_prism.py`](../train_prism.py) does that.

```bash
# what a run needs (strings, disk, time), without loading any model
python train_prism.py --data my-sprites --out runs/my-prism --dry-run

# train: 60m (default) or 140m
python train_prism.py --data my-sprites --out runs/my-prism --size 60m --compile

# or continue from a released Prism encoder, which already knows Solstice's captions
python train_prism.py --data my-sprites --out runs/my-prism --init prism-60m --steps 20000 --compile

# continue an interrupted run
python train_prism.py --data my-sprites --out runs/my-prism --size 60m --compile --resume

# use it
python generate.py pytorch/d62-1224/student-20-step.safetensors --text-encoder runs/my-prism/prism --prompt "red potion bottle" --output potion.png
```

- **Input:** the same folder or pack as `train_model.py` (`--data`), or a file with one caption per line (`--captions`). Only the captions are used.
- **Teacher states come from the text cache.** The teacher (T5Gemma-2b) never runs during training. The default cache is `<data>/text_cache`, the one `train_model.py` builds, so caption strings it already holds are reused. Strings the cache lacks are encoded first and added to it (about 152 KB of disk per string, about 110 strings per second, about 5.5 GB of GPU memory), then the teacher is unloaded.
- **What it trains on**, per batch: 45% caption strings (full captions, short forms, design rows, mirrored forms), 20% word variety (typos, capitals, shortened and shuffled captions, and dictionary words with `--words FILE`), 35% order variants (clauses shuffled, the opening phrase moved, clauses dropped, lists reordered, punctuation changes, composed "X wearing A, holding B" prompts in both orders, short "material object" names). The script writes these strings itself and the teacher encodes every one.
- **Held-out scores at every eval:** token cosine and pooled cosine against the teacher, and the relative state error, on held-out caption strings (`--holdout`, default 4,000 or 5% of the strings) and on held-out reordered, composed, short and misspelt prompts. They go to the console and to `metrics.jsonl`.
- **Output:** `runs/my-prism/prism/` has the layout of the released Prism repositories (`config.json`, `model.safetensors`, the model code, the tokenizer), so `generate.py --text-encoder` loads it as it is. `--onnx` adds `onnx/model.onnx` and `onnx/model_fp16.onnx`. `--check-model MODEL.safetensors` draws a few prompts with T5Gemma-2b and with the new encoder, same noise, into `check.png`.
- **Dependencies:** `torch transformers safetensors numpy` (`pillow` for sprite folders and `--check-model`; `onnx onnxruntime` for `--onnx`). The T5Gemma repositories on Hugging Face are gated: accept their terms and log in first.

**The released recipe** (the script's defaults):

| | Prism 60M | Prism 140M |
|---|---|---|
| Body | `google/t5gemma-s-s-prefixlm` encoder | `google/t5gemma-b-b-prefixlm` encoder |
| Head | linear to 2304, plus a GELU branch of width 2048 | same |
| Embedding table | cut to the tokens of the training strings (57,785 rows in version 2; the version 3 release extends the table to 85,895 rows) | same |
| Parameters (release) | 57.5M (version 3: 71.9M) | 137.4M (version 3: 159.0M) |
| Steps, batch | 60k, 256 × 64 tokens | 70k, 256 × 64 tokens |
| Learning rates | head 5e-4, body 2e-4, embedding table 4e-4; AdamW, gradient norm clipped to 1 | same |
| Schedule | warmup 1k steps, full rate to step 6k, cosine to 0.2× at 85% of the run | same |
| Loss | token cosine + 0.5 × normalised-state MSE + 0.5 × log-magnitude MSE + pooled cosine | same |
| Held-out token cosine / pooled cosine (release) | 0.9643 / 0.9945 | 0.9699 / 0.9957 |

- **The released encoders were trained in stages:** a first run on captions and word variety, then the run in the table, which started from the first run's weights and added the order variants. A single run from the base encoder with the defaults uses the same loss, rates, schedule and batch mix; its final scores are not measured.
- **Small caption sets are not measured.** The release trained on about 1.4M strings. With a few thousand captions the default step count makes hundreds of passes over the strings (`--dry-run` prints the count): use fewer `--steps`, or `--init prism-60m` to keep what the released encoder learned.
- **Tokens outside the embedding table read as unknown.** The table holds the tokens of your strings (plus the starting encoder's table with `--init`). A word list (`--words`) widens it.

**Time and memory** (RTX A6000, batch 256 × 64 tokens, bf16; the script was checked to train to the same weights as the trainer these were measured with):

| Student | Steps | RTX A6000, compiled | Speed-up from compiling | Peak GPU memory, compiled |
|---|---:|---:|---:|---:|
| Prism 60M | 60k | 1.0 h | 3.03× (3.18× with autotune) | 4.47 GB |
| Prism 140M | 70k | 2.9 h | 2.35× (2.61× with autotune) | 10.16 GB |

Without `--compile`, the same runs take 3.0 h and 7.8 h and peak at 7.19 GB and 15.64 GB. Fused AdamW (on by default with CUDA) alone adds 2-3%. "Autotune" is `--compile-mode max-autotune-no-cudagraphs`; it costs about 4 minutes more at the start. Other GPUs and smaller batches: not measured. Without `--batch`, the script halves the batch until it fits the free GPU memory and says so; the learning rates were tuned at 256.

**Licence.** `train_prism.py` is Apache-2.0, like the rest of this repository. An encoder trained with it is not. It starts from T5Gemma weights and learns from T5Gemma outputs, so it is a Model Derivative of Gemma and falls under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), as do the tokenizer files saved next to it. That is why the released Prism encoders live in their own repositories. Keep a trained encoder apart from Apache-2.0 files, and pass the Gemma terms on to anyone you give it to (the script writes a `NOTICE` into the folder).
