# Train your own Solstice

[`train_model.py`](../train_model.py) trains the Solstice base model (the "Regular" model) on your sprites. It can fine-tune the released model or train a new one from random weights. You need one GPU and a folder of captioned 32×32 sprites (for larger ones, see [Other sizes](fine-tuning.md#other-sizes)).

Every number on this page was measured unless it says "plan", "estimate" or "not measured". For the reasons behind the recipe, see [Training from scratch](training-from-scratch.md), [The training data](dataset.md) and [Fine-tuning](fine-tuning.md).

## Contents

- [Which one do I want?](#which-one-do-i-want)
- [Install](#install)
- [Prepare the sprites](#prepare-the-sprites)
- [Fine-tune the released model](#fine-tune-the-released-model)
- [Train from scratch](#train-from-scratch)
- [What the trainer does at start](#what-the-trainer-does-at-start)
- [Presets](#presets)
- [Memory and time](#memory-and-time)
- [Stopping, resuming and what gets saved](#stopping-resuming-and-what-gets-saved)
- [Using the result](#using-the-result)
- [Options](#options)
- [Troubleshooting](#troubleshooting)

## Which one do I want?

| You have | Use |
|---|---|
| 20 to 10,000+ sprites of one style or subject | a LoRA: [`train_lora.py`](../train_lora.py), about 15 minutes (see [Fine-tuning](fine-tuning.md#loras), which explains every option) |
| the same sprites pushed two ways (lighter and darker, say) | a slider: [Double-ended sliders](fine-tuning.md#double-ended-sliders) |
| pairs of input pictures and the sprites they should become | a paired LoRA: [Paired image-to-image training](fine-tuning.md#paired-image-to-image-training) |
| a few thousand sprites or more, and you want to change the model broadly | a full fine-tune: `train_model.py --preset finetune` |
| tens of thousands of designs, and you want a model that is all your own | from scratch: `train_model.py --preset scratch` |

Training from scratch on a small set memorises it: with 4,299 designs our held-out loss turned upward after 12,000 steps (see [dataset.md](dataset.md#data-set-sizes-by-release)). A fine-tune is the better choice for most data sets.

## Install

    pip install torch safetensors numpy pillow transformers

Tested with Python 3.12, torch 2.15, transformers 5.24, safetensors 0.8, numpy 2.5 and pillow 13.0. `transformers` is only used to build the text cache. `wandb` is optional (`--wandb`). The text encoder is `google/t5gemma-2b-2b-ul2`, downloaded from Hugging Face the first time the cache is built (the same encoder `generate.py` uses). If the download is refused, accept the model's terms on its Hugging Face page and log in.

Clone this repository and run the scripts from its folder. The released weights are in `pytorch/`.

## Prepare the sprites

Put your sprites in one folder:

    my-sprites/
      potion-red.png        32x32 RGBA, transparent background
      potion-red.txt        "red potion bottle with a cork stopper, front view"
      knight-01.png
      knight-01.txt
      ...

This is the layout `train_lora.py` reads. Instead of `.txt` files you can write one `captions.jsonl` with a line per image:

    {"file": "knight-01.png", "caption": "knight in steel armour holding a sword, side view, facing left", "design": "knight"}
    {"file": "knight-02.png", "caption": "knight in steel armour with a red cape, front view", "design": "knight"}

| Field | Needed | What it does |
|---|---|---|
| `file`, `caption` | yes | the image and what is drawn in it. See [how to caption](dataset.md#captions): subject, colours, view, which way it faces |
| `design` | no | sprites of the same subject share a design id. The held-out split then holds out whole designs, the measure that shows generalisation. Without it every sprite is its own design |
| `row` | no | the design's short description, used for the design-row caption form. Default: the caption up to its first comma |
| `source` | no | a label for `--source-weights`, to draw some sources more often than others |
| `flip` | no | `false` keeps the sprite from ever being mirrored. Sprites whose caption mentions writing are never mirrored anyway |
| `split` | no | `train`, `holdout_design` or `holdout_sprite`, if you want to choose the held-out set yourself |

Rules the trainer checks before it does anything else: every image is 32×32, has a transparency channel, is not empty, and has a caption. It lists every file that fails (see [Troubleshooting](#troubleshooting)).

**Held-out split.** If the data has no `split`, the trainer holds out 2% of the designs (at least 4, `--holdout`) and scores them at every eval. The choice depends only on `--seed` and the design names, and it is written to `splits.json` in the run folder. Fewer than 20 designs is too little for a split: add sprites, or pass `--holdout 0`.

**Large sets.** From some tens of thousands of sprites, turn the folder into a pack first. A pack is one compressed file, loads in seconds, and also removes held-out sprites that are exact copies of a training sprite:

    python build_pack.py my-sprites data/my-pack
    python train_model.py --data data/my-pack ...

**Short-form rules (optional).** Short forms are cut from each caption by fixed rules. If your captions use words those rules should treat specially, write a small JSON file and name it in the `SOLSTICE_CAPTION_RULES` environment variable for every script that reads the data (`train_model.py`, `build_text_cache.py`, `distill.py`, `train_prism.py`):

    {"drop": [["\\bold\\s+", ""]],
     "when": "\\blit\\b", "subject": "\\b(?:lantern|lamp)\\b", "prefix": "lit", "already": "\\blit\\b"}

- `drop`: pattern and replacement pairs applied to every short form (here, "old" is left out).
- `when`, `subject`, `prefix`: if the full caption matches `when` and the short form holds a `subject` word, the short form starts with `prefix` ("brass oil lamp, lit, side view" gives "lit brass oil lamp" and "lit lamp"). `already` stops a second prefix.
- Use the same file for the cache and the run: the rules change which strings the run looks up.

Without the variable no extra rules apply.

## Fine-tune the released model

    python train_model.py --data my-sprites --out runs/my-finetune --preset finetune

That is the whole job. The trainer checks the sprites, builds the text cache, loads the released 1.0 (d62-1224) Regular model from `pytorch/d62-1224/teacher.safetensors` (it downloads the file if it is not there), picks a micro-batch that fits your GPU, and trains.

To see the plan and check that everything fits before you commit the time:

    python train_model.py --data my-sprites --out runs/my-finetune --preset finetune --dry-run

A dry run checks the data, builds the text cache, prints every setting, runs four trial steps to time them and measure memory, and saves nothing.

To start from another model, give `--init`: a release name (`--init l62-1204 --model l62-1204`) or a `.safetensors` file, such as one of your own runs.

The `finetune` preset is a plan, not a measured recipe: full fine-tunes of Solstice itself have not been measured yet (see [Fine-tuning](fine-tuning.md#full-fine-tunes) for what was measured on an earlier model). Judge your run by its held-out loss and its sample sheets.

## Train from scratch

    python train_model.py --data data/my-pack --out runs/my-model --preset scratch

The `scratch` preset is the d62-1211 recipe with its step counts scaled to your data: about 170 passes over the training sprites, at most 280,000 steps.

The released model's exact recipe, as it was run (280,000 steps at batch 256, about 49 hours on one 48 GB card):

    python train_model.py --data data/my-pack --out runs/my-model --preset d62-1211

The same recipe written out as flags:

    python train_model.py --data data/my-pack --out runs/my-model --preset manual --model d62-1211 --compile \
        --batch 256 --muon-lr 0.015 --adamw-lr 3e-4 --warmup 1000 --ema 0.9995 --flip aware \
        --t-mean 0.25 --t-mean-ramp 40000,90000 --p-row 0.15 --p-short 0.15 --p-empty 0.1 \
        --steps 280000 --cooldown-from 228000 --cooldown-floor 0.2 \
        --save-every 6000 --eval-every 6000 --images-every 6000 \
        --save-every-cooldown 2000 --eval-every-cooldown 2000

The d62 run also drew one older source of sprites at half the weight of the rest (`--source-weights "older-set=1,default=2"`, matching the `source` labels of its data). That depends on your data, so no preset sets it.

## What the trainer does at start

1. **Reads and checks the data**, and makes the held-out split.
2. **Builds or tops up the text cache** (`--cache`, default `<data>/text_cache`). The frozen T5Gemma-2b encoder runs once for every caption string the run can use: the full caption, the design row, the short forms, the mirrored form of each (left and right swapped), the sheet prompts and the empty caption. If the cache is missing, it is built. If it exists, only the missing strings are encoded, into a new shard. If nothing is missing, the encoder is never loaded. The encoder is unloaded and its memory freed before training.
3. **Checks every caption form against the cache.** A missing string stops the run here, before step 0, not hours in.
4. **Prints the settings and the plan** (steps, passes over the data, micro-batch, number of saves and evals, disk use) and writes them to `config.json` and `plan.json`.
5. **Trains**, with an eval and sample sheets at fixed steps.

What the text cache costs:

| | Measured |
|---|---|
| Speed | 110 strings per second on an RTX PRO 5000 Blackwell (bf16), beside a training run |
| GPU memory while encoding | 5.5 GB peak |
| Disk | about 152 KB per string (int8 token states, 64 × 2304) |
| Strings per sprite | about 2 for our data (980,155 strings for 423,907 sprites, with short forms). A small set of varied sprites has more, up to about 8 per sprite, because fewer sprites share a design row or a short form (estimate) |

So 5,000 sprites need about 1.5-6 GB of disk and 2-6 minutes at that speed (estimate); a full build for the d62 set was 2.2 hours and about 130 GB. Encoding on a CPU works but is slow: not measured.

To build the cache ahead of time or on another machine, [`build_text_cache.py`](../build_text_cache.py) runs the same code: `python build_text_cache.py my-sprites`. With `--list` it only reports how many strings are missing.

## Presets

A preset fills in the schedule. Flags you give always win over the preset, and the plain defaults (shown in `--help`) apply to everything a preset leaves alone.

| Setting | `finetune` | `scratch` | `d62-1211` |
|---|---|---|---|
| Starting weights | the released model (`--init`, default the `--model` release) | random | random |
| Steps | about 26 passes over the data, 1,000 to 25,000 | about 170 passes, 2,000 to 280,000 | 280,000 |
| Batch | 256 | 256 | 256 |
| Muon / AdamW rate | 0.005 / 1e-4 (one third) | 0.015 / 3e-4 | 0.015 / 3e-4 |
| Warmup | a re-warm over 500 steps (a tenth of the run if shorter) | 1,000 steps (a tenth of the run if shorter) | 1,000 steps |
| Decay | cosine from 20% of the run to 0.2× | cosine from 81% of the run to 0.2× | cosine from step 228,000 to 0.2× |
| EMA | 0.9995 from 40,000 steps, 0.999 from 4,000, else 0.99 | the same rule | 0.9995 |
| Timestep shift (`--t-mean`) | none | 0.25, ramped to 0 between 14% and 32% of the run | 0.25, ramped to 0 from step 40,000 to 90,000 |
| Caption mix | row 0.15, short 0.15, empty 0.1 | the same | the same |
| Saves and evals | 10 over the run | about 46 over the run, three times as dense during the decay | every 6,000 steps, every 2,000 during the decay |
| `torch.compile` | off | off | on |

- `d62-1211` is the recipe the released model was trained with. `scratch` on a set the size of d62's gives the same schedule.
- `finetune` follows the fine-tunes measured on an earlier, smaller model (one third of the rates, 500 warmup steps, a long cosine decay) and our plan for Solstice (a short re-warm, then a decay to 0.2×). Its values are a plan.
- The EMA rule for short runs is a choice, not a measurement: an EMA of 0.9995 averages about 2,000 steps, too long for a run of a few thousand.
- `--preset manual` sets nothing: you give the schedule with flags.

**Two EMAs.** `--ema2 0.999875` keeps a second, slower average beside the first and saves it as `ema2_<step>.safetensors`. Evals and sheets use the first. Compare the two files by eye when you pick a checkpoint.

## Memory and time

`--batch` is the number of sprites one optimizer step sees. `--accum` splits it into micro-batches that go through the model one after another. The step is the same; only the memory changes. By default the trainer picks `--accum` from the free GPU memory, and if the first steps still run out of memory it doubles `--accum` and tries again.

Peak GPU memory of the d62 layout, bf16:

| Micro-batch | `--accum` at batch 256 | `torch.compile` | Peak GPU memory | Fits a card of |
|---:|---:|---|---:|---|
| 256 | 1 | on | 33.9 GB | 48 GB |
| 128 | 2 | off | 30.9 GB | 48 GB |
| 128 | 2 | on | 17.9 GB (measured on an RTX 4090 and an RTX 5090) | 24 GB |
| 64 | 4 | off | 16.2 GB | 24 GB |
| 64 | 4 | on | 9.9 GB (measured on an RTX 4090) | 12 GB |
| 32 | 8 | off | 8.8 GB | 12 GB |
| 16 | 16 | off | 5.0 GB | 8 GB |

- The four rows without `torch.compile` were measured on an RTX A6000 with a small sprite pack on the GPU. The sprites themselves live on the GPU too: add about 2 MB per 1,000 sprites from a pack and 4 MB from a folder (0.8 GB for the d62 pack).
- Batch 256 in one piece without `torch.compile` does not fit a 48 GB card (about 60 GB, estimate from the rows above), so the trainer uses two micro-batches there.
- The `torch.compile` rows at micro-batch 128 and 64 were measured on 2026-12-28 on an RTX 4090 and an RTX 5090 (public 1.0 recipe, batch 256, both EMAs, 200 sprites from the public prior dataset). Micro-batch 256 with `torch.compile` ran out of memory on the 32 GB RTX 5090 (29.8 GB allocated of 31.4 GB), so a 24 GB card needs `--accum 2` or more. The 5090 run at micro-batch 64 did not log its peak. Compile-on memory at micro-batch 32 and 16: not measured. The two compile settings use different memory, so compare the compile-on rows with each other and the off rows with each other.
- With `--accum` above 1 the trainer still makes one extra forward pass over the whole batch without gradients (for self-conditioning). It is inside the numbers above.

Step time, d62 layout, batch 256, `torch.compile` on, one micro-batch:

| GPU | Time per step | 280,000 steps |
|---|---|---|
| RTX PRO 5000 Blackwell, 48 GB | 0.54 s | about 42 h of steps; the d62 run took 49.1 h wall-clock with its 64 evals |
| RTX A6000, 48 GB | 0.93 s | about 72-76 h (estimate) |

Measured on other cards (2026-12-28, `torch.compile` on, steady-state mean from step 100, public repo code at 9653898, torch 2.16.0+cu132, driver 595.112.13). The last column is the 336,000 steps of the 1.0 recipe, steps only; the reference PRO 5000 run was 0.47 s per step, 43.7 h of steps and 50.1 h wall-clock with evals.

| GPU | Micro-batch x `--accum` | Time per step | 336,000 steps, steps only | Peak GPU memory |
|---|---|---:|---:|---:|
| RTX 5090, 32 GB | 256 x 1 | out of memory | - | - |
| RTX 5090, 32 GB | 128 x 2 | 0.3705 s | 34.6 h | 17.9 GB |
| RTX 5090, 32 GB | 64 x 4 | 0.4032 s | 37.6 h | not logged |
| RTX 4090, 24 GB | 128 x 2 | 0.5077 s | 47.4 h | 17.9 GB |
| RTX 4090, 24 GB | 64 x 4 | 0.5476 s | 51.1 h | 9.9 GB |

With evals (scaling the 1.0 run's 6.3 h of evals and saves by step time), the 1.0 recipe would take about 54 h on an RTX 4090 and about 40 h on an RTX 5090 at micro-batch 128 (estimates, not measured end to end).

- **Other cards, other micro-batches and runs without `torch.compile`: step time not measured.** The trainer prints its own speed and time left after the first steps, and `--dry-run` times four steps on your card before you start.
- **`torch.compile`** is off by default, because it needs a working C compiler and its first step takes minutes. Every reference run of ours used it. Turn it on with `--compile` for long runs.
- **CPU and Apple GPUs (MPS)** run in fp32 and are only good for a smoke test of a few steps: speed not measured. MPS has not been tested.
- **A fine-tune costs the same per step** as training from scratch. It only needs far fewer steps.
- **Disk.** One saved model is 246 MB and the resume state is 828 MB (d62). The plan printed at start adds them up for your schedule. Before each save the trainer checks the free space, and skips the save with a warning if it would not fit.

## Stopping, resuming and what gets saved

In the run folder:

| File | What it is |
|---|---|
| `config.json`, `plan.json`, `model_config.json` | every setting of the run, the plan, and the model layout |
| `splits.json` | which sprite is in which split (sprite folders) |
| `log.jsonl` | loss, gradient norm, rate and speed every `--log-every` steps |
| `metrics.jsonl` | one line per eval: held-out design loss, held-out sprite loss, train loss, text gain, loss per noise level |
| `heldout_designs_<step>.png`, `seen_designs_<step>.png` | for up to 24 designs: the real sprite, then five generations from its caption |
| `prompts_<step>.png` | fixed prompts × 8 seeds. 16 built-in prompts, or your own with `--prompts FILE` |
| `ema_<step>.safetensors` | the model at each save (EMA weights). `ema2_<step>` with `--ema2` |
| `ema.safetensors` | the model at the end of the run |
| `state.pt` | the latest full training state: weights, EMAs, both optimizers, step |

**Resume** a stopped run with:

    python train_model.py --resume runs/my-finetune

It reads the run's own settings and continues from `state.pt`, which is rewritten at every save (`--save-every`). Flags you add still win, so `--resume runs/my-finetune --steps 40000` also lengthens the run. A resume restores the weights, both EMAs, both optimizers and the step exactly. The random draws after it are a new stream, so a resumed run is not bit-for-bit the run that was never stopped.

The trainer refuses to start in a folder that already holds a run unless you pass `--resume` or `--overwrite`.

**If the loss becomes NaN or infinite**, the trainer stops before applying that step and saves nothing from it. `state.pt` still holds the last good save. Resume from it, usually at lower rates (`--resume RUN --muon-lr ... --adamw-lr ...`).

## Using the result

Every `.safetensors` file the trainer writes is a Regular model with the standard metadata, so the other scripts load it directly:

    python generate.py runs/my-finetune/ema.safetensors --prompt "red potion bottle" --output potion.png
    python train_lora.py train --checkpoint runs/my-finetune/ema.safetensors --data my-style --out runs/my-lora

**Pick a checkpoint, don't just take the last one.** Compare `metrics.jsonl` and the sheets across saves. In our runs the best checkpoints came before the end of the decay: mid-decay for l62-1204, 268k of 280k for d62-1211 (see [Training from scratch](training-from-scratch.md#picking-the-checkpoint-to-release)).

A model with your own layout (`--config my.json`) needs its config file kept under `configs/`, because the scripts find a model's config by the name stored in the file.

## Options

From `python train_model.py --help`. Values in square brackets are the plain defaults; presets change them.

    options:
      -h, --help            show this help message and exit
      --data DATA           a folder of 32x32 RGBA PNGs with captions, or a pack (build_pack.py)
      --out OUT             run folder
      --preset {finetune,scratch,d62-1211,manual}
                            default: finetune with --init, else scratch
      --resume RUN_DIR      continue this run from its state.pt with its saved settings (flags given now still
                            win)
      --dry-run             check the data, build the text cache, print the plan, time a few steps; no training
      --overwrite           start again in an --out folder that already holds a run
      --model MODEL         model config name in configs/ (default d62-1211)
      --config CONFIG       a model config file instead of --model
      --cache CACHE         text cache folder (default: <data>/text_cache); built or topped up automatically
      --no-cache-build      never load the text encoder: a caption missing from the cache is an error
      --cache-batch CACHE_BATCH
                            strings per text-encoder batch while building the cache (256)
      --cache-in-ram        read the text cache into RAM instead of memory-mapping it
      --device DEVICE       auto (default), cuda, cuda:1, mps, cpu
      --precision {auto,bf16,fp32}
                            autocast precision of the model passes (auto: bf16 on CUDA, else fp32)
      --compile, --no-compile
                            torch.compile the model: faster steps after a slow first one (off, except in the
                            d62-1211 preset)
      --ckpt                gradient checkpointing in the 8x8 core (less memory, slower)
      --accum ACCUM         split each batch into this many micro-batches (default 0: picked from free GPU
                            memory)
      --seed SEED           model init, batch order, noise, held-out split (0)

    fine-tune and resume:
      --init INIT           start from these weights: a release name (d62-1211) or a .safetensors Regular model
      --init-drop-text      with --init: keep the fresh text projections and pooled-text MLP
      --rewarm REWARM       with --init: ramp the rate linearly over this many steps from --start-step, in place
                            of --warmup
      --start-step START_STEP
                            with --init: the step number to continue the schedule from
      --resume-state RESUME_STATE
                            a state.pt to resume exactly (weights, EMAs, optimizers, step); --resume RUN_DIR
                            sets it for you

    optimizers and schedule (plain defaults in brackets; presets change them):
      --steps STEPS         [12000]
      --batch BATCH         sprites per optimizer step [256]
      --muon-lr MUON_LR     [0.015]
      --adamw-lr ADAMW_LR   [3e-4]
      --warmup WARMUP       [1000]
      --cooldown-from COOLDOWN_FROM
                            start the cooldown at this step and end it at --cooldown-floor [0: cosine over the
                            last 15% to 1/30]
      --cooldown-floor COOLDOWN_FLOOR
                            with --cooldown-from: the final rate as a fraction of the full rate [1/30]
      --cooldown-shape {cosine,restarts}
                            [cosine]
      --restart-cycles RESTART_CYCLES
                            [3]
      --restart-decay RESTART_DECAY
                            [0.5]
      --wd-const            keep rate x weight decay at its full-rate value while the rate changes
      --ema EMA             EMA decay; evals, sheets and ema_*.safetensors use these weights [0.999]
      --ema2 EMA2           a second EMA decay kept alongside, saved as ema2_*.safetensors [0: off]
      --t-mean T_MEAN       logit-normal mean of t; > 0 = toward noise [0]
      --t-std T_STD         [1.0]
      --t-mean-until T_MEAN_UNTIL
                            step at which --t-mean switches to 0 [0: never]
      --t-mean-ramp T_MEAN_RAMP
                            START,END: --t-mean ramps linearly to 0 between these steps

    data and captions:
      --holdout HOLDOUT     share of designs held out for evals when the data has no splits [0.02]; 0 = none
      --p-row P_ROW         share of samples trained on the design row [0.2]
      --p-short P_SHORT     share trained on a short form of the caption [0]
      --p-reorder P_REORDER
                            share trained on a reordered variant of the caption [0]
      --reorder-variants REORDER_VARIANTS
                            variants file for --p-reorder [<data>/reorder_variants.jsonl]
      --p-empty P_EMPTY     share trained on the empty caption, for guidance [0.1]
      --flip {aware,all,off}
                            mirror sprites with p = 0.5 (and their captions): aware = not where the caption
                            mentions writing [aware]
      --source-weights SOURCE_WEIGHTS
                            sampling weight per record source prefix, e.g. "old-set=1,default=2"
      --upweight-ids UPWEIGHT_IDS
                            jsonl of {id}: train records with these ids are drawn --upweight times as often
      --upweight UPWEIGHT
      --design-frac DESIGN_FRAC
                            train on this share of the training designs (whole designs) [1]

    saving, evals and logs:
      --save-every SAVE_EVERY
                            every N steps: ema_<step>.safetensors and state.pt [0: only at the end]
      --save-every-cooldown SAVE_EVERY_COOLDOWN
                            also save every N steps once the cooldown has started
      --eval-every EVAL_EVERY
                            [3000]
      --eval-every-cooldown EVAL_EVERY_COOLDOWN
                            also eval (with sheets) every N steps once the cooldown has started
      --images-every IMAGES_EVERY
                            sheets every N steps [every second eval]
      --no-sheets           evals without sample sheets
      --prompts PROMPTS     a text file of prompts for the prompt sheet, or "none" [a built-in list of 16]
      --log-every LOG_EVERY
                            [100]
      --wandb
      --wandb-project WANDB_PROJECT

## Troubleshooting

| What you see | What to do |
|---|---|
| `N of M sprites have problems: ... 64x64; sprites are 32x32` | Use art drawn at 32 px. Don't shrink larger images: downscaled art teaches blurry pixels (see [What hurts](dataset.md#what-hurts)) |
| `... mode RGB has no transparency` | Save the sprite as RGBA with a transparent background |
| `... no caption` | Add `<name>.txt` or a line in `captions.jsonl`. Every sprite needs its own caption |
| `no .png files` | `--data` must be the folder that holds the PNGs (not its parent), or a pack |
| `too little data for a held-out split` | Fewer than 20 designs. Add sprites, or pass `--holdout 0` to train without held-out evals |
| `N caption strings are not in the text cache` | Only with `--no-cache-build`. Run without it, or run `build_text_cache.py` on the data |
| The text encoder fails to download | Accept the license of `google/t5gemma-2b-2b-ul2` on Hugging Face and log in, or build the cache on a machine that has it and copy the folder |
| `out of GPU memory: retrying with --accum N` | Normal on small cards: the trainer found the micro-batch that fits. If it still fails at micro-batch 1, another program is using the GPU |
| The first step takes minutes with `--compile` | Normal: the model is being compiled. Without a C compiler `torch.compile` fails; leave `--compile` off |
| `STOPPED at step N: the loss or its gradient is not finite` | Resume from the last save at lower rates. In a fine-tune, try half of `--muon-lr` and `--adamw-lr` |
| `WARNING: step N not saved: ... GB free` | The disk is nearly full. Free space; the next save will be tried again |
| `... already holds a run` | Continue it with `--resume RUN`, or start over with `--overwrite` |
| Held-out loss rises while training loss falls | The model is memorising. Stop earlier (pick an earlier `ema_<step>` file), use fewer steps, or add designs |
| Sheets look blurry or soft | Check the data for downscaled or painted art before changing settings |
| Sprites ignore short prompts | Keep `--p-short` and `--p-row` at 0.15, as the presets set them |
| Left and right are confused | Captions must say which way things face ("facing left"). Mirrored sprites are trained on the caption with left and right swapped |
