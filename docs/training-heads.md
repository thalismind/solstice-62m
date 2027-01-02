# Train a head for another size

Solstice draws 32×32 sprites. A head is a small network around the frozen model that draws another size: 64×64 from a 32×32 sprite, or 16×16 from text. [`train_head.py`](../train_head.py) trains one. Only the new layers train (about 2.5M parameters, a 10 MB file); the Solstice model and the text encoder stay as they are.

To use the published heads, see the [16 px heads](https://huggingface.co/ThalisAI/solstice-62m-head16) (the downscale head and the Atlas head) and the experimental [64 px head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental).

## Prepare the pairs

Make a folder with the pictures and a `pairs.jsonl` file, one line per picture:

```json
{"target": "64/apple.png", "sprite": "32/apple.png", "caption": "red apple, front view"}
```

- `target`: the picture to learn, a PNG at exactly 64×64 (or 16×16).
- `sprite`: the same design at 32×32. Only 64 px heads need it.
- `caption`: what the picture shows, in the style of [Train your own LoRA](lora-quickstart.md).
- `key` (optional): a unique name for the pair. The default is the target's file name.
- `flip` (optional): `false` keeps a picture from being mirrored. By default, pictures are mirrored half the time, with left and right swapped in the caption, except when the caption mentions writing.

Both pictures should be real pixel art on their own grid, with a transparent background. The two sizes have to line up: the head learns what to add to the 32×32 sprite, so a design that moved teaches it the wrong thing.

## Train

```sh
pip install -r requirements.txt
python train_head.py train --data my-pairs --out runs/my-head64 --val-frac 0.02 --compile reduce-overhead
```

For 16 px, add `--size 16`. The published Atlas head was trained this way, for 5 epochs on the 16 px sprites of [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m); its [card](https://huggingface.co/ThalisAI/solstice-62m-head16#training) has the settings. The downscale head was trained with a separate script. To draw with your own 16 px head, run `python generate.py --head path/to/head.safetensors`.

To go on from a head you already have, or a published one, add `--init-head path/to/head.safetensors`.

`--val-frac` holds a random share of the pairs out. If a design has several pictures, list the keys of the held-out pairs in a file and pass `--val-list` instead, so that no design is on both sides.

The run folder gets a head every `--save-every` steps, in two versions: `head_<step>.safetensors` (a fast running average of the weights) and `head_ema2_<step>.safetensors` (a slower one). `head.safetensors` is the last step. `log.jsonl` has the validation losses; `val_anchored` is the one that matches how a 64 px head draws.

| Option | Default | What it does |
|---|---|---|
| `--steps`, `--batch`, `--lr` | 5000, 32, 1e-4 | length, pairs per step, learning rate |
| `--warmup`, `--floor` | 100, 0.2 | warmup steps, and the share of the learning rate left at the end of the cosine decay |
| `--width`, `--blocks` | 128, 4 | size of the new layers |
| `--anchor-until`, `--no-anchor` | 0.25 | 64 px: how long the 32×32 sprite is held, see below |
| `--shift` | 1 for 64 px, 0.5 for 16 px | below 1, training spends more time on fine detail |
| `--text-encoder` | `t5gemma` | the one text encoder to train on |
| `--text-cache` | off | a folder that keeps the encoded captions for the next run |
| `--live-text` | off | encodes each batch's captions during training, for sets with very many captions |
| `--save-state`, `--resume` | off | keep a `state.pt`, and go on from it |
| `--compile`, `--fused-adam`, `--tf32` and others | off | speed options for NVIDIA GPUs, see below |

`python train_head.py train --help` lists the rest.

### Very many captions

By default, every caption is encoded once before training and stays in RAM, about 0.3 MB each: 100,000 different captions need about 30 GB. Captions that mention left or right count twice. If a set has too many for your RAM, add `--live-text`. The text encoder then stays loaded and encodes only the captions of the current batch. Each step takes longer, and the encoder needs GPU memory during training (4.9 GB for `t5gemma`; `--text-encoder t5gemma-fp8` and `prism-60m` need less). It cannot be combined with `--text-cache`.

### Stop and go on

With `--save-state`, the run folder also keeps `state.pt`, rewritten at every save. To finish a stopped run, give the same command again with `--resume runs/my-head64/state.pt` (and without `--init-head`). To train longer, also give a larger `--steps`: it is the new total. The cosine is then stretched to the new end, so the learning rate goes up again at that point. To go on at a constant rate instead, set `--lr` to the rate you want and `--floor 1`.

### Speed options

The last three also work on the CPU, the others only on NVIDIA GPUs. All are off by default. `--compile`, `--fast-bf16`, `--triton-train`, `--share-kv`, `--trim-prompt`, `--sparse-sc` and `--prefetch-sc` do the same as in [LoRA training](lora-blackwell.md), with the same limits. They speed up the frozen model inside the head.

| Option | What it does |
|---|---|
| `--compile reduce-overhead` | compiles the training step. `max-autotune-no-cudagraphs` is the other mode to try; it does not combine with `--triton-train` or `--sparse-sc` |
| `--fast-bf16` | converts the frozen weights once instead of at every use |
| `--triton-train all` | fused kernels for the frozen model's blocks; needs Triton |
| `--fused-adam`, `--tf32` | PyTorch's own faster AdamW and matrix products |
| `--share-kv` | reads the caption once for blocks that run several times |
| `--trim-prompt` | drops text positions that no caption of the set uses |
| `--sparse-sc --prefetch-sc` | runs the first of the two passes only for the pictures that need it |

Before training, one small batch runs with these options off and on, and the run stops if loss or gradient differ too much (`--no-check-optimizations` skips this). The check runs uncompiled. Time a few hundred steps on your own card and set before a long run. The LoRA options `--fuse-ab` and `--ab-*` have nothing to work on in a head, and `--compile blocks`, `--train-graph` and `--fast-prompt` are not available here.

## Look at it

```sh
python train_head.py sheet --head runs/my-head64/head.safetensors --data my-pairs --val-frac 0.02 --out sheet.png
```

The sheet shows the 32×32 sprite, the head's drawing and the picture from the set. Give it the same `--val-frac` and `--seed`, or `--val-list`, as the run, so that it shows the held-out pairs. Compare a few saved steps by eye: the lowest loss is not always the best drawing.

## How it works

Averaging a noisy 64×64 picture over 2×2 blocks gives a valid noisy 32×32 picture with less noise, so the frozen model can run on it as it is. The head reads the full 64×64 picture, adds what it sees to the model's first layer, and turns the model's last features into a correction on top of its enlarged 32×32 estimate. A 16×16 picture goes the other way: enlarged, with the missing noise added inside each block, it is a valid noisy 32×32 picture with more noise.

While a 64 px head draws, the 2×2 averages of its estimate are held to the 32×32 sprite for most of the steps, down to noise level 0.25. This keeps the design, and is close to the idea of ILVR ([Choi et al. 2021](https://arxiv.org/abs/2108.02938)). Training does the same with each pair's sprite, so the head spends its effort on the detail the sprite cannot hold.

Heads train on a Regular model, not on the Guidance or Turbo ones. A head belongs to the model it was trained on.
