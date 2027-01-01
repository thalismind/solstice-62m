# Train a head for another size

Solstice draws 32×32 sprites. A head is a small network around the frozen model that draws another size: 64×64 from a 32×32 sprite, or 16×16 from text. [`train_head.py`](../train_head.py) trains one. Only the new layers train (about 2.5M parameters, a 10 MB file); the Solstice model and the text encoder stay as they are.

To use the published heads, see the [16 px head](https://huggingface.co/ThalisAI/solstice-62m-head16) and the experimental [64 px head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental).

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

For 16 px, add `--size 16`. **16 px training is new here:** so far it has been tested only with a tiny toy model on the CPU, not in a full run. The published 16 px head was trained with a separate script.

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

`python train_head.py train --help` lists the rest.

## Look at it

```sh
python train_head.py sheet --head runs/my-head64/head.safetensors --data my-pairs --val-frac 0.02 --out sheet.png
```

The sheet shows the 32×32 sprite, the head's drawing and the picture from the set. Give it the same `--val-frac` and `--seed`, or `--val-list`, as the run, so that it shows the held-out pairs. Compare a few saved steps by eye: the lowest loss is not always the best drawing.

## How it works

Averaging a noisy 64×64 picture over 2×2 blocks gives a valid noisy 32×32 picture with less noise, so the frozen model can run on it as it is. The head reads the full 64×64 picture, adds what it sees to the model's first layer, and turns the model's last features into a correction on top of its enlarged 32×32 estimate. A 16×16 picture goes the other way: enlarged, with the missing noise added inside each block, it is a valid noisy 32×32 picture with more noise.

While a 64 px head draws, the 2×2 averages of its estimate are held to the 32×32 sprite for most of the steps, down to noise level 0.25. This keeps the design, and is close to the idea of ILVR ([Choi et al. 2021](https://arxiv.org/abs/2108.02938)). Training does the same with each pair's sprite, so the head spends its effort on the detail the sprite cannot hold.

Heads train on a Regular model, not on the Guidance or Turbo ones. A head belongs to the model it was trained on.
