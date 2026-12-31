# Stretched position encoding for higher-resolution sampling

**Question.** Can the 32×32 model draw a 48×48 sprite without any training?

**Method.** Run it on the larger canvas in one piece, with its position encoding extended or stretched, or as four overlapping patches. Try each from noise and from an enlarged 32×32 sprite.

| `--methods` | What it does |
|---|---|
| `sprite` | the ordinary 32×32 sprite |
| `extended` | the whole canvas, positions counted on past the edge |
| `stretched` | the whole canvas, the trained positions spread over it |
| `patches` | four 32×32 patches, blended at every step |
| `hires` | finish at 32×32, enlarge, add noise, finish at 48×48 with stretched positions |
| `hires-patches` | the same, finished in patches |
| `partial` | stop at 32×32 part of the way, enlarge, carry on with stretched positions |

**Result.** Yes, with stretched positions. Extended positions and patches repeat the subject. All numbers and sources: [the results page](../../docs/experiments/stretched-position-encoding.md).

To just use it, take [Pixel Art 48 px Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#48-px-sprites) in the ComfyUI nodes. This folder is for reading and comparing the methods.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds; a CPU takes minutes.

```sh
python research/stretched-position-encoding/draw.py "grey owl on a branch, front view" --out owl.png
```

You get a sheet with a row for each method and a column for each seed. `--methods sprite stretched` draws only those rows, and `--level` sets where `hires` and `partial` go to 48×48 (default 0.6).

The default model is Turbo 20-step. The results page used Regular: add `--checkpoint pytorch/d62-1224/teacher.safetensors`.

## The code

- [`canvas.py`](canvas.py): the model on a canvas of any size that divides by 4, the patches, and the sampler. `model.py` is unchanged.
- [`enlarge.py`](enlarge.py): 32×32 to 48×48 with [Scale3x](https://www.scale2x.it/algorithm).
- [`draw.py`](draw.py): the methods and the sheet.

Test: `python -m pytest tests/test_stretched_position_encoding.py`
