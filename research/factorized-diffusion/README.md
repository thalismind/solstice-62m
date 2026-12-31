# Factorized Diffusion for sprite recolouring and retexturing

**Question.** Can a finished sprite get new colours, or be redrawn in another material, and still be the same sprite?

**Method.** Hold one part of the sprite at every step and let a prompt draw the rest. Recolour holds the outline and the light and dark. Retexture holds the silhouette and the dark outline. Both splitting a sprite into parts and holding a part of a real picture come from Factorized Diffusion ([Geng, Park and Owens 2024](https://arxiv.org/abs/2404.11615)). We compared it with the paper's other method, one prompt for each part, and with simpler ones.

**Result.** Holding the sprite worked best: 98% for recolour and 77% for retexture, at the cost of an ordinary draw. All numbers: [the results page](../../docs/experiments/factorized-diffusion.md).

To just use it, take the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes): [recolour](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#recolour-a-sprite-with-a-prompt) and [retexture](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#retexture-a-sprite). This folder is for reading and comparing the methods.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds; a CPU takes minutes.

**Compare the methods.** `--old` draws the source sprites, `--new` says what they should become:

```sh
python research/factorized-diffusion/edit.py recolour --old "owl, front view" --new "red owl, front view" --out owl.png
python research/factorized-diffusion/edit.py retexture --old "wolf, side view" --new "wolf made of ice, side view" --out wolf.png
```

You get a sheet with a row for each method and a column for each seed. It also prints how well the outline and the light and dark were kept.

**Use your own sprite.** It must be a 32×32 PNG with a transparent background:

```sh
python research/factorized-diffusion/edit.py recolour --source sprite.png --new "blue knight, front view" --out blue.png
```

The default model is Turbo 20-step. For Regular, add `--checkpoint pytorch/d62-1224/teacher.safetensors`.

## The code

- [`guides.py`](guides.py): the two guides, switching prompts, and one prompt for each part. They plug into the sampler in `generate.py`, which is unchanged.
- [`edit.py`](edit.py): the comparison sheet.

FlowEdit and the check for the right colour or material aren't in this code.

Test: `python -m pytest tests/test_factorized_diffusion.py`
