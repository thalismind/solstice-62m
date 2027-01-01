# FireFlow for sprite reconstruction

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

**Stage: inference.** Can FireFlow bring a sprite closer to its original colours than Euler or Heun for the same number of model calls? **Short answer: yes on the one potion we checked.** All three kept exactly the same silhouette. None recovered the colours exactly.

For a change of prompt rather than a round trip, see [FireFlow: edit locality](edit-locality.md).

FireFlow is an experimental option in [generate.py](../../generate.py) ([CLI instructions](../../docs/usage.md#fireflow-and-inversion-experimental)) and in the [ComfyUI Pixel Art Sampler and Pixel Art Edit](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#fireflow) as `pixel_art_fireflow`. For a plain round trip in Pixel Art Edit, use `rf_inversion` with `gamma` and `eta` both at 0.

![A red potion bottle with a loop and a gold star, followed by the FireFlow, Euler and Heun reconstructions](sheet.png)

*Shown at 7× without smoothing. In the Euler column the pale reflection above the liquid looks pinker and the yellow centre of the star looks more orange.*

## Background

Inversion takes a finished sprite back towards noise. Running the model the other way with the same prompt should give the sprite back. Each solver follows the path in a few steps, so even without a change of prompt it can miss the original.

[Deng and others](https://arxiv.org/abs/2412.07517) proposed FireFlow to make inversion and editing more accurate without paying for two model calls at every step. We used their midpoint solver, not the part that copies attention values from inversion into a FLUX edit.

## How it works

1. Start at the sprite (time 0). Ask the model for the velocity there and use it to predict the picture halfway to the next time on the grid.
2. Ask for the velocity at that midpoint. Use **this new velocity** to move the full step from the starting picture.
3. On later steps, reuse the previous midpoint velocity to predict the next halfway picture. Only the new midpoint costs a call.
4. At time 1, keep the inverted picture but discard the velocity. Start again in the opposite direction on the same grid, with the same prompt.

That makes eight steps cost nine calls each way. Euler uses one call per step. Solstice's Heun uses two except on the last step of **each** direction, where it uses one. So five Heun steps also cost nine calls.

## Results

Solstice 62M 1.0, Turbo 20-step and Prism 60M, CPU. One subject, one source seed. The table counts actual image-model calls, not text encoding or the one-off draw of the source.

| Solver | Subjects × seeds | Steps each way | Calls (invert + redraw) | Changed silhouette pixels | Mean absolute RGB error ↓ |
|---|---:|---:|---:|---:|---:|
| **FireFlow** | 1 × 1 | 8 | 9 + 9 | 0 | **1.43** |
| Euler | 1 × 1 | 9 | 9 + 9 | 0 | 6.89 |
| Heun | 1 × 1 | 5 | 9 + 9 | 0 | 4.19 |

**How we judged it.** We counted every pixel that switched between clear and opaque (alpha channel above zero in the model output). We then averaged the absolute differences in red, green and blue over the 387 pixels opaque in both pictures, on a 0–255 scale. We clipped the reconstructed colours to range **before** measuring, but didn't round them to PNG values. The script recorded the [measurements and noise levels at each model call](results.json). An AI assistant also checked the sheet by eye with the labels visible; that check didn't enter the scores.

**What went wrong.** Euler kept the outline but shifted the colours inside it. Heun reduced that error and FireFlow reduced it further. Even FireFlow's small error means this wasn't a lossless round trip.

## Settings

- **Source:** `a red potion bottle`, seed `42`, Euler, 20 steps, guidance 4, batch 1. We converted the draw to [8-bit RGBA](source.png) before inversion. None of the solvers saw the original noise or the unrounded draw.
- **Both directions:** `a red potion bottle`, guidance 1, uniform grid, full strength (1.0). Inversion doesn't use a random seed. No palette, reference or LoRA.
- **Weights:** `pytorch/d62-1224/student-20-step.safetensors` from `ThalisAI/solstice-62m-pixel-art` (revision `b9dc7667e1dbc1b17d115fed02fcd14d31e9f9f0`) and `prism-60m` from `ThalisAI/solstice-prism-60m-t5gemma2b` (revision `6a290b0490f7b3dfd824d860019b177c57fa646a`).
- **Run:** Python 3.14.3, PyTorch 2.15.0, Transformers 5.24.1, CPU float32, four PyTorch threads. Rounding can differ between systems.

## Limits

This is a CPU development check on one sprite drawn by the same model, not a success rate or an estimate across seeds. It doesn't tell us which solver is better for other sprites, changing a prompt or drawing from scratch. Turbo was distilled for Euler. We didn't compare speeds, and the call counts here don't cover extra calls for classifier-free guidance on Regular.

## How to run

From the top of the repository after [installing](../../README.md#install):

```sh
python research/fireflow/reconstruct.py --out runs/fireflow
```

The weights download on first use. This draws the source once, runs all three round trips on CPU, prints the table values and writes `source.png`, `sheet.png` and `results.json` under `runs/fireflow`.

To redraw just the FireFlow result from the supplied source with the CLI:

```sh
python generate.py pytorch/d62-1224/student-20-step.safetensors \
  --device cpu --text-encoder prism-60m --init-image research/fireflow/source.png \
  --source-prompt "a red potion bottle" --prompt "a red potion bottle" \
  --strength 1 --guidance 1 --sampler fireflow --steps 8 --output potion.png
```

## The code

- [reconstruct.py](reconstruct.py) calls the public sampler, records the noise level at each model call, measures the errors and draws the sheet.
- [test_fireflow.py](test_fireflow.py) checks the comparison on a toy model and the colour and silhouette calculations. The [sampler tests](../../tests/test_fireflow.py) check midpoint reuse and reversal.

Test without weights after installing `requirements-dev.txt`: `python -m pytest research/fireflow/test_fireflow.py tests/test_fireflow.py`

## Sources

- **Adapted:** Yingying Deng, Xiangyu He, Changwang Mei, Peisong Wang and Fan Tang, [FireFlow: Fast Inversion of Rectified Flow for Image Semantic Editing](https://arxiv.org/abs/2412.07517), [Appendix A, Algorithms 1 and 2](https://arxiv.org/pdf/2412.07517). We used the numerical updates in both directions.
- **Reference implementation:** the authors' [denoise_fireflow](https://github.com/HolmesShuan/FireFlow/blob/main/src/flux/sampling.py#L185-L248) ([Apache-2.0](https://github.com/HolmesShuan/FireFlow/blob/main/LICENSE)). Solstice adapts the way it saves and reuses midpoint velocities to the sprite model's uniform grid.
- **Ours:** the matched call budgets, potion draw, measurements and sheet.
