# FireFlow: edit locality

*Part of [Solstice 62M](../../README.md). More pages: [FireFlow reconstruction](README.md), [research](../README.md), [docs index](../../docs/README.md).*

**Stage: inference.** At the same number of model calls, does FireFlow change the requested part and leave the rest alone more often than Euler or Heun? **Not on these four sprites.** One blinded AI reader saw every requested change. Only the flower in the bottle got a clear yes for preservation with each solver. In the barrel, all three put apples where the coins had been but drew over the wooden rim.

![Four rows of source and three edits: sprig to flower in a bottle, blue to red flowers on a vase, red to blue ramen bowl, coins to apples in a barrel](locality-blind.png)

*The four review panels, stacked. Each pixel is shown at 6× on grey. The letters were shuffled independently for each row. Look at the vase lip, the front edge of the bowl and the wood above the top gold band.*

## Results

Solstice 62M 1.0 Turbo 20-step with Prism 60M. **Change** and **outside intact** are separate judgements. **Both** requires two yes marks on the same picture. Counts are per solver, not pooled across solvers.

| Solver | Subjects × source seeds each | Steps each way | Calls per edit | Change yes | Outside intact (yes / no / unclear) | Both yes |
|---|---:|---:|---:|---:|---:|---:|
| FireFlow | 4 × 1 | 8 | 9 + 9 | 4/4 | 1 / 2 / 1 | 1/4 |
| Euler | 4 × 1 | 9 | 9 + 9 | 4/4 | 1 / 2 / 1 | 1/4 |
| Heun | 4 × 1 | 5 | 9 + 9 | 4/4 | 1 / 2 / 1 | 1/4 |

For scale, 95% Wilson intervals treating four subjects as independent trials are 51–100% for 4/4 and 5–70% for 1/4. These are hand-picked examples with visible parts to edit, not a random sample. The methods shared the same sources and reader. The tie doesn't establish equivalent solvers.

### What survived?

Each cell gives the letter on the panel and the **outside intact** mark. Since every change was a yes, only a yes here also passed both checks.

| Source ID and request | FireFlow | Euler | Heun | What the reader saw |
|---|---|---|---|---|
| 00991 · sprig → red flower | B yes | C yes | A yes | Bottle edges, reflections and cork stayed in place. |
| 00340 · blue floral pattern → red | B unclear | C no | A no | Euler and Heun reddened the lip. FireFlow kept the gold face but small shoulder details faded. |
| 00629 · red bowl → blue | A no | C unclear | B unclear | With FireFlow the noodles spread over the rim. With Euler and Heun the front edge was hard to place. |
| 00384 · coins → red apples | A no | C no | B no | The fruit covered the front rim. With Heun it also bent the upper band. |

For each solver, **part replacements** got two changes, one intact and one not intact (both yes: 1/2). **Recolours** got two changes, one not intact and one unclear (both yes: 0/2). We kept the unclear marks, not counting them as yes. The [case records](locality.json) include exact prompts, the protected details, ambiguities in the source drawings, the letter keys and all the reader's notes.

## How we judged it

One AI assistant first saw only the sources and requests and recorded which features could change and which should stay. For example, the coins looked like one gold pile rather than separate discs. The reader then saw the labelled A/B/C alternatives without solver names. Marks were fixed before decoding the letters.

- **Change:** is the requested change clearly readable? Wrong or incomplete changes fail even if the rest is an excellent match.
- **Outside intact:** does the rest still look like the same sprite? Minor shading or pixel noise is fine. Reshaping, lost or displaced details and colour spill fail. For recolours the part's shape, pattern and highlights also count. A copy can pass this check alone.
- Each question allowed **yes**, **no** or **unclear**. This was visual judgement, not a human panel or a distance between images. No masks were used.

## How it works

[FireFlow by Deng et al.](https://arxiv.org/abs/2412.07517) reuses a velocity from the last midpoint to predict the next midpoint. The newly evaluated velocity there advances the whole step. We used the numerical updates in [Appendix A, Algorithms 1 and 2](https://arxiv.org/pdf/2412.07517), not the paper's FLUX attention-value replacement. See [implementation credits](README.md#sources), the [public sampler](../../generate.py) and [CLI usage](../../docs/usage.md#fireflow-and-inversion-experimental).

1. Start from the original 32×32 RGBA PNG. Invert from time 0 to 1 under the source prompt at guidance 1. No original noise is supplied.
2. Replace one phrase. Return from 1 to 0 with fresh solver history under the target prompt at embedded guidance 4. Both legs use the same solver, uniform grid and full strength. No palette, reference or LoRA.
3. Match image-model calls rather than steps. FireFlow pays one initial call plus eight midpoints per leg. Euler pays once per step. Heun pays twice except for the final Euler step on each leg. This also changes grid spacing. The comparison doesn't separate inversion from return errors or measure speed.

The **20-step** label identifies the Euler-distilled checkpoint, not the step counts here. Eager PyTorch 2.15.0+cu132 on RTX 3090, batch 1, float32 state and Prism, bfloat16 autocast for the image model. A hook checked the initial state, prompt tensors, guidance and ordered evaluation times: **216 image forwards** across 12 edits, excluding text encoding. The [record](locality.json) stores the time sequence once per solver because all four cases matched; first nine source, last nine target. This is a different question from [reconstructing the same potion](README.md): both prompt and guidance change on return. There is no unchanged-prompt control here.

## Replay

From the repository root after [installation](../../README.md#install), no model weights needed:

```sh
python research/fireflow/fireflow_locality.py
python -m pytest -q research/fireflow tests/test_fireflow.py
```

The [script](fireflow_locality.py) checks the [native RGBA tiles](locality-native.png) (source, FireFlow, Euler, Heun), panel pixels in letter order, [source prompts](../../prior_prompts.txt), phrase substitutions and call grids. It recounts the recorded marks, not a new reading. The [CPU tests](test_fireflow_locality.py) also exercise the real sampler with a stand-in model.

The originals are Regular draws from the [Solstice 1.0 prior dataset](https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1224-dataset/blob/5a966319e1dcf13e8a175aa19103425f266693d7/README.md). The numeric IDs are source seeds. We verified all four original PNG files byte for byte and checked the prompts and seeds against `data/train/metadata.jsonl`. To check the PNG hashes yourself, pass `--priors DIR` with `00991.png`, `00340.png`, `00629.png` and `00384.png` from `data/train/` at revision `5a966319e1dcf13e8a175aa19103425f266693d7`. Don't redraw the sources.

### Optional: run the edits on CUDA

```sh
python research/fireflow/fireflow_locality.py --redraw runs/fireflow-locality
```

Use a new directory. The script uses `pytorch/d62-1224/student-20-step.safetensors` from `ThalisAI/solstice-62m-pixel-art` at `b9dc7667e1dbc1b17d115fed02fcd14d31e9f9f0` and `ThalisAI/solstice-prism-60m-t5gemma2b` at `6a290b0490f7b3dfd824d860019b177c57fa646a`. Weights download on first use. Inversion ignores the seed argument. The script saves PNGs and call traces and reports any difference from the recorded RGBA pixels. The offline checks reproduce the panels and counts exactly, not a second inference run. Different devices or software can give different pixels; the marks apply only to the pictures above.
