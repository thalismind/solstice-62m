# Semantic Residual Transfer

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

**Result: it doesn't replace training a LoRA.** A network trained on many LoRAs can predict the corrections of those it has seen, but this doesn't carry over to new ones. What transfers is mostly "fill the background". (December 30, 2026)

## Background

A LoRA corrects something the base model gets wrong when you only ask for it in the prompt. With enough LoRAs, one small network might learn what those corrections have in common. Given a new style such as porcelain or amber, it would then predict the correction, with no training for that style.

The *residual* is the part of a LoRA's change that a stronger prompt can't give you. We scored only that part. Otherwise a network could look good just by turning the prompt up.

## Method

- 52 style, poster, scene and holiday LoRAs on the Regular model with the Prism 60M text encoder.
- The base model and each LoRA made predictions from the same noisy images, at 8 noise levels.
- Every score is on subjects left out of training, and on a LoRA left out too, except in the last row. 1 is a perfect prediction. 0 is no better than turning the prompt up or down.
- Variants of one thing (the four console eras, the two outlines) count once in the average. The 95% intervals are bootstraps over the LoRAs counted that way. Each network was trained once, so they don't cover a different training seed.

| Predictor | Average score | 95% interval |
|---|---|---|
| Linear filter, 144 parameters for each of the 8 noise levels (1,152 in all) | -0.06 | -0.12 to -0.01 |
| Average of the other LoRAs' real corrections, weighted by how similar their text is | 0.13 | 0.10 to 0.16 |
| Conv network, 6.9M parameters | -0.01 (median 0.09) | -0.25 to 0.19 |
| Same network, with the LoRA included in training | 0.74 | 0.67 to 0.80 |

The last row shows the network is big enough for the job. It just doesn't generalize.

## What transfers

On the 15 LoRAs that fill the whole canvas (landscapes, posters and square frames), the network scored 0.61 without having seen them. But one fixed picture, the average correction of the other canvas-filling LoRAs, scored 0.68. On the other 37 LoRAs, the network's median was about 0. We split the LoRAs this way after seeing the scores, and have no intervals for these numbers. Read them as an explanation, not as a test.

## Samples

![Spectral: eight subjects drawn with the base prompt, stronger prompt guidance, a blend of other LoRAs, SRT at normal and double strength, a network trained on the LoRA, and the real LoRA](experiment-srt-spectral.png)

![Stained glass: the same eight subjects and methods](experiment-srt-stained-glass.png)

*Rows: "stronger D" turns up the prompt's own effect and needs no training. "SRT" is the network that never saw this LoRA. "Net trained on it" did see it. Every row uses the same seeds.*

SRT misses the pale ghosts of the Spectral LoRA and the flat, thick-lined panels of Stained Glass.

## Findings

- **Try stronger prompt guidance first.** On Spectral it came closer to the idea than SRT did, and it's free.
- **Most of what a LoRA does isn't a stronger prompt.** Only about 10% of the change could be explained that way (95% interval 8 to 13%): the share of its energy (sum of squares) that lies along the prompt's own effect, averaged over the LoRAs. The scripts here take that part out, but don't print the share.

## Limits

One seed per subject in the sheets. Not tested: character LoRAs, sliders, the Turbo models and T5Gemma.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The base model, the text encoder and the LoRAs download on first use.

```sh
D=research/semantic-residual-transfer

# 1. record what every LoRA changes (GPU; about 3.5 GB on disk)
python $D/capture.py --out runs/srt/captures

# 2. the linear filter, the weighted average and the fixed picture (CPU)
python $D/baselines.py runs/srt/captures

# 3. the network: 6 folds, then one trained on every LoRA (GPU)
python $D/network.py runs/srt/captures --out runs/srt/nets

# 4. a sheet for one LoRA (GPU)
python $D/sample.py --captures runs/srt/captures --nets runs/srt/nets --lora spectral --out spectral.png
```

For a quick look, capture less. This works on a CPU too, slowly. The scores won't mean much with so few LoRAs. The network needs `--folds 4` here, because four LoRAs can't fill the usual 6 folds:

```sh
python $D/capture.py --out runs/srt/small --loras gold ice spectral city --subjects 10 --seeds 1
python $D/baselines.py runs/srt/small
python $D/network.py runs/srt/small --out runs/srt/small-nets --folds 4
```

## The code

- [`srt.py`](srt.py): what is measured, the capture files, and the scores.
- [`capture.py`](capture.py), [`baselines.py`](baselines.py), [`network.py`](network.py), [`sample.py`](sample.py): the four steps above.
- [`loras.json`](loras.json): the 52 LoRAs, each pinned to a commit. `fills_canvas` marks the 15 that fill the whole canvas. Variants of one thing (the console eras, the two outlines) are always left out together.
- [`subjects.txt`](subjects.txt): the 128 subjects. Every fifth is a test subject.

This is a cleaned-up version of the code behind the published numbers. Run on the original captures and networks, it gives the scores above.

Test: `python -m pytest research/semantic-residual-transfer/test_semantic_residual_transfer.py`
