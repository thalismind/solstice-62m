# Semantic Residual Transfer

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [experiments](README.md), [docs index](../README.md).*

**Result: it doesn't replace training a LoRA.** A network trained on many LoRAs can copy the ones it has seen, but it doesn't carry over to new ones. What transfers is mostly "fill the background". (December 30, 2026)

## The idea

A LoRA corrects something the base model gets wrong when you only ask for it in the prompt. With enough LoRAs, one small network might learn what those corrections have in common. Given a new style such as porcelain or amber, it would then predict the correction, with no training for that style.

The *residual* is the part of a LoRA's change that a stronger prompt can't give you. We scored only that part. Otherwise a network could look good just by turning the prompt up.

## The test

- 52 style, poster, scene and holiday LoRAs on the Regular model with the Prism 60M text encoder.
- The base model and each LoRA made predictions from the same noisy images, at 8 noise levels.
- Every score is on a LoRA **and** subjects left out of training. 1 is a perfect prediction. 0 is no better than turning the prompt up or down.

| Predictor | Average score per LoRA |
|---|---|
| Linear filter, 144 parameters | -0.06 |
| Average of the other LoRAs' real corrections, weighted by how similar their text is | 0.13 |
| Conv network, 6.9M parameters | -0.01 (median 0.09) |
| Same network, with the LoRA included in training | 0.74 |

The last row shows the network is big enough for the job. It just doesn't generalize.

## What it learned

On the 15 LoRAs that fill the whole canvas (landscapes, posters and square frames), the network scored 0.61 without having seen them. But one fixed picture, the average correction of the other canvas-filling LoRAs, scored 0.68. On the other 37 LoRAs, the network's median was about 0.

## How it looks

![Spectral: eight subjects drawn with the base prompt, stronger prompt guidance, a blend of other LoRAs, SRT at normal and double strength, a network trained on the LoRA, and the real LoRA](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/experiment-srt-spectral.png)

![Stained glass: the same eight subjects and methods](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/experiment-srt-stained-glass.png)

*Rows: "stronger D" turns up the prompt's own effect and needs no training. "SRT" is the network that never saw this LoRA. "Net trained on it" did see it. Every row uses the same seeds.*

SRT misses the pale ghosts of the Spectral LoRA and the flat, thick-lined panels of Stained Glass. It does give some interesting looks of its own, which may be worth trying as a style remixer.

## Worth keeping

- **Try stronger prompt guidance first.** On Spectral it came closer to the idea than SRT did, and it's free.
- **Most of what a LoRA does isn't a stronger prompt.** Only about 10% of the change could be explained that way.

## Limits

One seed per subject in the sheets. Not tested: character LoRAs, sliders, the Turbo models and T5Gemma.
