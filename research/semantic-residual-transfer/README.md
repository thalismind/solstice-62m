# Semantic Residual Transfer

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

**Result: it doesn't replace training a LoRA.** A network trained on many LoRAs can predict the corrections of those it has seen, but this doesn't carry over to new ones. What transfers is mostly "fill the background". (December 30, 2026)

**As a style remixer: no better than a stronger prompt.** On eight styles without a LoRA, the network didn't bring out the style you ask for. It often adds a look of its own. ([January 1, 2027](#srt-as-a-style-remixer))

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

## SRT as a style remixer

A network that can't replace a LoRA could still give interesting looks. So we took the network trained on all 52 LoRAs and asked for styles that have none: jade, blue and white porcelain, amber, white marble, origami paper, molten lava, steampunk and chalk drawing. Neon is there too, but it is close to the trained Neon Sign LoRA, so it is kept apart and is in no average.

![Jade, molten lava, chalk drawing and neon: eight subjects drawn with the base prompt, stronger prompt guidance, and SRT at normal and double strength](experiment-srt-remix.png)

*Regular, the first of four seeds. SRT leaves jade nearly as it was. It adds purple and green to the lava, turns chalk teal and blotchy, and pulls neon from blue and purple towards green and orange. All the sprites: [Regular](results/remix-regular.png), [Turbo 20-step](results/remix-turbo.png).*

**Setup.** 9 styles, 8 subjects that the network never saw (frog, horse, pirate, windmill, motorcycle, vase, axe, cactus) and 4 seeds: 288 sprites for each row and model. Prompts look like `jade, frog`. Every row has the same prompts and seeds. Prism 60M text encoder, guidance 4. The network only ever saw Regular. We used it on Turbo after a check on four trained styles, with 8 subjects and one seed each. The distance to the real LoRA's sprites on Turbo (root mean square over all channels, 0 to 255) fell from 90 to 78 for spectral, 42 to 39 for stained glass, 68 to 57 for candy cane and 139 to 106 for desert landscape. At double strength it was also lower on all four. The distances are in [`turbo-check.csv`](results/turbo-check.csv); the script isn't in this folder.

| Regular, 30 steps | Right style | Right subject | Good sprite | Empty area filled |
|---|---:|---:|---:|---:|
| Base prompt | 71% | 96% | 68% | - |
| Stronger D x2 | 80% | 91% | **71%** | 7% |
| Stronger D x4 | **81%** | 83% | 68% | 12% |
| SRT | 66% | **97%** | 64% | 7% |
| SRT, double strength | 57% | 90% | 52% | 15% |

| Turbo, 20 steps | Right style | Right subject | Good sprite | Empty area filled |
|---|---:|---:|---:|---:|
| Base prompt | 70% | **97%** | 68% | - |
| Stronger D x2 | 78% | 90% | **69%** | 6% |
| Stronger D x4 | **81%** | 81% | 65% | 11% |
| SRT | 69% | 96% | 66% | 4% |
| SRT, double strength | 69% | 93% | 65% | 11% |

*The eight new styles, 256 sprites for each row.*

- **Right style:** [SigLIP](https://arxiv.org/abs/2303.15343) ([so400m](https://huggingface.co/google/siglip-so400m-patch14-384)) picks the asked style over the other eight and over no style.
- **Right subject:** it picks the right subject of the eight.
- **Good sprite:** both are right, the background isn't filled, and the sprite isn't broken. Filled means over half of the outermost ring of pixels is opaque. Broken means under 5% of the canvas is opaque, or the largest piece has under 80% of the opaque pixels. We chose these cut-offs.
- **Empty area filled:** how much of the base sprite's transparent area became opaque, on average.

**The test.** Before drawing, we decided that SRT would count as useful if it got the style right more often than the better of the two guidance rows, with a 95% interval above 0. It also had to cost no more than 5 points in subjects, filled backgrounds and broken sprites. It failed at both strengths on both models:

| Right style, against stronger D x4 | Regular | Turbo |
|---|---|---|
| SRT | -15 points (-31 to -2) | -12 points (-28 to +2) |
| SRT, double strength | -24 points (-45 to -8) | -12 points (-30 to +2) |

The intervals are bootstraps over the styles and subjects. With eight of each, they are wide.

**What SRT does instead:**

- **On Regular it has its own colours.** Lava turned cooler in all 32 sprites at either strength, and chalk in 30 of 32. Cooler means that the average blue minus red of the opaque pixels is higher than in the base prompt's sprite with the same seed. `remix.py` doesn't measure this; the average colour of every Regular sprite is in [`remix-regular-colour.csv`](results/remix-regular-colour.csv). Porcelain gets paler and greener: SigLIP recognized it in 32 of 32 sprites with the base prompt, in 19 with SRT and in 9 at double strength.
- **On Turbo it does less.** At normal strength the colours inside the shared outline move half as far from the base prompt's as on Regular (30 against 61, RGB distance, 0 to 255 per channel).
- **It fills the background less than it did with posters and scenes.** By the definition above, 1 of the 1,024 SRT sprites of the new styles is filled. That misses pictures that stop just short of the edge. On Regular at double strength, 13 of the 32 origami sprites have over half of their empty area filled, with dark patches around the subject. No other new style has any.
- **Neon got worse.** On Regular, SigLIP recognized 15 of 32 with the base prompt, 30 with stronger D x4, and 3 and 4 with SRT.
- **Chalk drawing can't be judged this way.** SigLIP recognized it in no row, guidance included. It counts as a miss for every row.

**Stronger guidance has a price too:** it can lose the subject. Porcelain pirates turn into jars, and marble ones into balls. Times two is the safer setting.

SigLIP measures whether you get the style you asked for. It doesn't measure whether a look is interesting. If you like the lava or the chalk, SRT is one way to get them.

**The network isn't a download.** Steps 1 and 3 [below](#how-to-run) train one like it, with their default settings. Yours should be close, but not identical. Ours had 8 starting noises per subject for 12 of the LoRAs and 4 for the other 40, and `capture.py` uses 4 for all. Ours also estimated the size of D from every seventh row.

## Findings

- **Try stronger prompt guidance first.** On Spectral it came closer to the idea than SRT did, and it needs no training. On eight styles without a LoRA it also gave the asked style more often than SRT, clearly on Regular.
- **Most of what a LoRA does isn't a stronger prompt.** Only about 10% of the change could be explained that way (95% interval 8 to 13%): the share of its energy (sum of squares) that lies along the prompt's own effect, averaged over the LoRAs. The scripts here take that part out, but don't print the share.

## Limits

One seed per subject in the two sheets under Samples. The remixer test used one network, trained once; the six networks that each left some LoRAs out weren't tried there. Not tested: character LoRAs, sliders and T5Gemma. The scores are for Regular only.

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

# 5. the style remixer: draw, score with SigLIP, make the sheets (GPU). Add --model turbo for Turbo 20-step
python $D/remix.py draw --net runs/srt/nets/net-all.pt --out runs/srt/remix
python $D/remix.py measure --out runs/srt/remix
python $D/remix.py sheet --out runs/srt/remix
```

For the remixer alone, skip step 2 and add `--fold all` to step 3. The defaults of step 3 are 5,000 steps, batch 384, learning rate 6e-4, width 64 and seed 0. Step 5 also makes a sheet with the rows shuffled and a key, so that you can judge them blind.

For a quick look, capture less. This works on a CPU too, slowly. The scores won't mean much with so few LoRAs. The network needs `--folds 4` here, because four LoRAs can't fill the usual 6 folds:

```sh
python $D/capture.py --out runs/srt/small --loras gold ice spectral city --subjects 10 --seeds 1
python $D/baselines.py runs/srt/small
python $D/network.py runs/srt/small --out runs/srt/small-nets --folds 4
```

## The code

- [`srt.py`](srt.py): what is measured, the capture files, and the scores.
- [`capture.py`](capture.py), [`baselines.py`](baselines.py), [`network.py`](network.py), [`sample.py`](sample.py): the four steps above.
- [`remix.py`](remix.py): the style remixer test. Its styles, subjects and seeds are in [`remix.json`](remix.json), and our scores for every sprite in [`results`](results).
- [`loras.json`](loras.json): the 52 LoRAs, each pinned to a commit. `fills_canvas` marks the 15 that fill the whole canvas. Variants of one thing (the console eras, the two outlines) are always left out together.
- [`subjects.txt`](subjects.txt): the 128 subjects. Every fifth is a test subject.

This is a cleaned-up version of the code behind the published numbers. Run on the original captures and networks, it gives the scores above. The scores of each LoRA are in [`lora-scores.csv`](results/lora-scores.csv). Not in this folder: the script for the intervals in the first table, and the scores of the fixed picture.

Test: `python -m pytest research/semantic-residual-transfer/test_semantic_residual_transfer.py`
