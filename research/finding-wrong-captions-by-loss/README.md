# Finding wrong captions by loss

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can the model itself tell you which captions in a training set are wrong? **Short answer: a caption from another picture, nearly always, even before any training. One wrong detail, only some of the time.** A LoRA trained on the style finds more of those. This is from sprites the model drew itself, which are an easy case.

**The trainer can do this** while it trains: `train_lora.py --score-images` scores every sprite and writes a list of flags. The code here checks a folder without training anything.

![96 sprites of animals, vehicles, people and objects](results/base-sprites.png)

*The sprites of the test, drawn by the base model: two for each caption. Every one of them then gets a wrong caption in up to five ways.*

## Background

A diffusion model learns by removing noise from pictures, with the caption as a hint. If the caption fits, the hint helps and the error goes down. If it doesn't, it helps less, or hurts.

[Diffusion Classifier](https://arxiv.org/abs/2303.16203) uses this to classify pictures: try every class as the prompt, and the one with the lowest error wins. We turn the question around. The caption is given, and we ask how much it helps.

**Comparing the error with and without the text isn't new.** [DiffusionITM](https://arxiv.org/abs/2305.16397) does it to match pictures and texts. [Self-Purifying Flow Matching](https://arxiv.org/abs/2509.19091) does it to find wrong labels during training: if the loss with the label is higher than without it, the label is suspicious.

Finding wrong labels from a model's own errors is older still. [Confident Learning](https://arxiv.org/abs/1911.00068) and the [Area Under the Margin](https://arxiv.org/abs/2001.10528) do it for classifiers. Our code came from none of these.

## Method

1. Add noise to the sprite at four levels, 0.6, 0.7, 0.8 and 0.9, twice each.
2. Let the model predict it back with the caption, and again with a **reference**: the LoRA's trigger alone, or an empty prompt if there is none. The same noise both times.
3. The score is *loss with the caption / loss with the reference*. Sort by it, and read the captions from the top.

That is 16 model runs for each sprite. The loss is the trainer's own, which counts the sprite and its outline more than the empty background.

**Why divide?** Some sprites are harder to predict than others with any caption, for example those with many colours and edges. Dividing by the reference takes most of that out.

## Results

The model first draws 96 sprites: 48 captions with 2 seeds, of animals, vehicles, people and objects. So each sprite starts with the right caption, the one it was drawn from. Then we give sprites a wrong one on purpose, one kind at a time:

| Kind | What is wrong | Example for "brown horse, side view, facing right" |
|---|---|---|
| Far | the caption of another subject, seen from another side | "white cat, front view" |
| Near | the caption of another subject, seen from the same side | "grey wolf, side view, facing right" |
| View | the view | "brown horse, front view" |
| Side | left for right | "brown horse, side view, facing left" |
| Colour | one colour word | "pink horse, side view, facing right" |

- **Rank** is the chance that a sprite with a wrong caption ranks above another with its right one: 0.5 is a guess, 1 is perfect. In brackets: 95% bootstrap intervals over the sprites.
- **Found** is the share of the wrong captions in the worst 10% of the list, when 5% of the set is wrong. Averaged over 200 random picks.

Regular model, Prism 60M text encoder. Each cell: rank, then found.

| Kind | Plain sprites, base model | Watercolour sprites, base model | Watercolour sprites, with the LoRA |
|---|---|---|---|
| Far | 1.00 (1.00 to 1.00), 100% | 1.00 (1.00 to 1.00), 100% | 1.00 (1.00 to 1.00), 100% |
| Near | 1.00 (1.00 to 1.00), 100% | 1.00 (0.99 to 1.00), 98% | 1.00 (1.00 to 1.00), 100% |
| View | 0.77 (0.73 to 0.82), 46% | 0.68 (0.65 to 0.72), 28% | 0.83 (0.79 to 0.87), 49% |
| Side | 0.93 (0.90 to 0.97), 82% | 0.85 (0.79 to 0.90), 55% | 0.99 (0.97 to 1.00), 94% |
| Colour | 0.85 (0.81 to 0.90), 64% | 0.65 (0.62 to 0.68), 29% | 0.81 (0.77 to 0.86), 53% |

The watercolour sprites were drawn with our [watercolour LoRA](https://huggingface.co/ThalisAI/solstice-watercolour-lora), from the same 48 captions. The last two columns score the same sprites.

- **A caption from another picture** is found almost every time, by the base model alone.
- **One wrong detail** is found less often: about a quarter to four fifths of the time, by the base model. Left for right is the easiest of the three. On plain sprites a wrong view is the hardest; on watercolour ones a wrong view and a wrong colour are about equally hard.
- **A LoRA that knows the style helps.** On watercolour sprites the base model finds fewer wrong details than on plain ones. With the LoRA it finds more, up to nearly all of the left-for-right mistakes.

### Which noise levels?

Rank for other settings, on the plain sprites with the base model:

| Noise levels and draws | Model runs | Near | View | Side | Colour |
|---|---:|---:|---:|---:|---:|
| 0.1 to 0.9, 4 draws | 72 | 1.00 | 0.80 | 0.94 | 0.89 |
| **0.6 to 0.9, 2 draws** | 16 | 1.00 | 0.77 | 0.93 | 0.85 |
| 0.6 to 0.9, 2 draws, not divided | 8 | 0.99 | 0.69 | 0.84 | 0.75 |
| 0.6 to 0.9, 1 draw | 8 | 1.00 | 0.78 | 0.93 | 0.85 |
| 0.5 to 0.8, 2 draws | 16 | 1.00 | 0.71 | 0.76 | 0.86 |
| 0.7, 1 draw | 2 | 1.00 | 0.62 | 0.60 | 0.76 |

And on the watercolour sprites with the LoRA:

| Noise levels and draws | Model runs | Near | View | Side | Colour |
|---|---:|---:|---:|---:|---:|
| 0.1 to 0.9, 4 draws | 72 | 1.00 | 0.83 | 0.97 | 0.84 |
| **0.6 to 0.9, 2 draws** | 16 | 1.00 | 0.83 | 0.99 | 0.81 |
| 0.6 to 0.9, 2 draws, not divided | 8 | 0.99 | 0.73 | 0.91 | 0.74 |
| 0.6 to 0.9, 1 draw | 8 | 1.00 | 0.82 | 0.99 | 0.81 |
| 0.5 to 0.8, 2 draws | 16 | 1.00 | 0.76 | 0.87 | 0.83 |
| 0.7, 1 draw | 2 | 1.00 | 0.68 | 0.65 | 0.77 |

- **Level 0.9 matters** for left and right. Without it, the rank drops from 0.93 to 0.76, and from 0.99 to 0.87 with the LoRA.
- **Dividing helps** with every small mistake.
- **A second draw** adds almost nothing on these sprites. The lower levels add a little, mostly for colour, for over four times the runs.

## How it was judged

All numbers come from a script. A few drawn sprites don't quite match their own caption: some of the "front view" ones are turned to the side, and a few are seen from behind, such as the second king and the second witch in the picture above. That counts against the method here, mostly for "view".

## Limits

- **These sprites are an easy case.** The model drew them itself, from short and simple captions. Real sprites and longer captions are likely to be harder, so don't expect these rates.
- **The LoRA rows are easier than real use.** That LoRA never saw these wrong captions. If a LoRA is trained on one, it can learn it, and the caption then starts to help. We haven't tested that.
- **Every list has a top.** A set without mistakes gives one too, so these are captions to read, not mistakes.
- **The same mistake everywhere can hide.** If every caption makes it, none stands out.
- One style LoRA, one text encoder.

## How to run

Run this from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. Use a GPU for more than a few sprites.

To check your own sprites, in a folder `train_lora.py` could train on:

```sh
python research/finding-wrong-captions-by-loss/check.py my-sprites
```

It prints the worst tenth of the list, the worst first. With a trained LoRA:

```sh
python research/finding-wrong-captions-by-loss/check.py my-sprites --lora runs/mine/lora.safetensors --trigger "my style"
```

To repeat the tests on this page:

```sh
python research/finding-wrong-captions-by-loss/plant.py --out runs/planted --settings

python research/finding-wrong-captions-by-loss/plant.py --out runs/planted-watercolour --settings \
  --lora-repo ThalisAI/solstice-watercolour-lora --lora-file watercolour.safetensors --trigger watercolour
```

To score a set while training on it, see [`--score-images`](../../docs/fine-tuning.md#experimental-hard-example-mining).

## The code

- [`loss.py`](loss.py): the score, and the measures in the tables.
- [`check.py`](check.py): lists the captions of a folder, the worst first.
- [`plant.py`](plant.py): draws the sprites, makes the captions wrong and counts.
- [`captions.txt`](captions.txt): the 48 captions.
- [`results`](results): every number on this page, and the sprites drawn [by the base model](results/base-sprites.png) and [by the LoRA](results/watercolour-sprites.png).

Test: `python -m pytest research/finding-wrong-captions-by-loss/test_finding_wrong_captions.py`

## Sources

- **Related.** Published by others, though our code didn't start from them:
  - Classifying by the error of each class: Li, Prabhudesai, Duggal, Brown and Pathak, [Your Diffusion Model is Secretly a Zero-Shot Classifier](https://arxiv.org/abs/2303.16203).
  - The error with the text against the error without it: Krojer and others, [Are Diffusion Models Vision-And-Language Reasoners?](https://arxiv.org/abs/2305.16397) (DiffusionITM).
  - Finding wrong labels while a flow-matching model trains: Kim, Yu, Yi and Lee, [Training Flow Matching Models with Reliable Labels via Self-Purification](https://arxiv.org/abs/2509.19091).
  - Finding wrong labels with a classifier: Northcutt, Jiang and Chuang, [Confident Learning](https://arxiv.org/abs/1911.00068), and Pleiss, Zhang, Elenberg and Weinberger, [Area Under the Margin](https://arxiv.org/abs/2001.10528).
- **Ours:** ranking by the ratio, with the LoRA's trigger as the reference, the choice of noise levels and draws, and the test.
