# Evaluation

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](README.md).*

Measurements and by-eye checks of Solstice 62M 1.0, the Christmas edition (d62-1224), against the d62-1211 beta, followed by the known limitations in full.

## Binding

**Binding: does an attribute land on the right object?** 16 paired-attribute prompts × 8 seeds, 128 sprites per model ("a green slime with a blue hat" against "a blue slime with a green hat"); the share with both attributes on the right objects, higher is better. Both columns were scored the same way, with the binding scorer of the public `distill.py` gate (`distill.py sheet --groups bind`: seeds 100-107, bf16, one RTX A6000).

| Model | Sampler | 1.0 (d62-1224) | d62-1211 beta |
|---|---|---:|---:|
| Teacher | 40 Euler steps, CFG 4 | 0.656 | 0.766 |
| Guidance model | 40 Euler steps, guidance `w` 4 | 0.680 | 0.789 |
| Turbo 20-step student | 20 Euler steps | 0.695 | 0.781 |
| Turbo 8-step student | 8 Euler steps | 0.672 | (none) |
| Turbo 4-step student | 4 Euler steps | 0.648 | (none) |
| Turbo 2-step student | 2 Euler steps | 0.688 | 0.766 |

One probe is 1/128 = 0.008. The 1.0 models score about 10-14 probes lower than the beta here, but by eye the 1.0 sheets bind as well as the beta's: every row has the asked colours on the right parts, and 1.0 places the bows on the head as asked.

## Held-out loss

**Held-out loss** (flow loss on the 1.0 held-out split; lower is better). Held-out designs: whole designs never seen in training. Held-out sprites: single sprites kept out of designs that were trained on. Text gain: how much the caption lowers the held-out design loss (higher means the model uses the text more). The split is new, so these numbers are not comparable with the beta's card (0.0854 on the beta's split). For a like-for-like comparison, the beta teacher was measured on the 1.0 split with the same noise: the 1.0 teacher's held-out design loss is 15% lower. The two runs used different data, which cuts both ways: some of the 1.0 held-out designs may have been in the beta's training data, which flatters the beta, while the split is drawn from 1.0's own sources, which the beta saw less of, and that flatters 1.0.

| Model | Held-out designs | Held-out sprites | Text gain |
|---|---:|---:|---:|
| 1.0 teacher (slow EMA 332k) | **0.0803** | **0.0781** | **0.0348** |
| 0.9995 EMA at 332k (training eval) | 0.0803 | 0.0781 | 0.0349 |
| 0.9995 EMA at 336k, the end of training (training eval) | 0.0800 | 0.0780 | 0.0349 |
| d62-1211 beta teacher (EMA 268k), on the 1.0 split | 0.0945 | 0.0892 | 0.0272 |

Held-out design loss stayed within about 0.002 of training loss all through the run.

## Memorization

**Memorization: none seen.** At every evaluation, the model drew five samples each for 24 designs it trained on and 24 held-out designs. Samples were as far from their originals for trained designs as for held-out ones (at 332k: 0.417 and 0.428 of pixels unlike the original), and there were no near-copies at any evaluation.

## Short prompts

**Short prompts** (16 bare names × seeds 42-45, Turbo 20-step, by eye): 63 of 64 read as the named subject; 58 of 64 are drawn cleanly (five readable ones have corrupted or slightly wrong details); the beta read 60+ of 64; see the sheet under [Short prompts work too](prompting.md) (`images/prompting-short-d62-1224.png`).

## Counting

**Counting** (64 seeds from 42, base model at 30 Heun steps, guidance 4, by eye): a die showing five pips right on 60/64 (of the 4 misses, 3 are well-drawn dice with the wrong pip count and 1 has a wrong die shape or pip pattern); a five of hearts with five hearts on 14/64 (most misses are red cards correctly laid out for another number: 2, 3 or 6).

## By eye, against the beta

**By eye, against the beta: better shapes, shading and lighting.** On the 36 everyday prompts (seed 42, both base models at 30 Heun steps, guidance 4), the released teacher (the slow EMA at step 332,000) is better than the beta base model throughout on shapes, shading and lighting. The shading shows most on the goldfish, turtle, sunflower, trees, pizza, watermelon, tent and telescope; there is careful dithering on the turtle's shell and the sushi, the croissant looks toasted, and the pizza cheese reads as melted cheese. The notebook is the one sprite that came out noticeably worse. The lead showed early: by step 102k of training, every subject was already right in both models, and the 1.0 sprites read better on several (a tree canopy, a steam train's smoke, a rocket's porthole, sushi, croissant, cake, snowman, cherry blossom).

## Blind test with vision models

**3 of 4 frontier vision models prefer 1.0 in a blind test.** Four frontier vision models judged the two base models sprite by sprite: the 36 everyday prompts at four seeds (144 pairs), with the model names removed and the left and right sides shuffled separately for every pair. Each judge saw every sheet twice, the second time with every pair mirrored, so a preference for one side cancels out. Counts are over both sheets (288 verdicts per judge):

| Judge | 1.0 better | Beta better | Tie | 1.0 share (no ties) | Same pick on the mirrored sheet |
|---|---:|---:|---:|---:|---:|
| Claude Fable 5.2 | 107 | 51 | 130 | 68% | 78 of 144 |
| GPT-6.3 Astra | 177 | 111 | 0 | 61% | 109 of 144 |
| Kimi K3.1 Pro | 170 | 118 | 0 | 59% | 82 of 144 |
| GLM-5.4 | 122 | 138 | 28 | 47% | 63 of 144 |

Overall, 1.0 won 576 of the 994 verdicts that were not ties (58%), and counting the 32 verdicts on each prompt, 24 of the 36 prompts leaned to 1.0, 11 to the beta and 1 was even. GLM-5.4 leaned slightly to the beta and was also the least consistent (it kept its pick on fewer than half of the mirrored pairs). Read this as a modest preference that holds across seeds rather than a landslide. 1.0 won most clearly on the sailboat, penguin, turtle, hedgehog and snowman; the judges preferred the beta on the pizza and croissant (by a wide margin), then the sushi, corgi and telescope, where the author's own comparison above prefers 1.0's pizza and croissant.

## Which Turbo model for what

**Which Turbo model for what.** Turbo 20-step for finished sprites, 8-step for quick iteration, 4-step for previews and 2-step for bulk drafts. Compared by eye on the same prompts and seeds, the 8-step drew better sprites than a 10-step student distilled the beta's way, the 4-step and a 5-step were close (which one looked better changed from sprite to sprite), and the 2-step distilled from the 4-step was the better of two 2-step students, good enough for drafts.

## Known limitations

Checked by eye on the 1.0 base model (30 Heun steps, guidance 4, seeds 42 and up). In short: counts are still weak, hands are pretty good, and readable text is not in scope.

- **Hands are pretty good on 1.0.** On the beta, when an open palm faces the viewer, the model usually drew marks on it: thin lines, circles or small symbols. For "open hand, palm out, five fingers spread, front view" (32 seeds, base model), palms came out clean on 32 of 32 seeds on 1.0, against about 4 of 32 on the beta.
- **If palm marks do appear, on the Regular model:** use a negative prompt such as `palm lines, markings, symbol on the palm, henna pattern` in place of the empty unconditional prompt. It needs CFG, so it works on the Regular model only: the Turbo and guidance models have guidance built in and take no negative prompt.

```python
from pathlib import Path
import torch, generate as G

dev = torch.device("cuda")
model = G.TorchBackend(Path("pytorch/d62-1224/teacher.safetensors"), dev)
enc = G.TextEncoder(G.TEXT_ENCODER, dev)
cond, _ = enc.encode("open hand, palm out, five fingers spread, front view")
negative, _ = enc.encode("palm lines, markings, symbol on the palm, henna pattern")
x = G.sample(model, cond, negative, model.steps, 4.0, 0, model.sampler)
G.to_image(x).save("hand.png")
```

- **Counts of four or more are still weak.** Repeated small objects (dice pips, card suits, domino pips, rows of windows) are often one too many or too few. On 1.0 (64 seeds, base model), a die shows five pips on 60 of 64 seeds, against about 38 of 64 on the beta (of the 4 misses, 3 are well-drawn dice with the wrong pip count and 1 has a wrong die shape or pip pattern, so counting is the main fault); a five of hearts has five hearts on 14 of 64, against about 12 of 64 on the beta: most misses are red cards correctly laid out for another number (2, 3 or 6), so counting is the fault, not the drawing, and card counts stay weak. During training, spider legs and domino pips still varied.
- **Readable text is not in scope.** Text was not really in the dataset or the training scope: very few training captions contain quoted text. Letters and words mostly come out as squiggles of the right length in the right place. On the final checkpoint, X, 2, 4 and £ form; S and E come out close but mirrored.
- **Rare shapes fall back to common ones.** For example, a small fingerless glove tended to become a full glove during training. On the released 1.0 base model this still happens: "small fingerless glove" came out fingerless on 0 of 16 seeds; all 16 are full gloves, though well drawn (14 of 16 with five clear fingers).
- **Training data.** The training data includes some artistic nudity of adults; outputs are not filtered.
- **No artist or character names, and few styles.** The captions describe what is drawn, so the model was trained without any artist names or character names and with very few style words. Prompts that use them get no special treatment. It is easy to add them with a fine-tune or a LoRA: see [Train your own](lora-quickstart.md) and the [training and fine-tuning docs](README.md).
