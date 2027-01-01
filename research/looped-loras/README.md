# Looped LoRAs

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

An experiment: LoRAs that can act differently on each pass through Solstice's repeated blocks. **Short answer: train an ordinary LoRA.** We tested three kinds on four LoRAs, and none beat an ordinary LoRA that got the same extra training or the same number of weights. All tests are finished (December 31, 2026).

## Method

Solstice runs some of its blocks more than once per forward, with the same weights each time: the 8 core blocks three times, and the 4 decoder blocks twice (see [How it works](../../docs/how-it-works.md)). The base model tells the passes apart with a learned vector for each pass, the loop embedding, which is added to the conditioning.

An ordinary LoRA has no such signal of its own. It makes the same change to the weights on every pass. A **looped LoRA** is any LoRA that can act differently from pass to pass. That is a family of techniques, not one:

| Technique | What each pass gets | Formula | Status |
|---|---|---|---|
| Loop gates | a multiplier for each LoRA direction | `Wx + s B(g_l * Ax)` | tested |
| Loop embeddings | a change to the model's own vector for that pass, next to an ordinary LoRA | `cond + loop_emb[l] + d_l` | tested |
| Separate LoRA per pass | its own A and B | `Wx + s B_l A_l x` | tested |
| Shift inside the LoRA | a small added vector in each layer | `Wx + s B(Ax + e_l)` | not tested |
| Pass and noise level together | a multiplier that also changes during sampling | `Wx + s B(g_l,t * Ax)` | not tested |
| Shared LoRA plus a small one per pass | a common part and an extra | `Wx + s BAx + s' B_l A_l x` | not tested |
| Chosen passes only | the LoRA on or off | `Wx + m_l s BAx` | partly covered below, not trained |

`W` is the frozen layer, `A` and `B` the LoRA, `s` = alpha / rank, and `l` the pass.

- **Loop gates** add 16 numbers per pass and layer at rank 16. All passes share the same directions; a gate can only turn one up, down or negative.
- **Loop embeddings** add 1,920 numbers in total (5 passes × 384). A LoRA trained this way still merges into one set of shared weights, because the per-pass part lives in the model's own loop embedding. Loop gates can't be merged that way.
- **A separate LoRA per pass** has about 2.2 times the weights of an ordinary LoRA at rank 16, and 1.2 times at rank 8. It can't be merged into shared weights either.

## Contribution of each pass

The passes contribute unequally. We took six released LoRAs, turned each off in one part of the model at a time, and measured how much of its benefit was lost. A negative number means it did slightly better without that part.

| LoRA off in | Van Gogh | Spectral | Aerith | Tifa | Batman |
|---|---|---|---|---|---|
| Core, pass 1 | 0.1% | 0.0% | -0.1% | -0.4% | -0.1% |
| Core, pass 2 | 0.8% | -0.1% | 2.3% | -1.0% | 0.8% |
| Core, pass 3 | 2.4% | 0.0% | 12.4% | 2.3% | 1.6% |
| Decoder, pass 1 | 4.0% | 5.1% | 21% | 18% | 14% |
| Decoder, pass 2 | 3.9% | 5.4% | 24% | 23% | 24% |
| Decoder, both passes | 13% | 25% | 80% | 69% | 75% |
| Encoder and pixel blocks (run once) | 63% | 40% | 0.9% | 14% | -1.3% |

- **Characters depend on the decoder passes.** Without them, Tifa and Batman turn into other people. The two styles depend more on the blocks that run once.
- **Core pass 1 can be left out** at no cost, but leaving it out doesn't improve anything.
- **No pass wants a very different strength.** We also set one pass at a time to 0.5, 0.75, 1.25, 1.5 and 2. Leaving out Tarot (below), the best change gained 3.9%: Batman with decoder pass 1 at 0.75. Turning his whole LoRA down to 0.75 gained 5.4%. `evaluate.py` only switches passes on and off, so it doesn't repeat this scan.
- The sixth LoRA, Tarot, had only 18 held-out sprites and gave results too noisy to use.

## Results

Each looped LoRA was trained like its plain version: same data, steps, seed and learning rate. "1x", "5x" and "10x" are the learning rate of the gates or embeddings compared with the rest of the LoRA. The looped versions are rank 16 unless marked. Lower held-out loss is better. Drift is how much the same loss rises on a fixed set of ordinary sprites, drawn by the base model from prompts that don't use the LoRA; lower is better. That set isn't published, so with `--drift-data` of your own, expect other drift values. More training lowers the loss and raises the drift, so compare versions with similar drift.

| Version | Van Gogh | Aerith | Karlach |
|---|---|---|---|
| **Plain, rank 16** | .1310, 1.9% | .0926, 1.7% | .0984, 5.0% |
| Gates 1x | .1310, 2.2% | .0928, 1.9% | |
| Gates 5x | .1311, 3.1% | .0933, 2.6% | .0984, 5.8% |
| Gates 10x | .1313, 3.9% | .0939, 3.2% | |
| Loop embeddings 1x | .1310, 2.0% | .0929, 1.9% | .0987, 6.0% |
| Loop embeddings 10x | .1314, 2.2% | .0935, 2.4% | |
| Separate LoRA per pass | .1311, 2.6% | .0943, 1.9% | .0984, 4.9% |
| Separate LoRA per pass, rank 8 | .1310, 1.5% | .0932, 1.2% | .0994, 4.2% |
| Plain, rank 32 | .1309, 4.1% | .0940, 3.1% | |

Each cell is held-out loss, then drift. Blank cells weren't run. Van Gogh and Aerith trained for 5,000 steps and Karlach for 3,000. Van Gogh has 100 held-out sprites, the characters 32 each.

**Gradients**, a colour-gradient style with 400 held-out sprites, is the one LoRA where looping looked better at first:

| Version | Held-out loss | Drift |
|---|---|---|
| Plain, rank 16, 10,000 steps | .0528 | 0.8% |
| Loop embeddings 1x, 10,000 steps | .0527 | 1.0% |
| Separate LoRA per pass, rank 8, 10,000 steps | .0529 | 0.4% |
| **Gates 5x, 10,000 steps** | .0507 | 1.9% |
| **Plain, rank 16, 12,000 steps** | .0507 | 1.8% |
| Separate LoRA per pass, 10,000 steps | .0496 | 1.5% |
| **Separate LoRA per pass, 12,000 steps** | .0481 | 2.8% |
| **Plain, rank 32, 10,000 steps** | .0480 | 3.0% |

- **The gates' lead is worth 2,000 more steps.** An ordinary LoRA trained a little longer lands on the same loss and the same drift.
- **The per-pass lead is mostly size.** It beats plain rank 16, but plain rank 32 has a similar number of weights and matches it.

We trained the plain LoRA and one gated version again with a second seed on all four, and the per-pass LoRA on Gradients:

| Second seed | Plain, rank 16 | Gates | Separate LoRA per pass |
|---|---|---|---|
| Van Gogh | .1311, 2.1% | 1x: .1311, 2.4% | |
| Aerith | .0925, 1.6% | 1x: .0926, 1.8% | |
| Karlach | .0987, 4.5% | 5x: .0984, 5.2% | |
| Gradients, 10,000 steps | .0531, 1.1% | 5x: .0506, 2.2% | .0505, 1.8% |

The gates compare with plain as they did with the first seed: within .0003 on the first three, and ahead on Gradients with more drift.

**How sure the losses are.** Compared sprite by sprite with plain rank 16 of the same seed, the standard error of a difference in loss is at most .0002 on Van Gogh, .0007 on Aerith, .0004 on Karlach and .0002 on Gradients. That covers the choice of held-out sprites, not the training seed.

## Findings

- **Gates act like more training.** On Van Gogh and Aerith they were slightly ahead before about step 2,000, then overfitted sooner.
- **The passes do want different updates.** We compared the training gradients of the passes on Van Gogh and Aerith. Their cosine, corrected for noise, was 0.07 to 0.56 between core passes and 0.24 to 0.41 between the two decoder passes; 1 would be the same direction. That measurement isn't in this code. Giving each pass its own LoRA still didn't beat an ordinary LoRA of similar size.
- **Loop embeddings learn different values per pass, but those don't help.**
- **None of them fixes a LoRA's faults.** We checked this by eye, on sheets with the same prompts and seeds for every version. Gradients still mixed up the order of its rings. Karlach still lost her tail in many back views: on Turbo it was there in 8 of 20 with the plain LoRA, 10 with gates and 8 with loop embeddings.
- **Lowering the strength did more.** Our retrained plain Aerith was better at strength 0.85 than at 1.0: a loss of .0914 with 0.5% drift, and blue hair and knight helmets, which often fail at 1.0, mostly appeared. It isn't a rule: at 0.7, Karlach could wear new hats, but on Turbo she lost her red skin and mohawk.

If a LoRA needs more capacity, try more steps or rank 32 first, and check its drift.

## Limits

- Most versions have one seed, so the smallest differences may be noise. That goes most of all for the two characters, with 32 held-out sprites each.
- Plain rank 32 wasn't run on Karlach.
- The three techniques marked "not tested" depended on gates or loop embeddings helping, or sit between versions we did test.
- [`train_lora.py`](../../train_lora.py) doesn't train looped LoRAs, and `generate.py` and the ComfyUI nodes don't load them. We don't plan to add support.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). Models and data download on first use. Training needs a GPU to be practical.

**1. How much does each pass matter to an ordinary LoRA?** This switches a published LoRA off in one pass at a time:

```sh
hf download ThalisAI/solstice-van-gogh-lora van-gogh.safetensors --local-dir loras
python research/looped-loras/evaluate.py passes --lora loras/van-gogh.safetensors \
    --data hf:ThalisAI/solstice-van-gogh-lora-dataset
```

**2. Train the versions:** `plain`, `gates` or `embeddings`. A separate LoRA for each pass isn't in this code, so those rows of the tables can't be repeated with it. Data, prior, steps and every other option are those of [`train_lora.py`](../../train_lora.py). `--loop-lr` sets the learning rate of the gates or embeddings, as a multiple of `--lr`:

```sh
SAME="--data hf:ThalisAI/solstice-van-gogh-lora-dataset --blocks all+pix --lr 2e-4 --steps 5000 --eval-every 250"
python research/looped-loras/train.py --variant plain $SAME --out runs/van-gogh-plain
python research/looped-loras/train.py --variant gates --loop-lr 5 $SAME --out runs/van-gogh-gates-5x
python research/looped-loras/train.py --variant embeddings --loop-lr 1 $SAME --out runs/van-gogh-embeddings-1x
```

**3. Compare them.** `--drift-data` takes a folder of captioned sprites that have nothing to do with the LoRA and were not in its prior:

```sh
python research/looped-loras/evaluate.py compare --data hf:ThalisAI/solstice-van-gogh-lora-dataset \
    --lora runs/van-gogh-*/lora.safetensors --drift-data my-other-sprites
```

It also scores each looped LoRA with every pass given the average of what the passes learned. If that costs nothing, the passes didn't need to differ.

## The code

- [`looped.py`](looped.py): the LoRA layer, a counter that follows the passes with forward hooks (`model.py` is unchanged), saving and loading.
- [`train.py`](train.py): the training loop. With `--variant plain` it writes the same LoRA as `train_lora.py`; a test checks that.
- [`evaluate.py`](evaluate.py): held-out loss by pass, averaged passes, and drift.

`--compile` is not supported, so runs are slower than with `train_lora.py`.

Test: `python -m pytest research/looped-loras/test_looped_loras.py`
