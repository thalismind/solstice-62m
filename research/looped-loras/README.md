# Looped LoRAs

**Question.** Solstice runs its 8 core blocks three times per forward and its 4 decoder blocks twice, with the same weights each time. An ordinary LoRA makes the same change on every pass. Does it get better if it can act differently on each one?

**Method.** Train the same LoRA in three versions, with the same data, seed and steps. Compare held-out loss, and drift: how much the LoRA changes prompts that don't use it.

| `--variant` | What each pass gets |
|---|---|
| `plain` | nothing of its own: an ordinary LoRA |
| `gates` | one multiplier for each LoRA direction, `Wx + s B(g_l * Ax)` |
| `embeddings` | an ordinary LoRA, plus a change to the model's own vector for that pass |

**Result.** Train an ordinary LoRA. On two of four LoRAs every looped version was worse than the plain one, on one it was a tie, and on one a looped version was 4% better, mostly because it learned faster. These are single-seed results, and some tests are still running. All numbers: [the results page](../../docs/experiments/looped-loras.md).

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). Models and data download on first use. Training needs a GPU to be practical.

**1. How much does each pass matter to an ordinary LoRA?** This switches a published LoRA off in one pass at a time:

```sh
hf download ThalisAI/solstice-van-gogh-lora van-gogh.safetensors --local-dir loras
python research/looped-loras/evaluate.py passes --lora loras/van-gogh.safetensors \
    --data hf:ThalisAI/solstice-van-gogh-lora-dataset
```

**2. Train the versions.** Data, prior, steps and every other option are those of [`train_lora.py`](../../train_lora.py). `--loop-lr` sets the learning rate of the gates or embeddings, as a multiple of `--lr`:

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

Looped LoRAs only load here. `generate.py` and the ComfyUI nodes read ordinary LoRAs. `--compile` is not supported, so runs are slower than with `train_lora.py`.

Test: `python -m pytest tests/test_looped_loras.py`
