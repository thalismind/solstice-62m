# Looped LoRAs

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [experiments](README.md), [docs index](../README.md).*

An experiment: LoRAs that can act differently on each pass through Solstice's repeated blocks. **Short answer so far: train an ordinary LoRA.** On two of four LoRAs every looped version was worse than the plain one, on one it was a tie, and on one a looped version was 4% better, mostly because it learned faster. Tests on that last one are still running (December 30, 2026).

## The idea

Solstice runs some of its blocks more than once per forward, with the same weights each time: the 8 core blocks three times, and the 4 decoder blocks twice (see [How it works](../how-it-works.md)). The base model tells the passes apart with a learned vector for each pass, the loop embedding, which is added to the conditioning.

An ordinary LoRA has no such signal of its own. It makes the same change to the weights on every pass. A **looped LoRA** is any LoRA that can act differently from pass to pass. That is a family of techniques, not one:

| Technique | What each pass gets | Formula | Status |
|---|---|---|---|
| Loop gates | a multiplier for each LoRA direction | `Wx + s B(g_l * Ax)` | tested |
| Loop embeddings | a change to the model's own vector for that pass, next to an ordinary LoRA | `cond + loop_emb[l] + d_l` | tested |
| Separate LoRA per pass | its own A and B | `Wx + s B_l A_l x` | queued |
| Shift inside the LoRA | a small added vector in each layer | `Wx + s B(Ax + e_l)` | not tested |
| Pass and noise level together | a multiplier that also changes during sampling | `Wx + s B(g_l,t * Ax)` | not tested |
| Shared LoRA plus a small one per pass | a common part and an extra | `Wx + s BAx + s' B_l A_l x` | not tested |
| Chosen passes only | the LoRA on or off | `Wx + m_l s BAx` | partly covered below |

`W` is the frozen layer, `A` and `B` the LoRA, `s` = alpha / rank, and `l` the pass.

- **Loop gates** add 16 numbers per pass and layer at rank 16. All passes share the same directions; a gate can only turn one up, down or negative.
- **Loop embeddings** add 1,920 numbers in total (5 passes × 384). A LoRA trained this way still merges into one set of shared weights, because the per-pass part lives in the model's own loop embedding. Loop gates can't be merged that way.

## Does each pass matter?

Yes, but unequally. We took two ordinary LoRAs, turned each off in one pass at a time, and measured how much of its benefit was lost:

| LoRA off in | Van Gogh (style) | Aerith (character) |
|---|---|---|
| Core, pass 1 | 0.1% | -0.1% |
| Core, pass 2 | 0.8% | 2.3% |
| Core, pass 3 | 2.4% | 12.4% |
| Decoder, pass 1 | 4.0% | 21% |
| Decoder, pass 2 | 3.9% | 24% |

- The character depends on the repeated blocks far more than the style does. For Van Gogh, 63% of the benefit comes from the encoder and the pixel blocks, which run once.
- No pass clearly wanted the LoRA stronger or weaker. The best change of strength in a single pass gained 0.1% for Van Gogh and 1.1% for Aerith, which is within the noise.

## Results

Each looped LoRA was trained like its plain version: same data, steps, seed and rank 16. "1x", "5x" and "10x" are the learning rate of the gates or embeddings compared with the rest of the LoRA. Lower held-out loss is better. Drift is how much the LoRA changes prompts that don't use it; lower is better.

**Van Gogh**, 5,000 steps, 100 held-out sprites:

| Version | Held-out loss | Drift |
|---|---|---|
| **Plain, rank 16** | .13095 | 1.9% |
| Gates 1x / 5x / 10x | +.00006 / +.00018 / +.00038 | 2.2% / 3.1% / 3.9% |
| Loop embeddings 1x / 10x | +.00009 / +.00042 | 2.0% / 2.2% |
| Plain, rank 32 | -.00008 (a tie) | 4.1% |

**Aerith**, 5,000 steps, 32 held-out sprites:

| Version | Held-out loss | Drift |
|---|---|---|
| **Plain, rank 16** | .0926 | 1.7% |
| Gates 1x / 5x / 10x | +.0002 / +.0007 / +.0013 | 1.9% / 2.6% / 3.2% |
| Loop embeddings 1x / 10x | +.0003 / +.0009 | 1.9% / 2.4% |
| Plain, rank 32 | +.0014 | 3.1% |

**Gradients**, a colour-gradient style, 5,000 steps, 400 held-out sprites:

| Version | Held-out loss | Drift |
|---|---|---|
| Plain, rank 16 | .05279 | 0.8% |
| **Gates 5x** | .05069 (4% lower) | 1.9% |
| Loop embeddings 1x | .05270 | 1.0% |

**Karlach**, a character whose LoRA has known weak spots, 3,000 steps, 32 held-out sprites:

| Version | Held-out loss | Drift |
|---|---|---|
| Plain, rank 16 | .09843 | 5.0% |
| Gates 5x | .09835 (a tie) | 5.8% |
| Loop embeddings 1x | .09868 | 5.9% |

## What we learned

- **Gates act like a higher learning rate.** On Van Gogh and Aerith they were slightly ahead before about step 2,000, then overfitted sooner.
- **What they learn per pass is mostly not useful.** Giving every pass the average of the learned gates made the Aerith LoRAs better, changed Van Gogh very little, and kept about three quarters of the gain on Gradients.
- **Loop embeddings do learn different values per pass, but those don't help.** On Van Gogh, taking the learned change out again lowered the loss slightly.
- **They don't fix a LoRA's faults.** Gradients still mixed up the order of its rings, and Karlach still lost her tail in many back views, in every version.
- **They cost some drift.** In every run, the looped version changed unrelated prompts more than the plain rank 16 LoRA did.

## Limits, and what is still running

- These are single-seed results, so the smallest differences may be noise. Second seeds are queued.
- The Gradients gain is being checked against a plain LoRA with twice the learning rate and against longer plain runs. The plain LoRA reached the same loss about 2,000 steps later.
- Separate LoRAs per pass are queued next. The other techniques in the table haven't been tried.
- [`train_lora.py`](../../train_lora.py) doesn't train looped LoRAs, and `generate.py` and the ComfyUI nodes don't load them. For now this page is a record of the experiment.
