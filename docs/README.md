# Solstice 62M docs

The detail behind the [model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art): how to use the models, how they were measured, and how to train Solstice yourself, from scratch, as a fine-tune, or as a LoRA. The training pages record what our own runs measured: hardware, memory, time, data set sizes, and which settings helped. Where something hasn't been measured, the page says so.

**Using the models**

| Page | What it covers |
|---|---|
| [Using generate.py](usage.md) | Every `generate.py` option; text encoders; generation settings saved in each PNG; picture and doodle to sprite; palette lock; ControlNet; Sieve redraws; the fp32, bf16 and fp8 Safetensors files; ONNX inputs and variants; loading LoRAs; tilesets; the [diffusers](usage.md#using-diffusers) pipeline |
| [Prompting guide](prompting.md) | The caption pattern the model was trained on; colour words; views and facing directions; counts, poses and expressions; prompt weights |
| [Gallery](gallery.md) | The 144-sprite gallery, the 36 fantasy subjects of the earlier releases with their prompts, and the same prompts on the beta |
| [Speed](speed.md) | Timings for every 1.0 model in PyTorch and ONNX; the Flare engine; many prompts at once on NVIDIA, AMD and the CPU; `--compile`; the whole chain with each text encoder; text encoder memory |
| [Evaluation](evaluation.md) | Binding, held-out loss, memorization, short prompts, counting, the by-eye comparison with the beta, the blind test with four vision models, and the known limitations in full |
| [How it works](how-it-works.md) | The 1.0 architecture, training data, caption forms, schedule, how the teacher was picked, the distillation ladder, and the full list of what is new in 1.0 |
| [Train your own LoRA](lora-quickstart.md) | Step by step: data, captions, triggers, commands, time and memory, 4 GB cards, faster training |

**Training and reference**

| Page | What it covers |
|---|---|
| [Coming from other models](coming-from-other-models.md) | A checklist for people used to SDXL, Flux, Illustrious, Anima, Krea and similar models: what Solstice includes and leaves out, the 64-token prompt limit, natural-language prompts instead of tags, and other habits that do not carry over |
| [Techniques cookbook](techniques.md) | What the model can do beyond plain prompting: palette lock, picture and doodle to sprite, sliders, style and holiday LoRAs, ComfyUI idle loops, walk cycles, turnarounds, equipment swaps, enemy tiers and the game-jam kit, the browser playground; settings for Regular and Turbo |
| [Train your own](train-your-own.md) | Quick start for [`train_model.py`](../train_model.py): fine-tune the released model or train from scratch on a folder of captioned sprites; presets, memory and time, every option, troubleshooting |
| [Training from scratch](training-from-scratch.md) | The Solstice 62M (d62) architecture; GPU memory, step time and total GPU-hours; CPU RAM and disk for the text cache; optimizer, batch, warmup, EMA, timestep sampling; when to start the learning-rate decay and where to stop it; evals; how release checkpoints are picked and averaged |
| [The training data](dataset.md) | Sprite format; designs against sprites; data set sizes by release; **the design-count knee** (about 90k designs at this model size); duplicates; held-out splits; captions and caption dropout; colour, centring, and what kinds of sprites hurt |
| [Fine-tuning](fine-tuning.md) | LoRAs with [`train_lora.py`](../train_lora.py) (time, memory, rank, learning rate, data size, strength); full fine-tunes; distilling the Guidance and Turbo models; ONNX export; Prism text encoders |
| [Character LoRAs](character-lora.md) | Two recipes for one recognizable character: from about 20 pictures (Popeye, Winnie-the-Pooh) and from text prompts (Tifa, 2B, Lucy, Lola Bunny), with the set layout, the `game proportions` / `film proportions` keywords, captions, steps and drift |
| [Train a head for another size](training-heads.md) | Training a small add-on for the frozen Regular model with [`train_head.py`](../train_head.py): 64×64 from a 32×32 sprite, or 16×16 from text (16 px training tested only on a toy model so far) |
| [LoRAs on Runpod](runpod.md) | Training LoRAs on a rented Secure Cloud GPU: pod settings, setup, commands and cost |
| [Research](https://github.com/thalismind/solstice-62m/tree/main/research) | Research projects with their results, including negative ones: Semantic Residual Transfer, looped LoRAs, Factorized Diffusion, stretched position encoding |
| [Older releases](older-releases.md) | d62-1211 (the beta), l62-1204, r80-1202 and s80-1201 (alphas 3, 2, 1): architecture, checkpoints, ONNX exports, LoRAs and evaluation |

**Model names.** The current model is **Solstice 62M 1.0** (`d62-1224`, the Christmas edition). The beta (`d62-1211`) has the same architecture, and the **l62** release (`l62-1204`, alpha 3) the same size: all three are 61.6M parameters. The alphas **r80-1202** (73.1M) and **s80-1201** (76.6M) were released under the name Solstice 80M. Each release has a **Regular** model (the teacher), a **Guidance 40-step** model and **Turbo** students: 20-, 8-, 4- and 2-step for 1.0 (10- and 5-step students are in the repository too), 20-, 10-, 5- and 2-step for the beta. The **Prism** 60M and 140M text encoders can stand in for T5Gemma-2b at inference.

## Quick numbers

| | Value | Details |
|---|---|---|
| Base model size | 61.56M parameters, plus a frozen T5Gemma-2b text encoder | [Architecture](training-from-scratch.md#architecture) |
| GPU memory, from scratch | 33.9 GB at batch 256 | [Hardware](training-from-scratch.md#hardware-and-memory) |
| Step time | 0.54 s/step on an RTX PRO 5000 Blackwell; 0.93 s/step on an RTX A6000 | [Hardware](training-from-scratch.md#hardware-and-memory) |
| Full run | 1.0: 336k steps in about 50 h on one RTX PRO 5000 Blackwell, evals included (beta: 280k steps, 49.1 h) | [Hardware](training-from-scratch.md#hardware-and-memory) |
| Text cache | about 130 GB on disk for about 980k caption strings; keep that much RAM free for page cache | [Text cache](training-from-scratch.md#text-cache-cpu-ram-and-disk) |
| Training set | 1.0 trained on nearly three times as many sprites as the beta | [Sizes](dataset.md#data-set-sizes-by-release) |
| Design-count knee | about 90k designs: past it, doubling the designs buys under 0.001 of held-out loss | [The knee](dataset.md#how-many-designs-are-enough-the-knee) |
| Learning-rate decay | flat to 81% of the run, cosine to 0.2× at the end | [Decay](training-from-scratch.md#learning-rate-decay-when-to-start-it-and-where-to-stop) |
| LoRA | 20 to 10,000+ sprites; 1,500-2,000 steps: about 2 min compiled (`--compile reduce-overhead`) on a fast card, 10-15 min without; trains in under 4 GB with the text encoder on the CPU and `--batch 4` ([pick a setup](lora-quickstart.md#pick-a-training-setup)) | [LoRAs](fine-tuning.md#loras) |
| Distillation ladder | 12.3 h on one GPU (d62-1211 beta: Guidance and four Turbo models, 40,000 steps, gate sheets) | [Distillation](fine-tuning.md#distillation-the-guidance-and-turbo-models) |

## Scripts planned for release

In this repository today:

| Script | What it does |
|---|---|
| [`generate.py`](../generate.py), [`showcase.py`](../showcase.py), [`tileset.py`](../tileset.py) | draw sprites, sheets and tile sets |
| [`solstice_pipeline.py`](../solstice_pipeline.py), [`transformer/`](../transformer) | the [diffusers](usage.md#using-diffusers) pipeline |
| [`train_lora.py`](../train_lora.py) | trains LoRAs |
| [`style_edits.py`](../style_edits.py) | applies one of the exact pixel-edit styles (black and white, outline, white outline, film, flat shade, square frame, silhouette, stained glass, neon sign, rarity) to every sprite of a prior set and writes a LoRA training set. See [Colour and outline styles from edited priors](fine-tuning.md#colour-and-outline-styles-from-edited-priors) |
| [`train_model.py`](../train_model.py) | trains the base model from scratch or from released weights: presets, resume, re-warm, decay start and floor, two EMAs, timestep shift, caption mix, flips, source weights, held-out evals and sample sheets. Builds the text cache itself. See [Train your own](train-your-own.md) |
| [`train_head.py`](../train_head.py) | trains a [head for another size](training-heads.md) (64 px or 16 px) around the frozen Regular model, and draws a comparison sheet |
| [`build_text_cache.py`](../build_text_cache.py) | builds or tops up the text cache ahead of time (the trainer does the same at start): every caption form encoded once into an int8, memory-mapped cache, with incremental shards for new captions |
| [`build_pack.py`](../build_pack.py) | turns a folder of captioned sprites into the indexed-colour pack, with design ids, the held-out design and sprite splits, and an exact-copy leak check |
| [`train_prism.py`](../train_prism.py) | distils a Prism text encoder (60M or 140M) from T5Gemma-2b on your captions: builds the teacher's text cache itself, held-out scores, resume, ONNX export. A trained encoder falls under the Gemma terms, not Apache-2.0. See [Prism text encoders](fine-tuning.md#prism-text-encoders) |
| [`distill.py`](../distill.py) | distils a Regular model into the Guidance and Turbo models: guidance distillation and step-halving rounds, the palette and outline terms of the 5-step student, checkpoint picking by held-out loss or cleanliness score, gate sheets, and the whole d62 ladder as one command that can be stopped and resumed. See [Distillation](fine-tuning.md#distillation-the-guidance-and-turbo-models) |
| [`release_model.py`](../release_model.py) | builds the release files from a run: the Regular model from one EMA save or the mean of several (EMA averaging, with `--min-step` refusing saves from before the decay start), bf16 copies, and weight-only fp8 copies (half the bf16 size; see [fp8 generator files](fp8-generator.md)) |
| [`export_onnx.py`](../export_onnx.py) | exports the Regular, Guidance and Turbo models to fp32, bf16, bf16w and int8 ONNX, with a parity report against PyTorch. See [ONNX export](fine-tuning.md#onnx-export) |
| [`solstice_probes.py`](../solstice_probes.py) | the evaluation probes `train_model.py --probes` / `--term-probe` runs during training: colour binding, colour and word-order swaps, clothing and object term swaps, and probe sheets |
| [`model.py`](../model.py), [`solstice_data.py`](../solstice_data.py), [`solstice_textcache.py`](../solstice_textcache.py), [`solstice_metadata.py`](../solstice_metadata.py), [`solstice_hub.py`](../solstice_hub.py) | the model, data, text-cache, file-metadata and weight-download code the scripts share |

These are being prepared for release so others can fine-tune and customise Solstice:

| Script | What it does |
|---|---|
| Near-duplicate leak check | finds held-out sprites that nearly match a training sprite (the pack builder only removes exact copies) |
| Duplicate checker | the within-design duplicate check (pixel and colour match, shift- and mirror-aware) with a cap per group |
| Structure and bare-name sheets | fixed structure and bare-name sheets for checkpoint review |
| Caption-memorisation alert | flags a widening train/held-out text-gain gap during training |
| Blind checkpoint ranking | shows shuffled, unlabeled candidates on random captions, collects rankings and broken-tile flags, and reports Bradley-Terry strengths with confidence intervals |
| Scaling fit | fits held-out loss against design and sprite counts from runs on fractions of a data set |
