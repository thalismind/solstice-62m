# Train your own LoRA

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](README.md).*

The step-by-step guide: data, captions, triggers, commands, time and memory. The reference for every `train_lora.py` option is [Fine-tuning: LoRAs](fine-tuning.md#loras).

[`train_lora.py`](../train_lora.py) trains a LoRA on a folder of your own captioned sprites, with the same recipe as the published Solstice LoRAs. It needs the same packages as `generate.py`, [`solstice_metadata.py`](../solstice_metadata.py) and [`solstice_hub.py`](../solstice_hub.py) next to it, and a CUDA GPU. Training encodes your captions with three text encoders (T5Gemma-2b in fp8, Prism 60M and Prism 140M), which download on first use, about 3.5 GB, with no login. A CPU run works for a smoke test (`--device cpu --steps 2`, a few minutes), but real training needs the GPU.

1. **Collect your sprites** in one folder, anything from 20 to 10,000+: 32×32 RGBA PNGs, drawn at 32 px (downscaled art teaches blurry pixels; the script rejects other sizes).
2. **Caption each one** by what is drawn, either in a `captions.jsonl` (`{"file": "apple.png", "caption": "red apple with a green leaf, front view"}` per line) or in a `.txt` file beside each image. Don't put the trigger in the captions; the script adds it. Say the view and which way things face (`side view, facing left`): sprites are also trained mirrored, with left and right swapped in the caption.
3. **Describe the subject, not the style.** Each caption should name what is drawn (subject, parts, pose, view, facing) and leave out what the trigger stands for: the colours the style adds (neon cyan trim, ghostly purple, green patina), its material, or a fixed identity (don't start every caption of a one-character LoRA with that character's name or class). l62 binds words strongly, so a style named in the captions gets learned by those words instead of the trigger:
   - **Captions that name the style weaken it.** Our cyberpunk captions named its neon colours on 131 of 250 sprites, and the knight captions all began with "knight"; both LoRAs came out weaker than the r80 ones. Naming the subject's own underlying colours is fine and helps the LoRA override them: the monochrome captions keep each sprite's original colours, and it greys even "round red apple".
   - **Captions that are only the trigger break the LoRA.** Trained with every caption set to just the trigger word, the ghost, monochrome and cyberpunk LoRAs still work on the bare trigger ("spectral style" alone draws ghosts) but do nothing to a described subject ("spectral style, orange cat sitting, side view" stays an orange cat even at strength 1.0). The subject description is what lets the trigger learn only the style.
   - **The exception is a single-character LoRA.** There the trigger is the subject: trained on captions that were only "sir aldric", the knight LoRA drew the same plumed, blue-tabard knight on every seed and still followed action prompts ("sir aldric, swinging a steel axe"). For one character, caption the pose and action ("swinging an axe, side view, facing right") and leave out the character's name and class: `--trigger` puts the name in front of every caption. Writing the name yourself at the start of each caption with no `--trigger` trains the same thing, and is what a set with several characters or keywords needs; the [character LoRA recipes](character-lora.md#from-text-prompts) do that. Either way the name appears once, in front, and the rest of the caption describes only what varies.
   - **The same binding works at generation time:** if a style LoRA leaves a named colour alone, drop the colour word from the prompt ("round apple" instead of "round red apple"). LoRAs trained on pairs with the colour words kept, such as [Spectral](https://huggingface.co/ThalisAI/solstice-spectral-lora) and [Cyberpunk](https://huggingface.co/ThalisAI/solstice-cyberpunk-lora), override them and do not need this.
4. **Pick a trigger the base model already understands.** Plain words that describe the look work far better than a made-up token: render `<candidate trigger>, <a few subjects>` with no LoRA first and keep the phrase that already moves the base toward the style. The l62 teacher alone puts patina on keys and apples for "verdigris style" and draws toothy chests for "living mimic monster style"; the LoRA then only has to sharpen a direction the model already knows. Made-up triggers (`vrdgrs`, `frstmmk`) failed with every caption style we tried.
5. **Say the size when your sprites are small.** If your sprites are smaller than typical (verdigris and mimic sprites are about 20 px tall against about 26 px for ordinary training sprites), the LoRA learns to shrink subjects. Start those captions with "small" (largest side 19-24 px) or "tiny" (18 px or less) and the subjects keep their size.
6. **Train on several text encoders with `--blocks all+pix`**, then check it with a sheet. Put some prompts without the trigger in the sheet's prompt file, to see that ordinary prompts stay unchanged.

```sh
python train_lora.py train --blocks all+pix --text-encoder mixed --data my-sprites --trigger "my style" --out runs/my-style
python train_lora.py sheet --lora runs/my-style/lora.safetensors --prompts sheet-prompts.txt --out sheet.png
python train_lora.py sheet --lora runs/my-style/lora.safetensors --prompts sheet-prompts.txt --text-encoder prism-60m --out sheet-prism.png
python generate.py pytorch/d62-1224/student-20-step.safetensors --lora runs/my-style/lora.safetensors \
    --prompt "my style, round apple with a green leaf, front view" --output apple.png
```

**Why several text encoders.** `generate.py` draws with Prism 60M by default, and Prism reads some words, above all names, differently from T5Gemma. A character LoRA trained on T5Gemma alone can lose the character with Prism; trained with `--text-encoder mixed`, the three characters we compared held with every encoder. Each training row reads its caption from one encoder, drawn at random: half from T5Gemma fp8, a quarter from each Prism. `mixed` is also the default when you leave the option out. Some styles also lose part of their look with Prism without it, so we recommend it for every LoRA. `--text-encoder t5gemma` trains on the original gated encoder alone, as before. Numbers and options: [Train on several text encoders](fine-tuning.md#train-on-several-text-encoders). The second sheet above shows the LoRA with Prism 60M.

The commands train on 1.0 (`d62-1224`, the default `--model`) with the defaults: rank 16 (alpha 16), 2,500 steps at batch 16, learning rate 1e-4 (the published 1.0 LoRAs used `--lr 2e-4`). If `pytorch/d62-1224/teacher.safetensors` is not next to the script, the trainer downloads it from this repository. A LoRA trained on the Regular model also works on the Turbo models: the last command uses Turbo 20-step, the model the [Quickstart](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#quickstart) downloads, and the Regular model (`pytorch/d62-1224/teacher.safetensors`) works too. The prior is the published set of [1,000 sprites drawn by 1.0](https://huggingface.co/datasets/ThalisAI/solstice-prior-d62-1224-dataset), downloaded once: half of every batch, trained with their own captions and no trigger, which keeps untriggered prompts close to the base. `--prior-dir` uses your own captioned sprites instead, and `--prior-frac 0` turns the prior off. `--steps`, `--rank`, `--lr`, `--save` (extra checkpoints at given steps) and `--eval-every 250` (a validation pass and a numbered save every 250 steps, with `--val-frac`) cover the usual knobs; `python train_lora.py train --help` lists them all.

`--data hf:OWNER/NAME[@REVISION]` trains on a Hugging Face dataset repo (PNGs with a `metadata.jsonl` in `data/train/`, with an optional `data/validation/` and a default trigger from `dataset_info.json`); see [Datasets on the Hugging Face Hub](fine-tuning.md#datasets-on-the-hugging-face-hub). Sliders (`--neg-dir`), paired picture-to-sprite training (`--pair-mode`), `--rslora`, `--compile`, `--layers` and every other option are explained in the [LoRA reference](fine-tuning.md#loras).

`--reduce-colours merge` prepares your sprites' colours the way the base model's training sprites were prepared ([how](fine-tuning.md#colour-preparation)).

To train a list of LoRAs, several at once on each GPU, with restarts and an optional pod stop at the end, use [`lora_queue.py`](../lora_queue.py) ([how](runpod.md#many-loras-the-queue)).

To check that a LoRA leaves untriggered prompts alone, `python train_lora.py leak --data held-out-sprites --lora runs/my-style/lora.safetensors` compares the teacher's flow loss with and without the LoRA on a folder of ordinary captioned sprites that were not in its set (same layout as `--data`; fixed noise and t 0.2 to 0.8) and prints the change in percent. A few percent is normal; much more than other LoRAs means its style bleeds into every prompt. `--checkpoint teacher.safetensors` (with `--config` if the file's metadata names none) trains, scans, sheets or leak-checks on a teacher of your own instead of a release.

## Time and memory

### Pick a training setup

| | Default | Low memory (4 GB card) | Fastest |
|---|---|---|---|
| Flags | none | `--text-device cpu --batch 4` | `--compile reduce-overhead` |
| Peak GPU memory, whole process (`nvidia-smi`) | 3.9 GB | 1.6 GB | 3.5 GB |
| The same with `--text-encoder t5gemma` | 6.0 GB | 1.6 GB | 6.0 GB |
| PyTorch peak: encoding the captions once / training | 2.8 GB / 3.4 GB | none (on the CPU) / 1.2 GB | 2.8 GB / 2.2 GB |
| Time per step | 0.42 s | 0.42 s | 0.081 s |
| 1,000 steps (training only) | 7.0 min | 7.0 min | 1.7 min (0.081 s per step after a few seconds of compiling from the cache) |
| Whole run, 1,000 steps, start to finish | 7.3 min | 14.4 min (7.3 min of it encoding the captions on the CPU) | 2.0 min (after the first compile) |
| Sprites per step | 16 (8 yours, 8 prior) | 4 (2 yours, 2 prior) | 16 (8 yours, 8 prior) |

*Measured on 1.0 (d62-1224) with the quickstart command above (`--blocks all+pix`, rank 16, 1,000 steps, the published prior) on an RTX A6000, from a fresh download with the documented install. The whole-process peak includes the CUDA context; the PyTorch peaks are `torch.cuda.max_memory_allocated`, which the trainer prints. Memory in the first and third rows is with the default text encoder mix (100- to 300-step runs); the times were measured with `--text-encoder t5gemma`, and the training step is the same with the mix. Other cards: not measured on 1.0.*

- **Low memory:** the text encoders run once on the CPU, one after another (about 4 GB of RAM with the default mix, whose T5Gemma stays in fp8; about 10.5 GB with `--text-encoder t5gemma`, which took 7.3 minutes for 1,410 captions here), and never touch the GPU. On another CPU the mix took about 15% longer per caption than T5Gemma alone. Training peaks at 1.6 GB and leaves room on a 4 GB card for the desktop. Alternative: `--text-device cpu --batch 8` peaked at 2.3 GB with the same CPU pass and twice the sprites per step. A batch of 4 sees a quarter of the default's sprites per step; we have not measured how many more steps it needs to match batch 16. With the encoders on the GPU a run starts faster but peaks at 3.5 GB even at batch 8 or 4, which fits a 4 GB card only when nothing else uses it.
- **Fastest:** the first run at each batch size compiles for about 4 minutes on our machine (Triton, Linux); later runs reuse the cache and compile in seconds. The peak is the fp8 T5Gemma encoding the captions, not the compile. With `--text-encoder-dtype fp8` (T5Gemma alone, in fp8) and `--batch 8` we measured 3.5 GB at 0.048 s per step (1,000 steps in a 1.6-minute run after the first compile). We have not tried these on a 4 GB card. If compiling fails on your card, leave `--compile` off.
- 1.0's default of 2,500 steps takes about 17.5 minutes with the default flags and about 3.5 minutes compiled on this card.

### Earlier measurements: the beta teacher on an RTX PRO 5000 Blackwell

Measured with the d62-1211 beta teacher (same architecture as 1.0) and T5Gemma as the only text encoder (`--text-encoder t5gemma`), rank 16, batch 16, `--blocks all+pix`, alone on an RTX PRO 5000 Blackwell (48 GB):

| Phase | Time | Peak GPU memory |
|---|---|---|
| Load the T5Gemma text encoder and encode every caption once (then the encoder is freed) | seconds | 4.9 GB in bf16 (2.8 GB in fp8, none on the CPU) |
| The prior: the published 1.0 set is downloaded once; a base without one has the teacher draw 400 sprites (skipped with `--prior-dir`) | drawing: not measured separately on d62 (about 1 min on l62-1204) | below the encoder peak |
| 2,000 training steps, default | about 14 min (0.42 s/step) | 3.4 GB |
| 2,000 training steps, `--compile reduce-overhead` | about 1.6 min (0.047 s/step) | 2.2 GB |
| **One 1,500-step LoRA with `--compile reduce-overhead`, start to finish** | **2.0 min** (seven validation passes included) | **4.9 GB** (the encoder pass) |

*Peak memory is what PyTorch allocates; the CUDA context adds about 0.5 GB. Other cards: not measured on d62; the trainer prints its speed and time left after the first steps.*

- **A 6 GB card trains a LoRA with the defaults**, and a 4 GB card with `--text-device cpu --batch 4` (see [Pick a training setup](#pick-a-training-setup) and [4 GB cards](#4-gb-cards)). The peak is the text encoder, which encodes every caption once and is then freed.
- **Batch:** 16 sprites per step, 8 from your set and 8 from the prior (`--prior-frac 0.5`).
- **Each step is bound by kernel launches, not compute,** so a faster card helps less than you would expect, and `--compile` helps a lot (see [below](#faster-training-full-precision-and-smaller-files)). Two LoRAs train side by side on one 48 GB card at about the same speed each.
- `--blocks all+pix` also adapts the two 32×32 pixel blocks; it gave cleaner pixels and truer colour on every style we tried, and is recommended. The default is `all`.
- On l62-1204, rank 8, 16 and 32 looked the same at this size, and the learning rate acted like a strength dial (5e-5 at strength 1.0 looked like 1e-4 at about 0.6), so the defaults are fine; the captions and the trigger matter far more.

## 4 GB cards

The text encoders are only in memory for their one pass over the captions, one at a time, so `--text-device cpu` keeps that pass off a small card, and a smaller batch brings the training step down:

| Setting | Peak GPU memory |
|---|---|
| Encoding pass, default (`--text-encoder mixed`: fp8 T5Gemma, then the two Prism encoders) | 2.8 GB |
| Encoding pass, `--text-encoder t5gemma` (bf16) | 4.9 GB |
| Encoding pass, `--text-device cpu` | none (it uses RAM: about 4 GB with the default mix, about 10.5 GB with `t5gemma`) |
| Training, `--batch 16` (the default) | 3.4 GB |
| Training, `--batch 8` | 1.9 GB |

*Peak memory allocated by PyTorch, d62-1211 teacher, rank 16, `--blocks all+pix`, 596 captions, measured on an RTX PRO 5000 Blackwell; the CUDA context adds about 0.5 GB.*

- **On a 4 GB card:** use the low-memory setup in [Pick a training setup](#pick-a-training-setup) (`--text-device cpu --batch 4`, 1.6 GB on 1.0). `--batch 8` with the encoders on the GPU fits only when nothing else uses the card. The default batch of 16 needs 3.4 GB and is too tight.
- **T5Gemma's precision does not change the LoRA.** After 100 steps on the same set and seed, trained on T5Gemma alone, validation loss was 0.1963 in bf16, 0.1962 in fp8 and 0.1963 on the CPU.
- **A batch of 8 sees half as many sprites per step.** We have not measured how many more steps it needs to match a batch-16 LoRA; pick the save by its validation loss and sheets as usual.
- The options work on every sub-command (`train`, `scan`, `sheet`, `leak`), and the trainer prints both peaks at the end of a run.

## Faster training, full precision and smaller files

| Setting | Time per step | 1,500-step run, start to finish | Peak GPU memory while training |
|---|---|---|---|
| default | 0.420 s | about 10.5 min | 3.4 GB |
| `--compile default` | 0.109 s | | 2.2 GB |
| `--compile reduce-overhead` | 0.047 s | 2.0 min | 2.2 GB |

*d62-1211 teacher, rank 16, `--blocks all+pix`, batch 16, alone on an RTX PRO 5000 Blackwell. Per-step times are from 600-step runs; the 2.0 minutes is a real 1,500-step LoRA with seven validation passes, and the default's 10.5 minutes is its per-step time over 1,500 steps.*

- **`--compile`** runs the training step through `torch.compile`. Validation loss matched the default to four decimal places (0.18334 and 0.18336 at step 600), and the saved LoRA is the same kind of file. Compilation adds startup time even with a warm disk cache.
- **For sustained throughput on Blackwell**, see the [LoRA presets and validation results](lora-blackwell.md). With d62-1224, rank 16, batch 16 and `--blocks all`, the compiled preset sustained 29.12 ms/step. For a fresh 1,000-step run, manual CUDA Graph replay finished sooner (90.1 seconds versus 201.6 seconds with a warm compiler cache).
- **`--precision fp32`** turns off the bf16 arithmetic the trainer otherwise uses on a GPU. It needs about 0.5 GB more at batch 16 (3.9 GB against 3.4 GB) and gave the same validation loss to four decimal places after 100 steps. The file records which was used.
- **`--save-dtype bf16`** writes the final `lora.safetensors` in bf16: 5 MB instead of 10 MB, with validation loss within 0.00001 of the fp32 file at five strengths. Every loader converts it on load. The numbered saves stay fp32 unless `--numbered-save-dtype bf16` is given, since they are what `--init-lora` continues from.

**On a rented GPU:** [`docs/runpod.md`](runpod.md) walks through training LoRAs on a Runpod pod: about $1.50 for six LoRAs.
