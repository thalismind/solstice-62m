# Training LoRAs on a Runpod GPU (Secure Cloud)

A LoRA is small enough that the GPU hardly matters: one takes about 14 minutes on an RTX PRO 5000 Blackwell, or about two with `--compile reduce-overhead` (see
[Time and memory](lora-quickstart.md#time-and-memory)), and pod start-up and downloads cost more than training. Use **Secure Cloud**
pods only. Any card with 16 GB or more is comfortable; at the time of writing an RTX A4000 ($0.25/h), RTX A6000
($0.69/h) or RTX 4090 ($0.89/h) trains six LoRAs in under two hours for about $1.50 or less.

## Measured: retraining the LoRAs for 1.0 on a 2× RTX 4090 pod

We retrained the published LoRAs for the 1.0 release on one Secure Cloud pod with two RTX 4090s ($1.78/h for both cards) at rank 128 with `torch.compile` (an experimental setting; the recommended recipe is rank 16, see [Character LoRAs: the 1.0 recipe](fine-tuning.md#character-loras-the-10-recipe)), alongside a workstation working through the same list from the other end.

| | Per LoRA |
|---|---|
| Training, one LoRA alone on a card | about 0.08 s per step: a 2,000-step character LoRA trains in under 3 minutes |
| Whole job, alone (compile, loading, training, 8 check sheets, drift check) | 7-16 minutes; the first job of each layer set adds about 7 minutes of compile |
| Two LoRAs at once on one card | about 9 GB peak of 24 GB; each trains at about 0.2 s per step, but compile, loading and sheets overlap, so a pair finishes about 10% sooner than two in a row |
| Throughput, two per card | about 15 LoRAs an hour, **about 8 LoRAs per dollar (about $0.12 each)** for typical 1,250-2,000-step LoRAs |

Across the whole batch, including pod setup, a smoke test and a few long LoRAs (5,000-10,000 steps), it came to about 5-6 LoRAs per dollar. What paid off:

- **Run two LoRAs per card.** One LoRA leaves most of a 24 GB card idle, and the GPU waits while a job compiles, loads and draws sheets.
- **Download the text encoder on the pod** from Hugging Face rather than copying it from home: the 11 GB encoder these runs used came down in about a minute.
- **Stop the pod from the pod** when the list is done, and give it a hard deadline, so a stuck job can't run up the bill.

The data, caption and trigger steps are in [Train your own LoRA](lora-quickstart.md); this page covers the pod.

1. **Create the pod:** Secure Cloud, 1 GPU, a `runpod/pytorch` image that matches the host's CUDA (we used
   `runpod/pytorch:2.2.0-cu1320-torch2150-ubuntu2404`), 30 GB container disk. For repeated sessions, attach a
   network volume (20 GB) so the text encoders and weights download only once.
2. **Set up with uv and fetch only what training needs** (not the whole repository, which holds every ONNX export).
   The three text encoders a LoRA trains on by default (about 3.5 GB) are public and download on the first run. Only
   `--text-encoder t5gemma` needs the gated 11 GB original: for that one, accept the Gemma terms on its model page and
   log in on the pod with `huggingface-cli login` (or set `HF_TOKEN`).

```sh
pip install -q uv            # if the image lacks it

uv venv --system-site-packages .venv && . .venv/bin/activate   # reuses the image's PyTorch
uv pip install "huggingface_hub>=0.25" transformers safetensors sentencepiece pillow numpy
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("ThalisAI/solstice-62m-pixel-art", local_dir="solstice", allow_patterns=[
    "generate.py", "model.py", "train_lora.py", "lora_queue.py", "solstice_hub.py", "solstice_metadata.py", "config.json", "model_index.json", "configs/*", "prior_prompts.txt",
    "pytorch/d62-1224/teacher.safetensors"])
PY
```

3. **Copy your sprite folders to the pod** (`scp` over the pod's SSH port, or `runpodctl send`), one folder per LoRA
   with its `captions.jsonl`.
4. **Train one after another**, then check each with a sheet:

```sh
cd solstice
for set in ghost knight; do
  python train_lora.py train --model d62-1224 --data ~/data/$set --trigger "$(cat ~/data/$set/trigger.txt)" \
      --out runs/$set
  python train_lora.py sheet --model d62-1224 --lora runs/$set/lora.safetensors \
      --prompts ~/data/prompts/$set.txt --out runs/$set/sheet.png
done
```

5. **Copy `runs/` back and stop the pod** as soon as the files are safe; a stopped pod with a container disk still
   costs storage, so terminate it if you used no network volume.

## Many LoRAs: the queue

[`lora_queue.py`](../lora_queue.py) runs a list of LoRAs through `train_lora.py`, several at once on every GPU. Each job
trains, then draws its check sheets, then runs the drift check, in its own folder with its own log. It needs only the
Python standard library on top of what `train_lora.py` needs.

The queue file has one LoRA per line, in JSON (`#` lines are comments). `name` and `data` are required; everything else
is optional:

```
# loras.jsonl
{"name": "ghost", "data": "data/ghost", "trigger": "spectral style", "steps": 2000, "sheet_prompts": ["prompts/ghost.txt", "prompts/untriggered.txt"], "leak_data": "data/held-out"}
{"name": "knight", "data": "data/knight", "trigger": "sir aldric", "steps": 1500, "rank": 32, "args": ["--lr", "5e-5"], "sheet_prompts": "prompts/knight.txt"}
{"name": "verdigris", "data": "data/verdigris", "trigger": "verdigris style", "args": ["--blocks", "all+pix"], "timeout": 60}
```

Jobs train on [three text encoders](fine-tuning.md#train-on-several-text-encoders) unless `args` or `--train-args` says
otherwise (`--text-encoder t5gemma` repeats runs from before that option).

`args`, `sheet_args` and `leak_args` add any `train_lora.py train`, `sheet` or `leak` arguments; each file in
`sheet_prompts` gives one `sheet_<name>.png`; `leak_data` is a folder of held-out captioned sprites for the drift check
(`leak.json`); `timeout` is that job's limit in minutes. The top of `lora_queue.py` lists every key. `data` is passed to
`--data` as it is, so a Hugging Face dataset (`"data": "hf:OWNER/NAME"`), a slider repo or a pair folder works too;
put slider or pair options such as `--pair-mode` in `args` ([every option](fine-tuning.md#loras)).

Two LoRAs per card on a 2× RTX 4090 pod, stopping the pod when the list is done or after 8 hours:

```sh
cd solstice
python lora_queue.py --queue ~/data/loras.jsonl --out runs --gpus 0,1 --jobs-per-gpu 2 \
    --train-args "--compile reduce-overhead" --max-failures 2 --timeout 90 --deadline 8h \
    --pod-at-end stop
```

Add `--dry-run` first to see which GPU slot gets which job. While it runs, `runs/progress.log` has one line per event
(UTC) and `runs/NAME/queue.log` each job's full output.

- **Restarts are safe.** A job is done when `runs/NAME/lora.safetensors` and `runs/NAME/DONE` exist. Run the same
  command again and it skips finished jobs and starts interrupted or failed ones over. Ctrl-C stops the running jobs and
  puts them back in the queue.
- **No job runs twice.** Jobs are claimed under a file lock in `runs/.queue/`, so two queue processes, even on two
  machines sharing `runs/` over a file system with POSIX locks such as NFS, split the list between them.
- **Compiles are shared.** `TORCHINDUCTOR_CACHE_DIR` points at `.torchinductor-cache` (change it with
  `--compile-cache`), so after the first job of each layer set the others reuse its compile.
- **Limits.** `--max-failures K` takes no new jobs after K failures, `--timeout` stops a job that runs past N minutes,
  and `--deadline` (`8h`, or a UTC time such as `2026-12-27T06:00Z`) takes no new jobs after that time. Running jobs
  finish in each case.
- **The end.** `--pod-at-end stop` or `--pod-at-end terminate` stops or deletes this pod (`RUNPOD_POD_ID`) when the
  list is done, when the deadline has passed and the running jobs have ended, or when the failure cap is hit (not after
  Ctrl-C). It uses `runpodctl` (installed on pods) and falls back to the GraphQL API with the pod's `RUNPOD_API_KEY`.
  `--copy-out "CMD"` runs first, for example `rsync -a runs/ me@home:runs/` or
  `huggingface-cli upload me/my-loras runs . --repo-type model`.
  **Terminate deletes the container disk**: use it only with `--out` on a network volume or with a `--copy-out`. If
  the copy fails, the queue stops the pod instead of deleting it. `--on-done "CMD"` runs any other command at the end,
  for example `--on-done 'runpodctl stop pod $RUNPOD_POD_ID'` (single quotes, so the pod expands the variable).

