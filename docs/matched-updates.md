# Local matched-update protocol v3 (development only)

Opt-in extension of `train_lora.py train` at `6391630`. The ordinary PyTorch
loop remains the reference. The Rust repository's `tests/matched_updates.py`
generates all invocations. Do not run this experiment without separate approval.
`--benchmark preflight|prepare-cpu|prepare-gpu|torch|rust` alone only checks arguments; execution also
requires `--execute-benchmark`, a local d62-1224 teacher (pinned LFS digest),
`HF_HUB_OFFLINE=1`, pinned inputs, `--fixture DIR` and an independent
`--manifest-sha256` for the original training slice. No data is downloaded.

The private `--data` directory contains exactly 1,000 original 32×32 PNGs,
`captions.jsonl` (one `file`, `source_id`, `caption`, PNG `sha256` per line)
and `provenance.json` (`source: solstice-original`, `split: train`, `seed: 42`,
`source_sha256`, `manifest_sha256`). Use unique source IDs and relative file
paths inside this directory. The pin is over the exact JSONL bytes. The slice
producer is trusted for original split membership, not just row count.

- `preflight` is CPU-only and checks the teacher, slice and the selected
  local assets or an existing sealed CPU fixture. `prepare-cpu` writes
  `cpu.json`, `common.safetensors` and step-zero `init.safetensors` to a **new**
  `--fixture`. No model training, CUDA, or fallback. Either pass `--encoder-dir`
  pointing to the exact full T5Gemma snapshot at
  `f7593b977d03307f371ad1e45d23a4ef83321435` (file hashes including tokenizer in
  `configs/benchmark-t5gemma.sha256`) or import once-encoded CPU rows with
  `--conditioning DIR --conditioning-sha256 SHA256_OF_CONDITIONING_JSON`.
  That directory must contain `conditioning.json` with `revision` (same full
  revision), `strings` (unique exact templated captions, mirrored variants
  and empty string) and `sha256` over `conditioning.safetensors`. Its tensors
  are `tokens` F16 `[N,64,2304]` with zero padding, `mask` BOOL `[N,64]`, and
  `pool` F32 `[N,2304]` equal to the masked mean of FP16 token values. The
  empty string alone must have all-zero mask, tokens and pool. Every other
  mask must be a nonempty, right-padded prefix. The producer and independent pin are trusted. Rows are gathered by exact string.
- Only after authorization, `prepare-gpu` consumes `--cpu-dir` and independent
  `--cpu-sha256` over `cpu.json`, verifies inputs, copies sealed CPU payloads
  and writes GPU draws from the production prefetch to a separate new fixture.
  Preparation never starts training. Transfer private seals independently.
- `torch` and `rust` require a sealed GPU fixture and `--fixture-sha256` over
  `fixture.json`. In each arm `--benchmark-probe` stops after two real updates
  with untimed pre-clip and post-update snapshots, in separate processes from
  timing. The harness requires all four pairs to pass before timing any cell.
  Optimization-check OOM is fatal. Require actual Dynamo compilations, live
  compiled blocks, CUDA graph and optimizer evidence.
- `torch` uses these captions through ordinary `Texts.get` and `--trim-prompt`.
  A dedicated generator isolates the usual 50-update `sc_draws` GPU prefetch
  from compilation. No per-update timing barrier except the first and last
  updates; the existing midpoint sync starts timing 501–1000. Stop after
  AdamW and shadow refresh. Check offsets, replay draws after the save timestamp
  (including noise hash and compact row order), and check optimizer state for
  every factor. Do not use the old rounded second-half print for comparisons.
- `rust` validates inputs then verifies `--native-sha256` and execs `--native-bin` before CUDA initialization.
  The native binary consumes the fixture without Python. Both produce a final
  `lora.safetensors` and `updates.json` in a new output directory.

CPU-only parser, mapping and draw tests:
`CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B -m unittest discover -s tests -p test_lora_benchmark.py`.
These do not validate device execution, convergence, or speed.
