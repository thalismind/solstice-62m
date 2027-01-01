# Improved Reflow: paired evaluation from saved arrays

*Distillation · [Improved Reflow](README.md) · [Research](../README.md)*

How can we check paired logs and replay blind sheets from saved arrays? The [offline evaluator](reflow_paired_eval.py) compares batch digests in order, checks that the reference arrays match byte for byte and saves a layout key for each sheet set.

**Checked on CPU fixtures; no model quality result.**

## What is paired?

`paper` means the [Solstice adaptation](README.md#how-it-works) of Lee, Lin and Fanti's Table 1 D, not a paper replication: draw U-shaped times and apply a channel-weighted pseudo-Huber penalty to velocity error. `pixel` adds 0.001 each of the [graph and vector terms](../graph-vector-shading/README.md#how-it-works). Compare the implied clean image `z_t − t × velocity` with the detached raw teacher endpoint at every sampled time. The graph compares signed colour steps; the vector checks silhouette, ink and inward lightness. The target is the end of a **full** solve, not an intermediate step or the input PNG.

The fixture configs use a 20-step Euler teacher and Prism conditioning. The two sampling budgets (4 and 8 Euler steps) share a student within each arm. Both configs specify seed 101, batch 8, one microbatch, bf16, guidance 1–7, 200 warmup updates then a flat rate, and exponential moving average (EMA) decay 0.999. The [original sources](README.md#sources) cover the Reflow objective, not this comparison protocol.

## How the checks work

1. **Inputs and settings.** Verify the manifest against the local PNG hashes, texts and split map. Compare normalized configs across arms, allowing different paths and the intended loss weights. Check the first velocity loss and initial evaluation, not the total training loss across different objectives.
2. **Order.** Compare every logged batch digest, learning-rate factor and step. Each producer digest must cover the concatenated bytes of caption IDs, noise, times, guidance and detached endpoints in microbatch order. Prefix hashes use the concatenated **binary** digests. `long` requires the pilot's first 500 batch digests, input and config pins and reference hashes to match.
3. **Fidelity.** Reconcile the unweighted velocity MSE with the checkpoint record every 250 updates. Report held and fixed seen subsets separately, including `pixel − paper`. Use the same evaluation conditions (seed 1234, batch 8).
4. **Images.** Require matching raw teacher and initial controls across arms and checkpoints for each seed before decoding. Reject repeated same-arm EMA outputs across checkpoints for investigation. The sheets use the [decoder](../../solstice_data.py), [grid](../../train_model.py) and [compositor](../../distill.py) without sampling.

## Reproduce the software checks

From the repository root with CPU PyTorch and the [test dependencies](../../requirements-dev.txt) installed:

```sh
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python -m pytest -q research/improved-reflow/test_reflow_paired_eval.py
```

[The tests](test_reflow_paired_eval.py) create PNGs, text files, mock logs, constant arrays and scripted ballots in temporary directories. `test_reflow_paired_cli` passes the saved pilot JSON to `long` and decodes both mock ballots.

| CPU fixture | What the tests check |
|---|---|
| Two mock arms, two sources, four held rows, seed labels 900/901, budgets 4/8 | Reject a changed batch digest, prefix or teacher control and switched checkpoint directories. |
| Invalid files | Reject wrong caption text, extra log rows, missing array fields, wrong dtype or shape and a nonfinite value. |
| Blind layout and tally | Check a pixel against the key for each source and replay the blind files byte for byte. Reject incomplete or duplicate votes, invalid symbols and unbalanced keys. Preserve scripted ties. |
| Exposure projection | Check that CPU draws with [the caption sampler](../../train_model.py) sum to eight per update at each milestone. |

## File layout

The [fixture builders](test_reflow_paired_eval.py) show the schema for each directory. Use trusted local files.

- `INPUTS`: `manifest.json` lists `file`, `source` (`source_a` or `source_b`), `prompt`, PNG `sha256` and `split` in filename order. `splits.json` maps filename to `train` or `holdout_design`. `data/` contains unique PNGs and matching `.txt` files. Each split needs equal, positive, even sizes per source.
- Each arm: `config.json` (`cli`, `distill` and any model settings), `metrics.jsonl` (zero-based `train` records with `pair_sha256` and `eval` records indexed by completed updates, starting before training), `pick.json` (`end_step` and `per_checkpoint`). Pixel rows include already weighted `graph_loss` and `vector_loss` plus `velocity_loss`.
- `BASE_PAPER` and `BASE_PIXEL`: separate 500-update pilot directories with `samples_900.npz` and `samples_901.npz` directly inside each. `PAPER` and `PIXEL`: 3,000-update directories with those filenames under both `step_1500/` and `step_3000/`. Each archive contains `teacher`, `initial_4`, `initial_8`, `ema_4`, `ema_8`, all finite float32 `[held,4,32,32]` at guidance 4. Use one ordered held batch and identical starts per seed, not a new start per source.

Set the five directory variables to match this layout. Use a fresh output directory outside the checkout:

```sh
set -eu
umask 077
OUT=$(mktemp -d)
f=research/improved-reflow/reflow_paired_eval.py
python "$f" pilot "$INPUTS" "$BASE_PAPER" "$BASE_PIXEL" > "$OUT/pilot.json"
python "$f" exposure "$INPUTS" > "$OUT/projection.json"
python "$f" long "$INPUTS" "$PAPER" "$PIXEL" "$OUT/pilot.json" --sheets "$OUT/review" > "$OUT/audit.json"
```

Omit `--sheets` for validation only. Use `--samples-1500 PAPER_DIR PIXEL_DIR` and `--samples-3000 PAPER_DIR PIXEL_DIR` for alternate export roots. To replay the layout, use a new sheets directory and `--replay-keys "$OUT/review"`. Only `long` creates sheets.

## Blind sheets and ballots

Show only `review/<step>/blind/`, never the audit or `order.json`. Columns are **T20, I4, A4, B4, I8, A8, B8**. Teacher and same-budget initialization are references, not contestants. The native and nearest-neighbour 5× views share one ballot entry per prompt, seed and budget. The pixel side is randomized and balanced independently by step, source, seed and budget. Never carry a letter across comparisons.

Copy each `ballot.txt` to `$OUT/<step>.votes.txt`, replacing `?` in row order with `A`, `B` or `T` (tie). Notes after whitespace are ignored by the parser. Freeze both ballots and notes before revealing either key; the evaluator doesn't enforce that separation. Then decode:

```sh
for step in 1500 3000; do
  python "$f" tally "$INPUTS" "$step" "$OUT/review/$step/order.json" "$OUT/$step.votes.txt"
done
```

`tally` reports totals, counts by budget and counts by source and budget for each step.
