# Matched Reflow records

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can we recover the exact starting noise and raw endpoint of a draw, then group alternatives without changing which draws we keep?

**Yes, if the capture kept both tensors and their association.** In the CPU example, all eight records stayed byte-for-byte the same when we added four unlabeled pairs. There were only **four distinct starts**. This is a development check of record keeping, not a training or preference result.

**See also:** [Conditional minibatch OT](../conditional-minibatch-ot) checks another way to pair noise and sprites, by distance, and why it can give a prompt the wrong noise.

## What counts as a match?

A **Reflow pair** is one draw: the actual Gaussian input `z` and the raw output `x` reached from it under the same conditions. On Solstice's clock, noise is at time 1. The straight path is `(1 − t)x + tz` and its velocity is `z − x`. Fresh noise changes that target. A seed or a hash isn't the saved noise. A PNG isn't the endpoint either: [the decoder](../../generate.py) clips and rounds colour, thresholds alpha and clears transparent RGB.

A **pair of alternatives** is two such records for the same prompt, each with its own noise. The extra file names their IDs in seed order. Neither position means better. It contains no votes, ratings or reward gaps. Keeping only a preferred subset would change the unselected baseline.

## What the diagnostic checks

The public CPU example checks a **toy Euler capture**, not a replay of the teacher.

1. [Capture](capture_example.py) writes the noise, raw Euler output and decoded RGBA batch to one NumPy archive per seed. It logs the hash of the actual first input, the grid and the branch, time and batch width of each call. `campaign.json` binds the ordered conditions and settings to SHA-256 hashes of the archives and logs.
2. [Recover](matched_reflow_records.py) checks the campaign against its supplied digest, verifies the files, checks the first input and call sequence, and independently decodes the raw outputs. It requires finite float32 tensors in channel-first order and exact agreement with the saved 8-bit RGBA bytes.
3. Keep **every** row, in seed then prompt order. Each `unselected.jsonl` record identifies the campaign, group, seed, archive and row. For example, read `archive` under `source/`, then take `archive_data[record['x']['key']][record['row']]`. The same lookup works for `z` and `display`. Each reference includes shape, dtype and SHA-256 of the row in C order. IDs hash the campaign and prompt row for groups, and the whole record before adding its ID for candidates.
4. Optionally group seeds 171 with 172 and 173 with 174 within each prompt. `pairs.jsonl` references each candidate once. Verification rebuilds both files from the pinned inputs rather than trusting the exported IDs.

## Settings and results

The example uses the public [`_integrate` and `to_images`](../../generate.py) with a toy velocity in place of the model. Two scalar conditions (−0.125 and +0.125) replace text embeddings. The toy returns half the current state plus the condition (zero for the unconditional branch) and one eighth of the previous clean estimate, if present. No weights, text encoder or visual subjects. The four CPU seeds are 171–174; each draw is broadcast over both conditions.

| Check | Setting | Observed in the CPU example |
|---|---|---|
| Trace | 27 uniform Euler steps, time 1 to 0, self-conditioning, CFG 4 at `t ≤ 0.75001` | Each trace matched 27 conditional and 20 unconditional calls, batch 2 |
| Recovery | Two rows × four seeds, `z` and `x` each 4×32×32 | Eight records resolved to the saved rows; four distinct noise tensors. All eight decodes matched |
| Optional grouping | Two disjoint seed pairs per condition | Four unlabeled pairs; `unselected.jsonl` identical with and without grouping |
| Broken records | Altered source bytes, wrong first input, incomplete grid or calls, invalid tensors, changed RGBA, mixed or missing members, swapped references | [CPU tests](test_matched_reflow_records.py) rejected these cases |

These are exact checks on fixed inputs, not estimates of a success rate. There was no visual judging. Counting rows as independent noise draws would overstate the evidence.

## Limits

The campaign digest must come from a trusted capture. It detects later changes, not an incorrect association already present when the files were hashed. Matching the display alone can't prove the raw endpoint is right. The checks don't recover missing tensors, prove which tokens, masks or embeddings the teacher used or establish a held-out split.

No student was trained. Nothing here measures sprite quality, diversity, preference, speed or distillation gains. [Improved Reflow](../improved-reflow) is a separate trainer experiment that builds its pairs online; it doesn't load these records.

## How to run

From the repository root with CPU PyTorch, NumPy and Pillow installed, use a **new** directory. The tests also need pytest. No downloads or GPU are needed.

```sh
python research/matched-reflow-records/capture_example.py runs/reflow-example
cmp runs/reflow-example/baseline/unselected.jsonl runs/reflow-example/paired/unselected.jsonl
python -m pytest -q research/matched-reflow-records
```

The command prints the campaign digest, counts and common file digest. Keep `source/` with the outputs: the records are references, not copies. Compare digests within a capture; a different runtime can produce different noise or archive bytes. We used Python 3.12.13, PyTorch 2.16.0 CPU and NumPy 2.6.0.

## Sources

- **Background:** Liu, Gong and Liu, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003), on straight paths and coupling. [InstaFlow](https://arxiv.org/abs/2309.06380), equation 5, and [Rectified Diffusion](https://arxiv.org/abs/2410.07303), sections 2.1–2.3, motivate keeping the teacher's matched noise and endpoint. We reverse InstaFlow's time direction.
- **Distinction:** Lu and others, [Offline Preference Optimization for Rectified Flow with Noise-Tracked Pairs](https://arxiv.org/abs/2605.09433). PNAPO associates each alternative with its own noise and uses a reward gap for dynamic regularization. Grouping alone supplies neither supervision nor that objective.
- **Ours:** the record checks, unselected export and separate unlabeled grouping. The example calls Solstice's solver and decoder, not a paper's training code.
