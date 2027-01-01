# Curvature-gated student cascade

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

At the cost of eight model calls per sprite on average, what happens if we draw short previews and restart some of them with Turbo 20?

**Four-step previews with eight restarts gave a mean of 13.45 pixels of silhouette difference from Turbo 20, against 18.55 for fixed Turbo 8.** The two-step version also reduced that difference, but its colours differed more from Turbo 20 than fixed Turbo 8's did. This measures agreement with a model, not which drawing to prefer. In a [separate warm timing test](#warm-switching-cost), neither cascade was consistently faster than fixed Turbo 8.

![Apple, knight, spider web and bird drawn with four Turbo checkpoints on the same noise.](examples.png)

*Left to right: Turbo 2, 4, 8 and 20. First subject in each group, seed 42. With four-step previews, only the knight in this sheet was restarted. Its output would be the fourth column; the others would keep the second.*

## Results

Solstice 62M 1.0, 32×32, [20 prompts](prompts.tsv), seeds 42 and 43 for each, 40 cases total. Each policy costs 320 student calls across the group. We compare every output to Turbo 20 from exactly the same starting noise.

| Allocation over 40 cases | Calls | Mask difference (pixels) | RGB difference (0–255) |
|---|---:|---:|---:|
| Fixed Turbo 8 | 40 × 8 | 18.55 | 9.16 |
| Turbo 4, restart 8 by acceleration | 40 × 4 + 8 × 20 | 13.45 | 9.11 |
| Turbo 4, restart 8 at random (expectation) | 40 × 4 + 8 × 20 | 16.76 | 9.54 |
| Turbo 2, restart 12 by acceleration | 40 × 2 + 12 × 20 | 17.40 | 11.58 |
| Turbo 2, restart 12 at random (expectation) | 40 × 2 + 12 × 20 | 26.72 | 13.20 |

- **Mask:** count pixels opaque in only one of the two images (alpha XOR).
- **RGB:** take the mean absolute channel difference only where both are opaque, zero if there are no such pixels. Both columns average the 40 case values equally. RGB ignores positions where the silhouettes disagree.
- **Random:** the exact mean over uniform subsets of the same size, not a separate draw. With `k` restarts each case keeps its preview with probability `1 − k/40`. Multiply the all-preview mean by that probability.

**The reference is also the replacement.** A restart sets both differences to zero by construction. In both rows selected by acceleration the differences were smaller than for random restarts at the same quota. That says where the previews differed from Turbo 20, not whether anything was fixed.

## How it works

1. Finish a preview with the native Turbo 4 or Turbo 2 checkpoint, using uniform Euler steps. Save the velocities from the last two model calls. Each has four channels at 32×32.
2. Compute the last acceleration: `L2(v_last − v_previous) / abs(t_last − t_previous)`. These are **evaluation** times: 0.50 to 0.25 for Turbo 4, 1 to 0.50 for Turbo 2. There is no extra call at zero. This finite difference is a proxy for a turn or change of speed, not geometric curvature.
3. Rank the 40 previews from highest acceleration to lowest, separately for each checkpoint. Break ties by ascending SHA-256 digest of the case ID. The score uses neither the reference nor the other checkpoint's output.
4. Spend the remaining calls on complete Turbo 20 draws from the stored initial noise of the selected cases. Don't continue from the preview or generate a new sequence of seeds. Charge both draws: one restarted case costs 24 or 22 calls.

For the pilot we actually captured all four checkpoints for every case: 80 + 160 + 320 + 800 = **1,360** calls. The table reuses those draws. No policy was timed in that pilot. Each checkpoint uses guidance 4, batch one, eager PyTorch with CUDA bfloat16 autocast, float32 starting noise and Prism 60M in float32. The [sampler](../../generate.py) supplies the models and image conversion. The [experiment](curvature_gated_student_cascade.py) repeats the guided Euler update so it can replay noise tensors and record the velocity change.

## Warm switching cost

Does switching to a resident Turbo 20 cost more than spending the same calls on fixed Turbo 8? **The difference changed sign for both policies.** We timed the same 20 prompts × two seeds, not new subjects. All four students stayed in memory on one RTX 3090 (PyTorch 2.15.0+cu132, eager, same precision and guidance as above). Every generator call processed **one sprite**, without padding. The 40 cases form a ranking group, not a model batch.

| Policy | Median ms / 40 | Median ms / sprite | Paired Δ ms / sprite | Paired Δ % | Faster blocks |
|---|---:|---:|---:|---:|---:|
| Fixed Turbo 8 | 8507.27 | 212.68 | — | — | — |
| Turbo 4 → 20, 8 restarts | 8512.73 | 212.82 | −0.35 | −0.16% | 4/6 |
| Turbo 2 → 20, 12 restarts | 8514.17 | 212.85 | +0.25 | +0.12% | 2/6 |

After one warm-up group per policy, we ran all six orders of the three policies once each. Every group used 320 calls: 960 warm-up and 5,760 measured calls in total. For each block we subtracted fixed Turbo 8 from the cascade time and divided by 40 for the per-sprite difference, or by that block's fixed time for the percentage. The table reports **medians of paired differences**, not differences of medians. Positive means slower.

| Difference in ms per 40 sprites | Block 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Turbo 4 → 20 | −28.54 | −81.30 | −16.97 | +59.72 | −10.94 | +66.78 |
| Turbo 2 → 20 | +19.13 | −71.88 | −8.08 | +0.82 | +35.74 | +38.09 |

**What we timed.** Synchronized wall time runs from prompt encoding and job packing through CPU RGBA conversion. It includes transfers from the CPU noise bank, live acceleration and score readback, ranking, packing restart jobs in case order, switching students, full restarts and replacing the selected outputs. Median CPU ranking and restart packing alone took 0.221 ms (four-step) and 0.219 ms (two-step) **per group**. That stage is not the total switching cost. Loading, disk I/O, monitoring and verification were outside the timer. We checked the live selections and every final PNG digest against the pilot; saved scores never made the decisions.

These are [warm throughput measurements](switch_cells.jsonl), not time to the first preview, cold-start latency or isolated dispatch overhead. Six blocks on one device establish neither equivalent speed nor a reliable advantage. This comparison adds no quality judgments.

## Limits and background

These are development cases only. The same two noise tensors repeat across subjects. The four-step rule picked none of the ten simple-object cases, so subject mix may drive the differences. The quota requires a group of cases, not a threshold for one request. We didn't measure preference, prompt following, or transfer to other prompts. The original pilot measured calls, not wall-clock savings.

[CAT-Flow](https://arxiv.org/abs/2609.01746) (Li and others) uses consecutive velocities in CAT-OT to adapt step sizes. We took the finite-difference idea but leave the time grid alone. [CoFlow](https://arxiv.org/abs/2610.03202) (Bajpai, Verma and Hanawal) chooses a step count from prompt features. Our rule instead observes a finished preview and switches checkpoints for selected cases. We use neither paper's code.

## Reproduce

From the repository root with [the dependencies](../../requirements.txt) installed:

```sh
p=research/curvature-gated-student-cascade
python "$p/curvature_gated_student_cascade.py"
python "$p/cascade_switch_cost.py"
python -m pytest -q "$p"  # with pytest
```

The default CPU run ranks the [saved accelerations](acceleration.json), prints the restart IDs and recomputes the differences from [all 160 original RGBA sprites](endpoints.png). Each row in the PNG follows prompt order, with columns 2/4/8/20 for seed 42, then 2/4/8/20 for seed 43. IDs use the zero-based prompt index followed by the seed. The PNG contains finished draws, not velocities.

The [timing script](cascade_switch_cost.py) defaults to a CPU audit of the saved order, call counts, stage totals and paired differences, excluding block zero from the statistics. The [CPU tests](test_cascade_switch_cost.py) also check single-row calls, restarts and output placement with toy students.

To recapture on CUDA with public weights (downloaded on first use), use a new directory:

```sh
python "$p/curvature_gated_student_cascade.py" --capture runs/student-cascade
```

This saves and reloads the noise bank, computes the accelerations from the previews and writes the PNGs and JSON before replaying the allocations. The original draws used PyTorch 2.15. Different kernels or random number generators can change pixels and rankings.

To reproduce only the switching measurement on an otherwise idle CUDA device with enough memory for all four students, use a fresh output file. No pilot recapture is needed:

```sh
python "$p/cascade_switch_cost.py" --measure runs/switch-cells.jsonl
```

This rebuilds the CPU noise bank from the CUDA seeds and checks each tensor against its original hash before timing. Outside the timer it compares selected IDs and exact RGBA bytes with the published pilot draws rather than relying on a particular PNG encoder. A mismatch stops the run; don't compare a partial file. Hardware and software can change both timing and exact replay.
