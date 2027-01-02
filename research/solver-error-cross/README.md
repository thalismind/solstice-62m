# Solver error cross: Euler history versus final step precision

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can a pixel disappear because of **earlier** rounding even when changing just the last update leaves it visible? **Yes, in a constructed example.** Two other pixels respond in opposite ways to the combination of history and last step. Counting opaque pixels misses that.

**No model was trained or run, and no sprites were drawn or tested.** All states and velocities are made-up numbers, chosen so that these cases occur. They show what can happen, not how often or whether it happens in a real draw.

**This says nothing about errors in our own 20-step sampler.** The example borrows its 20 evenly spaced times and its update formula. But [generate.py](../../generate.py) keeps the sprite, the velocity and every update in 32-bit floats. On a GPU only the network inside runs in bfloat16. It never makes the 16-bit updates tested here.

The pages on [BOSS](../boss), [Align Your Steps](../align-your-steps), [optimized timestep placement](../optimized-timestep-placement) and [pixel-verified solver search](../pixel-verified-solver-search) study a different error: the one from taking few or badly placed steps. Here the steps stay the same and only the rounding changes.

## What is crossed

Draw in 20 steps, and round more coarsely than usual. Two errors can reach the same value of the finished sprite:

- the **history error** `a`: what coarse rounding in the first 19 steps left behind;
- the **last-step error** `b`: what coarse rounding in step 20 adds on its own.

**Crossing** them means computing all four combinations: neither, only `a`, only `b`, both. With both, the total error is `a + b + i`. The extra `i` is the **interaction**: what the two do together beyond the sum of each alone. It is zero if they don't influence each other.

**Why not just square the errors and add them up?** Take `i = 0`. The square of the total is `(a + b)² = a² + b² + 2ab`. The product `2ab` is often called the cross term. If `a` and `b` are both +2, the square is 16, not 4 + 4 = 8. If they are +2 and −2, it's 0: the errors cancel. So separate squared errors don't tell us the combined one. Summed over a sprite, positive and negative products can also cancel, and a total hides which pixels changed. So we compare **each pixel with its sign** and don't use `2ab` as a score. The interaction `i` is not that product: it can be there even when each error alone changes nothing. At (8,7) below, either one alone leaves the pixel visible; both together hide it.

## How it works

An Euler step adds a velocity times a signed time increment to the current values, the **state**. Changing the arithmetic can change both the next state and the velocity returned there. A final image alone doesn't tell us which history reached a threshold.

We made [one synthetic trace](synthetic.npz.gz) with two 20-step histories starting from identical 32×32 RGBA values. **B** (base) uses ordinary 32-bit updates (FP32) and **H** (half) uses 16-bit ones (binary16). Just above 1, binary16 can only store multiples of 2⁻¹⁰. Both store states and velocities as FP32. We wrote the velocities by hand. The field itself isn't being rounded to half precision. The first letter selects the history through step 19. The second selects the arithmetic for step 20.

For each history `P`, take its own last left state `x` **and its own velocity** `v`. Subtract the stored FP32 times in double precision (last interval about 0.05 to 0). For update precision `Q`, round the product separately from the sum:

```text
product = Q(Q(dt) * Q(v))
Y[P,Q]  = FP32(Q(Q(x) + product))
```

BB and HH must reproduce the stored endpoints byte for byte. BH resets to B's left state for one H update; HB does the reverse. Neither reset feeds another step. Compare HH−BH and HB−BB to change history alone, or HH−HB and BH−BB to change the last arithmetic alone. Their difference of differences is the **interaction** `(HH−HB)−(BH−BB)`. Compute it at each coordinate, not on error norms. In the terms above, `a = HB−BB`, `b = BH−BB` and the total is `HH−BB`.

## Results

One deterministic example, zero subjects and zero sampled seeds. The archive holds 360 Euler updates in all: 20 each for B, H, an exact repeat of B and a run with other times, then 40, 80 and 160 for finer grids. All 360 follow from the stored values exactly. Only B and H enter the table.

A pixel is **opaque** (visible) if its alpha is above zero. **Lost** means opaque in BB but not in the row; **gained** is the reverse. We judged the numbers by scalar rounding and exact site comparisons, not by eye. There is no sampled population for confidence intervals. Coordinates are zero-based `(y,x)`.

| History, last update | Opaque x at y=8, x=4…8 | Lost / gained vs BB, whole grid | Changed red x vs BB, four jointly opaque sites at y=10 |
|---|---|---:|---|
| BB | 4, 5, 6, 7 | 0 / 0 | none |
| BH | 4, 7 | 2 / 0 | 6, 7 |
| HB | 5, 6, 7, 8 | 1 / 1 | 5 |
| HH | 6, 8 | 3 / 1 | 5, 6 |

- **History matters at (8,4).** Six increments of 2⁻¹² near one survive in B and round away in H. The last update subtracts one. Raw alpha in units of 2⁻¹² ends at 6, 8, 0, 0 in table order. The tie when casting the B state makes BH differ from BB, but both stay visible. Neither final precision restores the H history.
  - *By hand, in those units:* alpha starts at 4096. B adds 1 six times and reaches 4102. H can only store multiples of 4 here, so 4097 rounds back to 4096 every time. Subtract 4096 in the last step: B ends at 6, visible, and H at exactly 0, clear. For BH, round 4102 first: it lies halfway between 4100 and 4104 and goes to 4104, which leaves 8. Here `a = −6`, `b = +2`, the total is −6, so `i = −2`.
- **Last arithmetic matters at (8,5).** Both histories are visible with B last and transparent with H last.
- **The two effects interact.** At (8,6) the BH loss recovers in HH; at (8,7) only HH loses the pixel. Visibility interactions are +1 and −1 respectively, and zero everywhere else. Their sum is zero. The gain at (8,8) is separate from the three HH losses.
- **We built those interactions in.** At (8,6), (8,7), (8,8) and red (10,7), both histories have the **same** value before the last step. They differ only because we gave them different last velocities, standing in for a model that answers a slightly different sprite differently. Rounding alone separates the histories only at (8,4) and red (10,5).
- **Equal counts need not mean the same changes.** The two red changes in BH and the two in HH share only (10,6). The red interaction is −1 code at (10,7). HH and BB alone share five opaque sites, with three RGB changes. Restricting to the four sites visible in all four cells removes (8,6), leaving two changes. Missing support isn't agreement.

## What the diagnostic checks

[The reader](solver_error_cross.py) checks the archive digest for this example, the shared input, finite values, time grids, update recurrences, the bitwise B repeat and identical velocities for repeated time/state inputs. The run with other times and the 40/80/160-step runs check the file structure and supply visibility at invented marks. They are not a converged solution. The marks can overlap and don't establish semantic feature loss. A type with no marks has `lost: null`.

- `cells` contains unclipped `[channel][y][x]` values and visibility. `contrasts` includes the four conditional comparisons and HH−BB. `pair` measures raw RMSE and maximum absolute error across all 4,096 values, including hidden colour, and gives pairwise visibility and colour counts.
- `interaction` and each signed contrast carry raw RGBA, opacity differences (`alpha`) and RGB code differences (`rgb_common`) in `common_yx` order. As in `generate.to_images`, clip to [−1,1] in FP32, use alpha strictly greater than zero, and round `(RGB + 1) × 127.5` to nearest even. No palette. With no common opacity there is no RGB comparison.
- `reset_vs_rollout` groups disagreements with BB: `new` in HH only, `shared` in both BH and HH, `recovered` in BH only. These are endpoint comparisons, **not** consecutive time steps.

History includes any response to earlier state changes. These tables cannot isolate a unique earlier cause, estimate how frequently a real trajectory crosses a threshold, or rank solvers by accuracy or visual quality.

## A separate replay check: reduction layout

*This part isn't about Euler steps. It's about another way rounding can spoil a comparison: adding the same numbers in a different order.*

Identical logical values need not give the same FP32 sum if the storage strides (the gaps in memory between neighbouring entries) change. The unweighted single-prompt Prism path in `TextEncoder._encode` takes the returned pool **before** slicing prompt and empty rows. [Our layout control](solver_error_layout.py) models the masked mean, not the encoder: sum all 64 positions of the already masked `[2,64,2304]` FP32 batch along axis 1, then divide by each original attention count clamped to at least one.

We used 37 attended positions with `4, 35 × 2⁻²², −4` in one channel and the reverse in another, signed padding and an empty second row. Native means on one CPU thread, PyTorch 2.15.0, in units of 10⁻⁷:

| State strides | Native means | Allowed at source | Replay with unchanged C-order observation |
|---|---|---|---|
| (147456, 2304, 1) | 1.288749, 2.255311 | yes | passes |
| (64, 1, 128) | 1.804249, 1.997561 | no | passes |
| (442368, 6912, 3), offset 2 | 1.288749, 2.255311 | no | passes |

**At source**, require C-contiguous masked states before copying, even when a different layout happens to agree. **On replay**, reduce a C-order realization of the same logical bytes. Compare to the observed pool byte for byte; never replace it. The different native means, an edit by the smallest possible step and a flipped zero sign failed. Exact sums can vary by CPU and runtime. This is a restriction of the check, not a guarantee about encoder strides. Replay cannot prove the original layout or authenticate execution.

## Sources and reproduction

The data, the controls and this particular comparison are our own. The ideas are old:

- **Small increments that round away** are known as stagnation. Croci and Giles, [*Effects of round-to-nearest and stochastic rounding in the numerical solution of the heat equation in low precision*](https://arxiv.org/abs/2010.16225), analyse it for time-stepping and separate the rounding error of one step from the accumulated one. Carrying the lost part along is a classic remedy: Kahan, [*Further remarks on reducing truncation errors*](https://doi.org/10.1145/363707.363723) (1965). We don't test it.
- **Crossing two causes and reading their interaction** is a standard [factorial experiment](https://en.wikipedia.org/wiki/Factorial_experiment).
- **In diffusion models,** He and others, [*PTQD*](https://arxiv.org/abs/2305.10657), study how errors from a low-precision **network** build up over the steps. Here the network is absent and only the update is rounded.

 We used the Euler step, single-prompt wrapper and RGBA conversion in [Solstice's generator](../../generate.py) as arithmetic references. The pooling expression follows `SolsticePrism.forward` in `modeling_solstice_prism.py` (Prism 60M revision `6a290b0490f7b3dfd824d860019b177c57fa646a`, lines 62–69). No external solver implementation was used.

From this folder, Python 3.10+ and NumPy for the diagnostic; CPU PyTorch for layout and [the tests](test_solver_error_cross.py), plus pytest for the tests:

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python solver_error_cross.py > cross.json
python solver_error_layout.py
python -m pytest -q --confcutdir=. test_solver_error_cross.py
```

The compressed file is the input, not a report. The first command verifies its uncompressed SHA-256, reads the stored arrays without pickle and writes all four endpoints and their comparisons. The tests independently quantize scalar operands by binary spacing, check the interaction along the other axis and exercise invalid pairings, empty support and layout errors.
