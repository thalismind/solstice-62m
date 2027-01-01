# CFG-MP and CFG-MP+

*Inference · [Solstice 62M](../../README.md) · [Research](../README.md)*

**Is it better to spend generator calls on manifold projection than on more CFG steps?** No clear advantage here. At guidance 4, plain projection got one extra teapot lid right. At guidance 8 all three methods got all the requested part colours, but there were still stray marks and odd shapes. Anderson acceleration did not deliver an obvious visual improvement.

![Seed 182 at guidance 4: Euler CFG, CFG-MP, CFG-MP+. Only the middle green teapot has a clearly yellow lid.](182-4-binding.png)

## Background

Jian-Feng Cai, Haixia Liu, Zhengyi Su and Chao Wang, [Improving Classifier-Free Guidance of Flow Matching via Manifold Projection](https://arxiv.org/abs/2601.21892). We implemented [v2](https://arxiv.org/pdf/2601.21892), Eq. 2.5, §§3.3–3.4 and Algorithms 1–2. The authors use a pair of velocity evaluations as an approximate projection, not an exact nearest-point calculation. Their derivation uses gradients, but no model backward pass is needed.

## How it works

On Solstice’s decreasing noise axis, `dt = next − t < 0`. Take an Euler step with the usual classifier-free guidance velocity `u + w(c − u)` to get `z`, where `c` is the prompt velocity, `u` the empty-prompt velocity and `w` the guidance strength. Each projection first moves **against** the unconditional field, then along the conditional field at the moved point. Both calls are at **next**:

```
p = z − dt/2 u(z, next)
G(z) = p + dt/2 c(p, next)
```

- **CFG-MP:** iterate `z ← G(z)` three times.
- **CFG-MP+:** take the first iteration unchanged. Thereafter use Anderson acceleration with window 1, damping 1 (Appendix C.2.3). For each sprite independently, form residual `f = G(z) − z`; choose `a` minimizing `‖f + a(f_previous − f)‖₂`, then mix the two mapped states with weights `a` on the previous and `1 − a` on the current. Equal residuals use the latest. No coefficient clipping. Start new history at every knot.

**Adaptations:** Regular uses only the conditional branch above 0.75001. We project only at arrivals `0 < next ≤ 0.75001`, not at every step as in the paper. The Euler clean estimate `clamp(x − t v, −1, 1)` from the start of the step is fixed throughout each projection and supplies the next step’s self-conditioning. No call at zero; the [model’s](../../model.py) 0.05 denominator floor stays in place.

## Matched pilot

Frozen Regular 1.0 at full depth, Prism 60M fp32, eager PyTorch with bf16 generator autocast, RTX 3090. [Sixteen prompts](inputs.json): four objects with two colour assignments each and eight more objects for structure. Each seed (181 or 182) supplied **one** 32×32 noise tensor repeated across the batch of 16 and shared between strengths 4 and 8. Each method starts from the same tensor and uses the same conditioning. Uniform times. [Euler CFG](../../generate.py) uses 43 steps: 43 conditional + 32 unconditional calls. Both projection methods use 12 steps: 12 conditional + 9 unconditional outer calls and 9 arrivals × 3 iterations × 2 calls, **75 forwards per sprite** (39 conditional + 36 unconditional for projection methods). Only the comparison between the two projections isolates Anderson mixing.

| Guidance | Method | Clear bindings / 8 (181, 182) | Total | Isolated pixels | Mean mask difference | Mean RGB difference |
|---|---|---|---:|---:|---:|---:|
| 4 | Euler CFG | 8, 7 | 15/16 | 2 | — | — |
| 4 | CFG-MP | 8, 8 | 16/16 | 3 | 49.97 | 19.69 |
| 4 | CFG-MP+ | 8, 7 | 15/16 | 6 | 56.25 | 24.11 |
| 8 | Euler CFG | 8, 8 | 16/16 | 1 | — | — |
| 8 | CFG-MP | 8, 8 | 16/16 | 9 | 54.25 | 24.24 |
| 8 | CFG-MP+ | 8, 8 | 16/16 | 5 | 65.25 | 28.29 |

[Visual marks](binding.csv): one AI reader marked all eight sheets with method names hidden and rows shuffled. A match required a recognizable subject with both colours on the specified parts; unclear cases counted as unconfirmed. A single sail in the requested colour sufficed; umbrella handles were judged by the hook. The sole disagreement was the green teapot at seed 182, guidance 4. The scissors at seed 182 read more clearly with Euler at both strengths; the lamp at 181 looked more like a screen with Euler. At 182 and guidance 8 both projections left red marks beside the lamp. Euler left coloured flecks beside the chest. We did not assign structure scores.

[Pixel diagnostics](metrics.csv): `seed` is seed-strength; `mp` and `aa` mean CFG-MP and CFG-MP+ respectively. Each row above covers 32 sprites, including 16 structure cases. No blanks and two sprites touching the canvas edge per row. Isolated counts all opaque pixels with no opaque neighbour in eight directions, including any decorative flecks. Differences from Euler are pixels of alpha XOR and mean absolute 8-bit RGB difference on common foreground, averaged over sprites. Neither measures quality.

[Projection traces](projection.csv): mean L2 norm of `G(z) − z` over 2 seeds × 16 prompts × 9 arrivals (zero-based prompt indices), first → third evaluation, was 0.501 → 0.420 for plain and 0.427 → 0.360 with acceleration at guidance 4; 0.472 → 0.405 and 0.361 → 0.295 at 8. These are measured **before** the corresponding update, not final errors or distances to a true manifold. The trajectories already differ at later arrivals. Old-state weights ranged from −10.55 to 24.67. All outputs were finite.

**Limits:** at strength 4 the paired gain over Euler ranged from 0 to 1 clear matches per seed for CFG-MP and was zero for CFG-MP+. At 8 it was zero for both. These are observed ranges, not confidence intervals. With two shared seeds, one subjective reading and almost no room to improve the colour scores, this pilot cannot establish stability or a general quality gain. Equal calls are not a latency benchmark. No default change.

| Seed and strength | Part colours | Structure |
|---|---|---|
| 181, 4 | [sheet](181-4-binding.png) | [sheet](181-4-structure.png) |
| 182, 4 | [sheet](182-4-binding.png) | [sheet](182-4-structure.png) |
| 181, 8 | [sheet](181-8-binding.png) | [sheet](181-8-structure.png) |
| 182, 8 | [sheet](182-8-binding.png) | [sheet](182-8-structure.png) |

## Reproduce

From the repository root with the [dependencies](../../requirements.txt) and pytest installed, replay the recorded measurements and run the [CPU tests](test_cfg_mp.py) without weights:

```sh
p=research/cfg-mp
python "$p/verify.py" --summary
python -m pytest -q "$p"
```

To repeat the [pilot](pilot.py) with the [sampler](cfg_mp.py), use one visible CUDA device, DejaVu Sans (regular and bold) and a fresh output directory. The [Hub loader](../../solstice_hub.py) resolves Regular 1.0 and [generate.py](../../generate.py) loads Prism 60M, downloading on first use. For cached weights set `HF_HUB_OFFLINE=1`. Regular SHA-256: `cef2731f5db023e5be5b1e8d8e72ba494abaa4b709bbb14e1bee16dc442514ef`; Prism revision: `6a290b0490f7b3dfd824d860019b177c57fa646a`. We used Python 3.12.3, Torch 2.15.0+cu132 and Transformers 5.24.1. Hardware and library differences can change pixels.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
p="$PWD/research/cfg-mp"
mkdir -p runs
( set -e; mkdir runs/cfg-mp; cd runs/cfg-mp
  python "$p/pilot.py"
  python "$p/verify.py" )
```

The [audit](verify.py) checks starting tensors, branch order, times and RGBA decoding. It writes `metrics.csv`, `projection.csv`, shuffled and labelled sheets and a separate row key. It does not assign visual marks. `--summary` reads only the published CSVs, not a new run.
