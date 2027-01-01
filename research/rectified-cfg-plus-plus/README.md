# Rectified-CFG++

*Inference · [Solstice 62M](../../README.md) · [Research](../README.md)*

**Does moving the guidance correction half a step ahead help Regular put colours on the right parts or draw cleaner outlines?** We saw no clear gain. At 47 generator calls per sprite, the two CFG controls each had 29 clear colour matches out of 32, compared with 27 for Rectified-CFG++. Both extra misses were on the same prompt: a green teapot with a yellow lid. This was a small development comparison, not a preference study.

![Seed 172: Euler CFG, Rectified-CFG++ and Heun CFG. The green teapot in the middle row lacks a yellow lid.](172-binding.png)

## Background

Shreshth Saini, Shashank Gupta and Alan C. Bovik, [Rectified-CFG++ for Flow Based Models](https://arxiv.org/abs/2510.07631) (NeurIPS 2025). We implemented [Algorithm 1 and equations 5–8 and 15, v1](https://arxiv.org/pdf/2510.07631) from the paper. This corrects a velocity in rectified flow. It is distinct from the CFG++ adaptation in [guidance variants](../guidance-variants/README.md).

## How it works

Ordinary classifier-free guidance (CFG) compares conditional and empty-prompt velocities **at the current point**. Here, keep the conditional velocity at that point, but look ahead for the difference. With noise time `t` falling from 1 to 0 and signed `dt = next − t`:

1. Get the current conditional velocity `v`. Predict `p = x + dt v / 2` without adding noise.
2. At `m = t + dt / 2` evaluate the prompt (`c`) and empty (`u`) branches **on p** (following equation 7). Set `v* = v + 3(1−t) [c(p,m) − u(p,m)]`.
3. Take the full step `x + dt v*` from the original state. All three calls see the same previous self-conditioning. Commit `clamp(x − t v*, −1, 1)` just once, using the old x.

We follow equation 15 rather than the accompanying description of early strong guidance: the coefficient **increases** as noise falls. We chose exponent 1 and peak 3, the extra weight over the conditional velocity in CFG 4 at the zero-time limit. These are not published Solstice defaults. We kept Regular’s guidance window: use the conditional velocity alone and skip both extra calls when the step starts above 0.75001. The [model](../../model.py) keeps its 0.05 velocity denominator floor. All methods step to zero without evaluating there.

## Settings and results

Regular 1.0, full depth, Prism 60M fp32, eager PyTorch with bf16 generator autocast, RTX 3090. Uniform grids. [Sixteen prompts](inputs.json): four objects with two colour assignments each and eight more objects for structure. Each seed (171–174) supplied **one** 32×32 noise tensor repeated across all 16 prompts in a batch. The three methods got identical text conditions and starts. The [standard integrator](../../generate.py) supplied both CFG 4 controls. Heun updates self-conditioning at each velocity evaluation and finishes with Euler. We counted every conditional (C) and unconditional (U) forward, including the two midpoint calls on 14 corrected steps.

| Method | Steps | C + U | Clear bindings / 8 (171–174) | Total | Edge contact / 64 | Isolated pixels, total | Mean colours |
|---|---:|---:|---|---:|---:|---:|---:|
| Euler CFG | 27 | 27 + 20 | 7, 6, 8, 8 | 29/32 | 3 | 1 | 285.72 |
| Rectified-CFG++ | 19 | 33 + 14 | 7, 5, 7, 8 | 27/32 | 3 | 7 | 299.11 |
| Heun CFG | 14 | 27 + 20 | 7, 6, 8, 8 | 29/32 | 3 | 0 | 263.59 |

**By eye:** one AI reader marked all eight sheets with method names hidden and rows shuffled. [Binding marks](binding.csv) count a recognizable subject with both requested colours on the named parts; uncertain cases count as unconfirmed. One requested sail was enough. The hook, not the shaft, determined umbrella handle colour. At 171 the yellow teapots had green bands but enough yellow on the lids to leave all three unconfirmed. Seed 172 missed the red umbrella’s blue handle and the white boat’s red sail across all three rows. Seed 173’s green teapot lid was a close call in the middle row. In the structure set all methods separated the scissors at 172 and left purple under the handles at 174. We saw no consistent structural advantage. No structural preference score was assigned.

**By measurement:** [all 192 rows](metrics.csv). No blanks. All edge contacts were street lamps. Isolated means an opaque pixel with no opaque neighbour in eight directions. Six of the seven such pixels for Rectified-CFG++ were around the two teapots at 171; detached decoration is not necessarily a fault. Colours are distinct visible 8-bit RGB triplets per sprite, not perceived swatches. Against Euler, Rectified-CFG++ changed the alpha mask by 15.80 pixels on average and Heun by 5.08. Mean per-sprite absolute RGB change on shared foreground was 12.08 and 4.31 respectively (0–255). These measure change, not accuracy.

**Limits:** four shared noise draws, repeated subjects, one subjective reading and no independent replication. The paired difference against either control ranged from −1 to 0 clear matches per seed (out of eight). This is an observed range, not a confidence interval: the 32 cases do not represent independent draws. The two-case gap does not establish a regression. The comparison changes schedule strength, step count and evaluation location together. Equal forward counts do not establish equal latency. No default change.

| Seed | Part colours | Structure |
|---|---|---|
| 171 | [sheet](171-binding.png) | [sheet](171-structure.png) |
| 172 | [sheet](172-binding.png) | [sheet](172-structure.png) |
| 173 | [sheet](173-binding.png) | [sheet](173-structure.png) |
| 174 | [sheet](174-binding.png) | [sheet](174-structure.png) |

## Reproduce

From the repository root with the [dependencies](../../requirements.txt) and pytest installed, replay the recorded measurements and run the [CPU tests](test_rectified_cfg.py) without weights:

```sh
p=research/rectified-cfg-plus-plus
python "$p/verify.py" --summary
python -m pytest -q "$p"
```

To repeat the [pilot](pilot.py) with the [sampler](rectified_cfg.py), use one visible CUDA device, DejaVu Sans (regular and bold) and a fresh output directory. The [Hub loader](../../solstice_hub.py) resolves Regular 1.0 and [generate.py](../../generate.py) loads Prism 60M, downloading on first use. For cached weights set `HF_HUB_OFFLINE=1`. Regular SHA-256: `cef2731f5db023e5be5b1e8d8e72ba494abaa4b709bbb14e1bee16dc442514ef`; Prism revision: `6a290b0490f7b3dfd824d860019b177c57fa646a`. We used Python 3.12.3, Torch 2.15.0+cu132 and Transformers 5.24.1. Hardware and library differences can change pixels.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
p="$PWD/research/rectified-cfg-plus-plus"
mkdir -p runs
( set -e; mkdir runs/rectified-cfg-plus-plus; cd runs/rectified-cfg-plus-plus
  python "$p/pilot.py"
  python "$p/verify.py" )
```

The [audit](verify.py) checks starting tensors, branch order, times and RGBA decoding. It writes `metrics.csv`, shuffled and labelled sheets and a separate row key. It does not assign visual marks. `--summary` reads only the published CSVs, not a new run.
