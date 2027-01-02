# Pixel-verified solver search

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Does Turbo choose the same eight sampling times when we fit them to the sprite's outline and text similarity instead of its distance from Regular?

**No.** Both fits reduced mean squared error (MSE) to Regular compared with uniform spacing. The MSE fit reduced it further, but **raised** the loss based on the decoded sprite. These are measurements on the same examples used for fitting. “Verified” here means scored by a formula, not checked for visual quality.

![Four rows of sprites: beekeeper, badger, bamboo and fishing rod. Each row compares three Turbo schedules and Regular.](examples.png)

*Left to right: uniform, MSE fit, pixel fit, Regular. First four prompts, seed 18276341. Look at the colour of the rod in the bottom row. The columns differ only in sampling times for the first three draws; the last is a different model and sampler.*

**See also:** [Solver error cross](../solver-error-cross) looks at rounding instead of step placement: in made-up numbers, equal counts of changed pixels can hide different changes.

## Results

Solstice 62M 1.0, 32×32, Turbo 8 Euler, guidance 4, Prism 60M. Every row uses the same [32 prompts](development.json) and two seeds (18276341 and 90427163). Equal means over the 64 cases, judged numerically. Lower for both losses and the structure penalty, higher for cosine similarity.

| Schedule | Raw MSE | Pixel loss | Structure penalty | Text cosine |
|---|---:|---:|---:|---:|
| Uniform | 0.114055 | −0.073539 | −1.894500 | 0.240128 |
| Shift 0.8 | 0.112518 | +0.031777 | −1.865110 | 0.240198 |
| Shift 0.95 | 0.112953 | −0.030580 | −1.877919 | 0.240497 |
| Shift 1.05 | 0.114428 | −0.034272 | −1.889480 | 0.239714 |
| Shift 1.25 | 0.116060 | +0.106615 | −1.860874 | 0.239013 |
| Fit to MSE | **0.107305** | +0.095155 | −1.852788 | 0.239842 |
| Fit to pixel loss | 0.111033 | **−0.150616** | −1.900113 | 0.241256 |

The objectives disagreed even on the five starting schedules. The MSE search started at shift 0.8. The pixel search started at uniform. The two fits moved the seven interior times to:

- **MSE:** 0.759358, 0.656396, 0.500000, 0.482143, 0.267425, 0.238976, 0.128077.
- **Pixel:** 0.843750, 0.750000, 0.609375, 0.574219, 0.281250, 0.171875, 0.125000.

These are selected development means, not estimates on new subjects. The two seeds repeat across prompts. A separate part of a drawing can be intentional, and text cosine doesn't tell us whether a specific detail was drawn. Neither objective measures preference. We didn't test transfer, speed or visual quality.

## How it works

1. **Teacher agreement.** Draw Regular once per case with 30-step Heun, self-conditioning and guidance 4 in its usual interval. Start Turbo from the same noise. Average the squared difference across all four raw channels and every pixel, before clipping, rounding or thresholding alpha.
2. **Structure.** Decode Turbo with [generate.py](../../generate.py). Count 8-connected opaque components, opaque pixels outside the largest component and pixels with at most one opaque neighbour in the surrounding eight. Use [distill.py's `outline`](../../distill.py) for the fractions of the boundary that are dark or are breaks in the dark outline. The penalty is `10 × (opaque pixels < 8) + max(components − 1, 0) + 0.15 × outside + 0.3 × sparse − 2 × dark + 3 × breaks`.
3. **Text.** Composite on white, enlarge to 384×384 by nearest neighbour and take the cosine between the normalized SigLIP image and text embeddings. Prefix the prompt with `pixel art of `. The paired alternative texts (foils) were encoded too, but only the requested text contributes.
4. **Pixel loss.** Use `z(mean structure) − z(mean cosine)`. For each term, subtract its mean and divide by its population standard deviation across all 5 × 64 control draws. Freeze those numbers for the entire search: (−1.877577, 0.270211) for structure and (0.239910, 0.020024) for cosine. A negative loss is possible.
5. **Search.** Use the [coordinate fitter](../optimized-timestep-placement/fit_timesteps.py) independently for each loss. Start with uniform times from 1 to 0 and four shifts `s × t / (1 − t + s × t)`. From the first minimum, visit each interior time in order. Try moving it halfway towards either neighbour, keeping a change only for a strict decrease. Repeat with quarter moves. No solver coefficients or model weights change.

Each search saw 33 distinct schedules: five shared controls and 28 further trials. Every schedule cost eight student calls per image. The 56 new trials used 28,672 student row evaluations and 3,584 SigLIP image encodings. They reused the saved controls and Regular endpoints. An additional 21,504 conditional Regular evaluations measured self-loss for diagnostics only; the reproduction omits that unused diagnostic.

## Background

[Optimize Your Sampling](https://arxiv.org/abs/2608.18040) (Zhang and others) motivated fitting the times directly to the score of interest. We use coordinate search, not their Bayesian optimization. [Differentiable Solver Search](https://arxiv.org/abs/2505.21114) (Wang and others) searches coefficients too. [Inference-Time Scaling](https://arxiv.org/abs/2501.09732) (Ma and others) searches over noise; here we hold the noise fixed. We use [SigLIP](https://arxiv.org/abs/2303.15343) (Zhai and others), specifically [Google's SO400M model](https://huggingface.co/google/siglip-so400m-patch14-384). The combined loss is ours.

## Reproduce

From the repository root with [the dependencies](../../requirements.txt) installed:

```sh
p=research/pixel-verified-solver-search
python "$p/pixel_verified_solver_search.py"
python -m pytest -q "$p"  # with pytest; SciPy for the structure test
```

The [script](pixel_verified_solver_search.py) replays both searches on CPU. [Saved measurements](scores.jsonl) contain one line per distinct schedule in first-use order, with full precision times and `[MSE, structure, cosine]` per case, seed first and then prompt in file order. Replay recomputes the scales, choices and table; it does not remeasure the images.

To draw and score the full search again, use a CUDA build of PyTorch and a new output directory:

```sh
python -m pip install scipy sentencepiece protobuf
python "$p/pixel_verified_solver_search.py" --refit runs/pixel-search
```

This downloads the public checkpoints as needed and writes `scores.jsonl` and `examples.png`. The saved run used PyTorch 2.15, Transformers 5.24.1, eager sampling with bfloat16 autocast, float32 noise and Prism, float16 SigLIP and batches of 32 prompts per seed. Rounding differences can change the search path. The experimental times use the research sampler, not the Regular fitted scheduler in `generate.py`.
