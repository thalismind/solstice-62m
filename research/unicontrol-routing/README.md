# UniControl: task-conditioned routing

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

UniControl is one control network for many kinds of map (edges, depth, pose). It is told which kind it gets. Suppose three such networks give the same answer for each control alone, and for every pair that agrees. Must they give the same answer when the controls conflict? **No.**

**No model was trained, and no sprites were drawn or tested.** This is exact arithmetic on **three made-up routers** with numbers we chose by hand. It shows what can happen, not what a trained network does. We ran neither UniControl nor Solstice, and the [code](unicontrol_routing.py) is ours, not the UniControl authors'.

A **router** here is a small calculation that picks which parts to use, and how strongly, from the names of the tasks. Its **change** is the output minus the output for the same tasks with blank maps (zeros). Give all three routers the same two opposing inputs, +1 and −1: one changes by **−2**, one by **0** and one by **+2**. They differ only in how they use the instruction that names both tasks.

**This is not [Uni-ControlNet](../uni-controlnet-spatial)**, a different method with a similar name (see below).

**See also, on combining controls:** [MixDiffusion](../multicontrol-velocity) mixes the velocities of separate controls, [MaxFusion](../maxfusion-variance) picks between their features, [MIControlNet](../micontrolnet-balancing) balances features and blank maps, [Uni-ControlNet](../uni-controlnet-spatial) puts all maps into one branch, [AnyControl visibility](../anycontrol-visibility) checks maps that overlap, and [Cocktail](../cocktail-spatial-guidance) checks where an edit to attention can spread.

## What UniControl combines

Can Qin and others, [*UniControl: A Unified Diffusion Model for Controllable Visual Generation In the Wild*](https://arxiv.org/pdf/2305.11147v3), train one model on nine tasks. They sample a task uniformly, then take a minibatch from that task. The model predicts noise in a latent image. The 30% dropout in §3.1 is for text prompts, not control maps.

Two parts of the model depend on the task (§3.2, Fig. 2, Appendix A):

1. **Which network reads the map?** A task key selects a small convolutional network, called an expert. The choice doesn't depend on what the map looks like. After the experts the weights are shared. The formula shows two convolutions per expert; Appendix A.1 describes three layers, and the authors' code has three. Our example doesn't depend on that count.
2. **How does the shared network use it?** A task instruction, distinct from the image caption, goes through the CLIP text encoder and a network called the HyperNet. It supplies a multiplier for each **input channel** of each zero-initialized convolution. That means scaling the columns of a weight matrix, not the rows. We follow the explicit axis in §3.2, and the authors' code does the same; Appendix B, Eq. 1 writes the products with the convolution outputs instead.

For two maps at inference, the paper combines two experts' outputs, names both tasks in the instruction and adds foreground and background cues to the caption (§3.3, Fig. 3 left). Fig. 5 and §4.4 show depth with a skeleton and segmentation with a skeleton. Table 4 compares individual tasks, not conflicting pairs. And the example weights of 0.6 depth, 0.3 segmentation and 0.1 Canny are for **one new input** to colourise, not a recipe for mixing supplied maps.

| Part | Whose |
|---|---|
| One expert per task, chosen by a key | The paper's, after [mixture of experts](https://arxiv.org/abs/1701.06538). Ours are two fixed pairs of numbers |
| Gains for the input channels, computed from the instruction | The paper's, in the style of [StyleGAN2](https://arxiv.org/abs/1912.04958), which it cites. Ours is one 2×3 matrix in place of CLIP and the HyperNet |
| Adding two experts and naming both tasks | The paper's (§3.3, Fig. 3). Weighting both by 1 is our choice |
| Instruction vectors, shared context, the rule for a missing map, the three routers and the 48 cases | Ours |
| The general point that two inputs tested one at a time don't show how they act together | Old: statistics calls it an [interaction](https://en.wikipedia.org/wiki/Interaction_%28statistics%29) |

**The authors' public code does less than the paper here.** We read [it](https://github.com/salesforce/UniControl/tree/e84d8d2) (revision `e84d8d2`) but didn't run it.

- **One map, one task.** Each call [picks a single expert](https://github.com/salesforce/UniControl/blob/e84d8d2/cldm/cldm_unicontrol.py#L358-L376). We found no code for two maps or for the weighted mix of experts, so we can't say how the paper's two-map pictures were made.
- **The instruction doesn't reach the gains.** The code passes on only the [first token](https://github.com/salesforce/UniControl/blob/e84d8d2/cldm/cldm_unicontrol.py#L439) of CLIP's output for the instruction; the [demo](https://github.com/salesforce/UniControl/blob/e84d8d2/inference_demo.py#L115) and [version 1.1](https://github.com/salesforce/UniControl/blob/e84d8d2/cldm/cldm_unicontrol_v11.py#L439) do too. That token is always the start marker, and CLIP's text encoder lets a token see only what comes before it. We ran the public CLIP text encoder on the code's 13 instructions, a two-task instruction and an empty one: all 15 first tokens were **identical**. So with this code the gains are the same for every task, and only the expert depends on the task. Our example follows the paper's description, where the instruction matters.
- **One link is left out.** The gains scale the encoder's links and two convolutions in the map reader, not the link after the middle block.

**[Uni-ControlNet](../uni-controlnet-spatial) is a different method.** Shihao Zhao and others, [*Uni-ControlNet: All-in-One Control to Text-to-Image Diffusion Models*](https://arxiv.org/pdf/2305.16322v3), concatenate local maps by channel and use them to scale and shift normalized features at several resolutions. They zero the channels for dropped conditions during training and don't drop pose (§§3.2–3.3 and the setup in §4). We don't assume that convention for Qin and others.

## How the example works

The paper doesn't give a rule for settling contradictions. We hold everything else fixed, including the context, so the change can't come from a different caption.

At one location, let two controls A and B make signed claims `a` and `b` about the same quantity. Each can be −1, 0, +1 or absent. Zero means a supplied blank. Each expert produces two numbers:

```text
A(a) = (2a, a)       B(b) = (b, 2b)
```

Add the active experts' outputs to get `f`. Add `(1,1)` once for the shared context. Multiply each channel by its gain `h` and sum the two channels (one 1×1 kernel `[1,1]`, no bias). With no active controls, bypass the whole calculation and return zero.

Each router maps an instruction `e` to gains by `h = H_d e`. The three choices of `d` are different weights, not a strength dial.

```text
H_d = [ 1  2   d ]       d = −1, 0 or +1
      [ 2  1  −d ]

Task     Instruction e     Gains h       Output
A        (2,0,0)           (2,4)         6 + 8a
B        (0,2,0)           (4,2)         6 + 8b
A and B  (1,1,1)           (3+d,3−d)     6 + 9(a+b) + d(a−b)
```

Neither single task uses the third column of `H_d`. With both tasks, the part that depends on that column vanishes when `a = b`. But for `(+1,−1)` the expert sum is `(1,−1)`, **not zero**. Adding context gives `(2,0)`. The first gain alone now determines the answer: 4, 6 or 8. The same route with two blanks gives 6.

**By hand, for `d = −1`.** A(+1) is `(2,1)` and B(−1) is `(−1,−2)`, so `f = (1,−1)`. With the context that's `(2,0)`. The gains are `(3−1, 3+1) = (2,4)`, and `2×2 + 4×0 = 4`. Two blanks leave only the context: `2×1 + 4×1 = 6`. The change is 4 − 6 = **−2**.

## Results

One site, all 16 ordered inputs, each with the same three choices of `d`: [48 rows](grid.csv). No sampled subjects or random seeds. We chose integer features so we could hold the experts' contributions fixed across routers and check the results exactly against the formulas. A finished image wouldn't tell us what either expert contributed. This is a complete grid, not a sample for estimating a success rate or confidence interval.

**Off** means absent. **Change** is as defined at the top. **Separate** adds the two single-task outputs and subtracts their own blanks. The triples are in order `d = −1, 0, +1`.

| A | B | Raw output | Change | Separate change |
|---|---|---:|---:|---:|
| off | off | 0, 0, 0 | 0, 0, 0 | 0 |
| 0 | off | 6, 6, 6 | 0, 0, 0 | 0 |
| 1 | off | 14, 14, 14 | 8, 8, 8 | 8 |
| 1 | 0 | 14, 15, 16 | 8, 9, 10 | 8 |
| 1 | 1 | 24, 24, 24 | 18, 18, 18 | 16 |
| 1 | -1 | 4, 6, 8 | -2, 0, 2 | 0 |
| -1 | 1 | 8, 6, 4 | 2, 0, -2 | 0 |

Adding the single-task outputs counts the context twice. That doesn't explain the whole difference. For `(1,1)`, the separate sum is 28 against 24 together. Even after subtracting 12 and 6 respectively, the changes are **16 versus 18**. Blank subtraction is a diagnostic, not a proposed way to combine maps.

### What changes the answer?

- **Removing a control.** At `d = 0`, removing B but keeping the two-task instruction gives 15 for A = 1, just like a blank B, instead of 14. At `d = −1` that mistake is invisible for A alone; at `+1` it's invisible for B alone. Skipping a zero-strength expert **and** choosing the instruction from the remaining keys recovered the correct single-task result in both directions.
- **Changing the instruction.** Using `(1,1,0)`, the average of the single-task instructions, removes all dependence on `d` in this linear example. We don't know where a real combined instruction lies relative to the individual embeddings.
- **Checking the scaling axis.** A zero kernel hides every difference: all 48 outputs are zero. With kernel `[[1,2],[3,4]]`, gains `(2,4)` and input `(1,2)`, scaling inputs gives `(18,38)`. Scaling outputs instead gives `(10,44)`.

## What this means for Solstice

Our [ControlNet](../controlnet) reads each map in its own branch. The [branch and hooks](../../solstice_control.py) add strength-scaled features at the 32×32 and 16×16 skips and the 8×8 core output. A missing map or zero strength bypasses the branch. There is no joint task instruction to undo. The [`--control` option](../../generate.py) can be given more than once: each net keeps its own branch and strength, and their features are added. That isn't a UniControl router.

We keep separate branch additions as the reference for combining controls. They preserve a separate strength for each map, not independent effects on the final picture. Sharing a branch after the map readers would change the architecture. This arithmetic doesn't say which design draws better, how trained weights settle a conflict or whether either map is followed.

## How to run

From this folder alone, Python 3.12 on CPU, standard library only:

```sh
python unicontrol_routing.py
python -m unittest -v test_unicontrol_routing
```

The first command prints the grid as CSV. The [tests](test_unicontrol_routing.py) compare it with the saved rows, check the formulas and exercise the controls above. No downloads or model weights needed.
