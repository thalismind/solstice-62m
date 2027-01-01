# Research

Experiments on Solstice 62M, one folder each, with code you can run yourself. They use the public weights and LoRAs, and the scripts in this repository. They are experiments, not features: unless a row says otherwise, `generate.py` and the ComfyUI nodes don't use them.

## Training

Teaching the model or a LoRA something new.

| Project | Question | Result |
|---|---|---|
| [Semantic Residual Transfer](semantic-residual-transfer) | Can one small network learn from existing LoRAs and correct a style it has never seen? | No. It mostly learns to fill the background. On eight styles without a LoRA it adds a look of its own, but stronger guidance gives the asked style more often |
| [Looped LoRAs](looped-loras) | Does a LoRA get better if it can act differently on each pass through the repeated blocks? | No. An ordinary LoRA with the same extra training or the same size does as well |
| [Finding wrong captions by loss](finding-wrong-captions-by-loss) | Can the model itself tell which captions in a training set are wrong? | A caption from another picture, nearly always, before any training. One wrong detail, only some of the time; more with a LoRA trained on the style. Tested on sprites the model drew itself. In the trainer as `--score-images` |
| [Hard example mining with adaptive repeats](adaptive-repeats) | Does a LoRA get better if the images it learns worst are shown more often? | Not in our test (one character, two seeds). By highest loss, the weak group ended 3% worse on unseen sprites; by loss for its detail, nothing changed. In the trainer as `--adaptive-repeats`, off by default |
| [Graph-vector shading](graph-vector-shading) | Can a loss tell a neighbouring colour swap from a tint at the same pixel error? | On 32 px Solstice priors, the swap cost more in 96.2% of 926 matched pairs with graph, 89.6% with joint and 71.9% with vector. Both additions missed detached flecks. Edit sensitivity only; no training |
| [ControlNet](controlnet) | Can a small trained network follow edges, depth, parts or a scribble better than the free guide? | Edges and depth: yes, without clearly getting the prompt right more often (28 subjects, two trainings each). Segmentation barely. Scribble only if its outline may be a pixel off. Pose not tested yet. [Trained nets on Hugging Face](https://huggingface.co/ThalisAI/solstice-62m-controlnet), and code to train your own |

## Distillation

Making a faster student from a finished model.

| Project | Question | Result |
|---|---|---|
| [Matched Reflow records](matched-reflow-records) | Can we recover matched noise and endpoints without selecting among alternatives? | In a CPU fixture, eight records shared four starts. Adding four unlabeled pairs left the records byte-identical. No training or preference test |
| [Improved Reflow](improved-reflow) | Can the trainer pair the teacher's starting noise with its final sprite instead of matching short steps? | Yes, in a toy CPU test. `gate` matched the run's final evaluation and all 136 EMA tensors matched after resume. Research patch only; sprite quality untested |

## Inference

Drawing and editing with the released weights, without any training.

| Project | Question | Result |
|---|---|---|
| [Frozen Euler grid transfer](frozen-grid-transfer) | Do eight Euler intervals fitted to Regular help Turbo 8 too? | No on a 16-prompt development replay. Raw error to Regular Heun 30 fell for Regular but rose for Turbo versus both controls |
| [Sparse MLP refresh](sparse-mlp-refresh) | Can we reuse MLP outputs and keep the outline closer to dense sampling? | Protecting the previous boundary cut mean opacity disagreements from 3.06 to 1.78 pixels at equal work. Both policies saved about 4% of sampler time at batch 16; the isolated sparse MLP was slower at batch one |
| [TACache: trajectory-aware caching](tacache) | Can we skip model calls and keep the 40-step sprite? | 11 calls on Guidance 40 sped up batch-16 sampling by 3.60×. Correcting velocities beat plain reuse on mean error, but uniform 11-step Euler stayed closer at similar speed |
| [Rectified-CFG++](rectified-cfg-plus-plus) | Does midpoint guidance improve colour binding or outlines at equal calls? | No clear gain at 47 calls. One shuffled AI reading confirmed 27/32 part-colour assignments vs 29/32 each for CFG Euler and Heun. |
| [CFG-MP and CFG-MP+](cfg-mp) | At 75 calls, does projection with or without Anderson acceleration help? | No clear gain. One extra clear colour binding for plain projection at guidance 4, all tied at 8, on two shared seeds. |
| [Output-guided noise search](output-guided-noise-search) | With eight draws, does exploring near the best starting noise beat independent draws? | No clear gain on 32 development prompts drawn twice: +0.047 score units (95% family bootstrap −0.069 to +0.150). No preference test |
| [Causal alpha-cache diagnostics](causal-alpha-cache-diagnostics) | Does the last estimated outline locate the next opacity changes? | On dense Guidance 40 traces, marking 34.93% of 16×16 tokens caught 98.21% of flips versus 36.47% expected at random. No caching or speed test |
| [Factorized Diffusion for sprite recolouring and retexturing](factorized-diffusion) | Can a finished sprite get new colours or a new material and keep its shape? | Yes: hold part of it while a prompt draws the rest. In the ComfyUI nodes, as Pixel Art Shading Guide and Pixel Art Structure Guide |
| [Stretched position encoding for higher-resolution sampling](stretched-position-encoding) | Can the 32 px model draw 48 px sprites without training? | Yes, in one piece, with its positions stretched over the canvas (tested on 16 subjects). Patched heads repeat the subject or add parts. In the ComfyUI nodes, as Pixel Art 48 px Sampler |
| [FlowEdit for sprites](flowedit) | Can a few changed words edit a finished sprite and leave the rest alone? | Yes for swaps and recolours, with a third to a half of the pixel changes of RF-Inversion (tested on five edits). Added parts come out small. In the ComfyUI nodes, as mode `flowedit` of Pixel Art Edit |
| [Symmetry guide](symmetry-guide) | Can a front view be made symmetric while it is drawn? | Yes, for objects, buildings and faces, with no extra model runs. Held items double or break: use half strength or none. In the ComfyUI nodes as the Symmetry Guide |
| [Reference attention](reference-attention) | Can the model draw a character again by looking at a finished sprite? | Yes for a new colour in the same pose (3 characters), loosely for a new pose. For turnarounds the same seed alone did about as well (12 subjects). In the ComfyUI nodes, as Pixel Art Turnaround |
| [Shared attention](shared-attention) | Can the model draw a set of items that look like they belong together? | Yes: the same seed does most of it, and looking at the first sprite adds a little (4 item sets). It turns different views of a character into copies. In the ComfyUI nodes, as Pixel Art Item Set Sampler |
| [Regional prompting](regional-prompting) | Can parts of a sprite, or cells of a bigger picture, have their own prompts? | Rarely worth it for parts; it may help when left and right matter (6 sprites). A grid works for scenes; single objects repeat and tall people mostly fail (8 canvases). The grid is in the ComfyUI nodes, as Region Grid Sampler |
| [DiffEdit](diffedit) | Can one item be swapped, added or recoloured with every other pixel kept? | The rest stays exact. The edit works in about a third of swaps and half of additions; most recolours stop halfway (30 edits). In the ComfyUI nodes, as Item Mask and Inpaint |
| [FireFlow for sprite reconstruction](fireflow) | Does FireFlow recover the original colours more closely than Euler or Heun at the same number of model calls? | On one potion, yes: RGB error 1.43 vs 6.89 and 4.19 at 18 calls each. All three kept the silhouette. Experimental in `generate.py` and the ComfyUI nodes |
| [Adaptive loop depth](adaptive-loop-depth) | Where can Turbo skip five core passes while changing the sprite least? | In the final five of 20 steps. Skipping there kept 63/64 masks unchanged vs 3/64 in the first five, at 55 instead of 60 core passes. Colours still changed; speed and quality unmeasured |
| [RF-Inversion and RF-Edit for editing sprites](rf-edit) | Can a new prompt change one thing in a finished sprite and keep the rest? | Often: adding or swapping a part works, removing one doesn't. RF-Inversion makes changes that SDEdit misses; RF-Edit often redraws the subject. In the ComfyUI nodes, as Pixel Art Edit (RF-Inversion and SDEdit) |
| [Palette guidance](palette-guidance) | Does it help to hold a sprite to a palette while it is drawn? | A little: a slow, late pull leaves fewer specks than changing the colours at the end, with three of five palettes. Early pulls break the sprite. In `generate.py --palette` and the ComfyUI nodes |
| [Autoguidance](autoguidance) | Do sprites get better if the model is steered away from a weaker copy of itself? | Not with the weak copy we tried: a few odd sprites are repaired, but the seeds look more alike (8 prompts). In the ComfyUI nodes, as Pixel Art Autoguidance, off by default |
| [Guidance variants](guidance-variants) | Is there a better form of guidance than plain guidance at 4? APG, CFG-Zero\*, CFG++, PAG and schedules | None that we found (8 prompts). Guidance from the start of the draw gives tidier sprites that look alike. The formulas themselves change little |
| [Self-conditioning injection](self-conditioning-injection) | What happens if your sprite replaces the model's own last guess while it draws? | The model follows its shape (8 sources). Image to image came a little closer on average, and looked cleaner. In `generate.py` as `--reference-image` |
| [Functional atlas](functional-atlas) | Can you tell what a LoRA will do from its trigger words or its weights, without drawing with it? | Barely, in 59 released LoRAs; characters are the exception. Similar weights do predict similar side effects. In three hand-picked pairs of LoRAs that fill the background, little was left of one of them |
| [Optimized timestep placement](optimized-timestep-placement) | Can Turbo get closer to Regular by moving its eight sampling steps? | Yes: 2.69% lower held-out mean squared error than the best simple shift, 3.17% lower than uniform. No consistent visual improvement; keep uniform spacing |
| [Particle guidance](particle-guidance) | Does a batch get more varied if its sprites push each other apart while they are drawn? | Yes, 28% more variety at equal cost, but the sprites follow the prompt less and are drawn worse, so it failed our test (60 prompts). Turbo at guidance 1 gives 16% more at no extra cost, and stays closer to the prompt |
| [Solver search for rectified flow](solver-search) | Does BNS improve short Regular draws beyond fitting the evaluation times? | On 64 fresh prompts, fitting the times cut error to Heun 30 more than adding BNS. On the same fitted times BNS cut raw RGBA MSE another 6.8% at 19 calls and 2.7% at 15. One blind AI reviewer tied 49/64 and 54/64 overall; no clear visual gain. |
| [Topological guidance](topological-guidance) | Can we set the number of holes and separate parts of a sprite while it is drawn? | Often, for small counts: at equal cost, one right sprite in 75% of tries, against 53% for picking among more seeds (17 prompts). Four links and five coins still fail. It sets a count, not a subject |
| [SDEdit](sdedit) | Is adding noise and drawing again good enough to edit a finished sprite? | Only if the sprite may change: holding part of it is better for new colours and materials, and FlowEdit changes a third as many pixels when a few words change (five edits). It is the cheapest of them. In `generate.py` as `--init-image`, and in the ComfyUI nodes as mode `sdedit` of Pixel Art Edit |

A project folder holds a README with the results and how to run it, the code, its data files and images, and a CPU test. Where part of a test isn't in the code, the page says so.
