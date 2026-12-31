# Research

Experiments on Solstice 62M that you can run yourself, one folder each. They use the public weights and LoRAs, and the scripts in this repository. They are experiments, not features: unless a row says otherwise, `generate.py` and the ComfyUI nodes don't use them.

| Project | Question | Result |
|---|---|---|
| [Semantic residual transfer](semantic-residual-transfer) | Can one small network learn from existing LoRAs and correct a style it has never seen? | No. It mostly learns to fill the background |
| [Looped LoRAs](looped-loras) | Does a LoRA get better if it can act differently on each pass through the repeated blocks? | Not so far. Better on one LoRA of four, mostly from faster learning; still being tested |
| [Recolour and retexture](recolour-retexture) | Can a finished sprite get new colours or a new material and keep its shape? | Yes: hold part of it while a prompt draws the rest. In the ComfyUI nodes, as Pixel Art Shading Guide and Pixel Art Structure Guide |
| [Drawing at 48 px](drawing-at-48px) | Can the 32 px model draw 48 px sprites without training? | Yes, in one piece, with its positions stretched over the canvas. Patches repeat the subject. In the ComfyUI nodes, as Pixel Art 48 px Sampler |

The full results are in [`docs/experiments/`](../docs/experiments/README.md). A project folder has a short README (question, method, result, how to run), its code, and a CPU test in [`tests/`](../tests).
