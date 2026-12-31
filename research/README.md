# Research

Experiments on Solstice 62M that you can run yourself, one folder each. They use the public weights and LoRAs, and the scripts in this repository. They are experiments, not features: `generate.py` and the ComfyUI nodes don't load what they produce.

| Project | Question | Result |
|---|---|---|
| [Semantic residual transfer](semantic-residual-transfer) | Can one small network learn from existing LoRAs and correct a style it has never seen? | No. It mostly learns to fill the background |
| [Looped LoRAs](looped-loras) | Does a LoRA get better if it can act differently on each pass through the repeated blocks? | Not so far. Better on one LoRA of four, mostly from faster learning; still being tested |

The full results are in [`docs/experiments/`](../docs/experiments/README.md). A project folder has a short README (question, method, result, how to run), its code, and a CPU test in [`tests/`](../tests).
