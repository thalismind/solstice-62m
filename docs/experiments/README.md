# Experiments

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](../README.md).*

Ideas we tried on Solstice 62M, with the results, including the ones that didn't work. These are notes, not features: unless a page says otherwise, the release scripts and the ComfyUI nodes don't support them. The code for each one is in the [GitHub repository](https://github.com/thalismind/solstice-62m/tree/main/research).

| Experiment | Question | Result |
|---|---|---|
| [Semantic residual transfer](semantic-residual-transfer.md) | Can one small network learn from existing LoRAs and correct a style it has never seen? | No. It mostly learns to fill the background |
| [Looped LoRAs](looped-loras.md) | Does a LoRA get better if it can act differently on each pass through the repeated blocks? | Not so far. Better on one LoRA of four, mostly from faster learning; still being tested |
