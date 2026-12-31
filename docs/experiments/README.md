# Experiments

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](../README.md).*

Ideas we tried on Solstice 62M, with the results, including the ones that didn't work. These are notes, not features: unless a page says otherwise, the release scripts and the ComfyUI nodes don't support them. The code for each one is in the [GitHub repository](https://github.com/thalismind/solstice-62m/tree/main/research).

| Experiment | Question | Result |
|---|---|---|
| [Semantic Residual Transfer](semantic-residual-transfer.md) | Can one small network learn from existing LoRAs and correct a style it has never seen? | No. It mostly learns to fill the background |
| [Looped LoRAs](looped-loras.md) | Does a LoRA get better if it can act differently on each pass through the repeated blocks? | No. An ordinary LoRA with the same extra training or the same size does as well |
| [Factorized Diffusion for sprite recolouring and retexturing](factorized-diffusion.md) | Can a finished sprite get new colours or a new material and keep its shape? | Yes: hold part of it while a prompt draws the rest. In the ComfyUI nodes |
| [Stretched position encoding for higher-resolution sampling](stretched-position-encoding.md) | Can the 32 px model draw 48 px sprites without training? | Yes, in one piece, with its positions stretched over the canvas. Patches repeat the subject. In the ComfyUI nodes on GitHub |
