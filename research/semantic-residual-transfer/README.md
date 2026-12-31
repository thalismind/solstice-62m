# Semantic residual transfer

**Question.** A LoRA corrects something the base model gets wrong when you only ask for it in the prompt. Can one small network learn those corrections from many LoRAs, and then correct a style that has no LoRA?

**Method.** The base model and 52 published LoRAs predict the finished sprite from the same noisy sprites, at 8 noise levels. A LoRA's change has a part that a stronger prompt would also give; we take that out and score only the rest, the *residual*. Every score is on a LoRA and subjects that the predictor never saw. 1 is perfect, 0 is no better than turning the prompt up or down.

**Result.** No. It doesn't replace training a LoRA.

| Predictor | Average score per LoRA |
|---|---|
| Linear filter, 144 parameters | -0.06 |
| Average of the other LoRAs' real corrections, weighted by how similar their text is | 0.13 |
| Conv network, 6.9M parameters | -0.01 (median 0.09) |
| Same network, with the LoRA included in training | 0.74 |

What transfers is mostly "fill the background": on the 15 LoRAs that fill the whole canvas the network scored 0.61, and one fixed picture scored 0.68. Sheets, discussion and limits: [the results page](../../docs/experiments/semantic-residual-transfer.md).

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The base model, the text encoder and the LoRAs download on first use.

```sh
D=research/semantic-residual-transfer

# 1. record what every LoRA changes (GPU; about 3.5 GB on disk)
python $D/capture.py --out runs/srt/captures

# 2. the linear filter, the weighted average and the fixed picture (CPU)
python $D/baselines.py runs/srt/captures

# 3. the network: 6 folds, then one trained on every LoRA (GPU)
python $D/network.py runs/srt/captures --out runs/srt/nets

# 4. a sheet for one LoRA (GPU)
python $D/sample.py --captures runs/srt/captures --nets runs/srt/nets --lora spectral --out spectral.png
```

For a quick look, capture less. This works on a CPU too, slowly. The scores won't mean much with so few LoRAs:

```sh
python $D/capture.py --out runs/srt/small --loras gold ice spectral city --subjects 10 --seeds 1
```

## The code

- [`srt.py`](srt.py): what is measured, the capture files, and the scores.
- [`capture.py`](capture.py), [`baselines.py`](baselines.py), [`network.py`](network.py), [`sample.py`](sample.py): the four steps above.
- [`loras.json`](loras.json): the 52 LoRAs, each pinned to a commit. `fills_canvas` marks the 15 that fill the whole canvas. Variants of one thing (the console eras, the two outlines) are always left out together.
- [`subjects.txt`](subjects.txt): the 128 subjects. Every fifth is a test subject.

This is a cleaned-up version of the code behind the published numbers. Run on the original captures and networks, it gives the scores above.

Test: `python -m pytest tests/test_semantic_residual_transfer.py`
