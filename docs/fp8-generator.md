# fp8 generator files

`release_model.py fp8` writes a weight-only fp8 copy of a Regular, Guidance or Turbo `.safetensors` file. It is about half the size of the bf16 file (64 MiB instead of 121 MiB for Solstice 62M 1.0), and `generate.py` loads it like any other checkpoint. It saves download and disk space, not GPU memory or time: the weights are turned back into fp32 when the file loads.

```bash
# fp8 copies of every released file, same names, in an fp8/ folder; give the fp32 files
python release_model.py fp8 pytorch/d62-1224/*.safetensors --out pytorch/d62-1224/fp8

python generate.py pytorch/d62-1224/fp8/student-20-step.safetensors --prompt "golden crown" --output crown.png
```

## Format

- Every Linear and Conv2d weight is stored as `float8_e4m3fn` with one bfloat16 scale per output row: `<module>.weight` and `<module>.weight_scale` (shape `[out, 1]` for a Linear, `[out, 1, 1, 1]` for a conv). The weight is `weight.float() * weight_scale`. This is the same per-row scheme as the pre-quantised fp8 text encoders.
- The input and output convolutions (`stem_conv`, `out_conv`, under 15k weights between them) and every bias stay bfloat16. Norm weights, gates and embeddings stay float32, as in the bf16 file.
- The metadata is the source file's, with `dtype=fp8`, `weight_dtype=fp8_e4m3fn_rowscale`, `weight_layout` (the layout above in words), "(fp8)" added to `modelspec.title`, a note in `modelspec.description` and a new `modelspec.hash_sha256`. `modelspec.architecture` is unchanged, so LoRAs for the release apply to the fp8 file too.
- The scale is rounded to bfloat16 before the weights are divided by it, so quantising the dequantised weights again gives the same bytes.

## Loading

`generate.py` reads `weight_dtype` from the metadata and dequantises the fp8 weights to fp32 before building the model, on any device (CPU, CUDA or ROCm), so no fp8 support is needed on the GPU. It needs PyTorch 2.1 or newer for the `float8_e4m3fn` dtype, and stops with a clear message on older versions or on an unknown `weight_dtype`. In Python, `generate.load_generator_state(path)` returns the plain state dict of an fp32, bf16 or fp8 file.

Quantise from the fp32 files, so the scales come from the full-precision weights. `--from-bf16` accepts a bf16 file instead.

## How close it is

Measured on an RTX PRO 5000 Blackwell with PyTorch 2.15 on the 36 prompts of [`prompts/everyday-36.txt`](../prompts/everyday-36.txt) × seeds 42–45 (144 sprites per model), the T5Gemma-2b encoder in bf16, each fp8 sprite compared with the bf16 file's sprite from the same noise:

| Model | Colour difference, all pixels (/255) | Colour difference, opaque pixels (0-255) | Silhouette overlap | Identical sprites | Pixels changed |
|---|---:|---:|---:|---:|---:|
| Regular (30 Heun steps, guidance 4) | 0.012 | 6.8 | 98.6% | 0% | 40% |
| Guidance 40-step | 0.007 | 4.1 | 98.9% | 0% | 38% |
| Turbo 20-step | 0.008 | 4.3 | 98.9% | 0% | 37% |
| Turbo 10-step | 0.006 | 3.6 | 99.1% | 0% | 36% |
| Turbo 8-step | 0.007 | 3.6 | 99.1% | 0% | 36% |
| Turbo 5-step | 0.006 | 3.4 | 99.2% | 0% | 37% |
| Turbo 4-step | 0.006 | 3.3 | 99.0% | 0% | 36% |
| Turbo 2-step | 0.006 | 3.1 | 99.0% | 0% | 38% |

On CUDA the fp32 and bf16 files drew identical sprites (bf16 autocast rounds the fp32 weights the same way), so these are also the differences from fp32. Every fp8 sprite is the same subject, pose and palette as its bf16 sprite; no sprite came out the same to the pixel, because many shading pixels move by a few levels. The Regular model differs most, since its 59 guided evaluations compound the rounding. For comparison, the fp8 T5Gemma-2b encoder, measured in a similar way, gave 96.9% silhouette overlap and a colour difference of 7.4 against fp32.

Speed and memory were the same as bf16 (same GPU, eager PyTorch, median of 7 interleaved bf16/fp8 runs; peak is the image model's own allocation). Another job shared the machine, so only the fp8/bf16 ratio is given for time:

| Model | bf16 file | fp8 file | fp8 time / bf16 time, batch 1 and 64 | Peak memory bf16, batch 1 / 64 | Peak memory fp8, batch 1 / 64 |
|---|---:|---:|---:|---:|---:|
| Regular | 121 MiB | 64 MiB | 1.00 / 1.00 | 292 / 668 MB | 291 / 667 MB |
| Turbo 20-step | 121 MiB | 64 MiB | 1.00 / 1.01 | 292 / 663 MB | 292 / 663 MB |
| Turbo 2-step | 121 MiB | 64 MiB | 1.00 / 1.00 | 292 / 663 MB | 292 / 663 MB |

The fp8 file loads about 0.1 s slower (the dequantising) and then runs the same fp32 weights under bf16 autocast, so there is no speed-up even on a GPU with fp8 tensor cores. The image model is small next to the text encoder; to save GPU memory, use an fp8 or Prism text encoder instead.
