"""Draw sprites with Solstice, score every one with Solstice Sieve, and redraw only the ones Sieve ranks at or above a
threshold, with fresh seeds, up to --retries times. Every attempt is kept.

Sieve (https://huggingface.co/ThalisAI/solstice-sieve) ranks 32x32 sprites by how likely a reviewer is to drop them
(a fragment, cut off, an unreadable shape, a tile, several unrelated objects). Its score is a ranking aid, not a
calibrated probability and not a quality guarantee: --threshold (default 0.95) is a review threshold to tune on your own
prompts. A sprite below it is not approved art, and a sprite that never gets below it is not deleted: it is copied to
review/ and listed in review.jsonl.

Output (--output must be a new folder):
    attempts/<slot>-<attempt>.png   every sprite drawn, first draws and redraws alike
    attempts.jsonl                  one line per attempt: slot, prompt, attempt, seed, file, score, status
    passed/<slot>.png               the attempt that scored below --threshold
    review/<slot>.png               slots still at or above it after the last retry: their lowest-scoring attempt
    review.jsonl                    one line per review slot, with the seed, score and file of each of its attempts
    run.json                        the settings and the Sieve revision used
The exit status is 3 when review/ is not empty.

Dependencies: those of generate.py (torch transformers safetensors numpy pillow huggingface_hub); --sieve-backend onnx
also needs onnxruntime. Sieve's rank.py and weights download from Hugging Face at a pinned revision on first use, or
come from a local copy of that repository with --sieve. Sprites are scored by rank.py's own loader and scorer.

    python generate_sieved.py pytorch/d62-1224/student-20-step.safetensors --prompts-file prompts.txt \
        --output sieved/ --text-encoder prism-60m
"""

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

import generate as G

SIEVE_REPO = "ThalisAI/solstice-sieve"
SIEVE_REVISION = "f73204247e78d697cedd97a69db294985132a370"   # Residual 05 (the repository's default version)
SIEVE_VERSION = "residual05"
SIEVE_FILES = {"onnx": f"{SIEVE_VERSION}/onnx/fp32/model.onnx", "torch": f"{SIEVE_VERSION}/pytorch/fp32/model.safetensors"}


def load_sieve(source=None, backend="torch", revision=SIEVE_REVISION):
    """(rank module, model) from a local Sieve folder, or rank.py and the model file downloaded from SIEVE_REPO."""
    if source is None:
        from huggingface_hub import hf_hub_download
        rank_file = Path(hf_hub_download(SIEVE_REPO, "rank.py", revision=revision))
        model_file = Path(hf_hub_download(SIEVE_REPO, SIEVE_FILES[backend], revision=revision))
    else:
        rank_file, model_file = Path(source) / "rank.py", Path(source) / SIEVE_FILES[backend]
    for file in (rank_file, model_file):
        if not file.is_file():
            raise FileNotFoundError(f"missing {file}")
    spec = importlib.util.spec_from_file_location("solstice_sieve_rank", rank_file)
    rank = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rank)
    model = rank.OnnxModel(model_file) if backend == "onnx" else rank.TorchModel(model_file)
    return rank, model


def sieve_scorer(rank, model, mirror=False):
    """score(paths) -> (scores, warnings), each PNG read by rank.load_sprite and scored by rank.score."""
    def score(paths):
        loaded = [rank.load_sprite(path) for path in paths]
        scores = rank.score(model, np.stack([x for x, _ in loaded]), mirror)
        return scores, [warning for _, warning in loaded]
    return score


def redraw(prompts, out, draw, score, *, seed=0, threshold=0.95, retries=3, pack=64, log=print):
    """Draw one sprite per entry of `prompts` (a slot), score it, and redraw the slots scoring >= threshold.

    draw(prompts, seeds) -> PIL images; score(paths) -> (scores in [0, 1], warnings). Attempt a of slot i uses seed
    seed + i + a * len(prompts), so no two attempts share a seed. Every attempt is written to attempts/ and
    attempts.jsonl; passed/ and review/ get copies. Returns the review rows (one per unresolved slot)."""
    if not prompts or pack < 1 or retries < 0 or not 0 < threshold <= 1 or seed < 0:
        raise ValueError("need prompts, --pack >= 1, --retries >= 0, --threshold in (0, 1] and --seed >= 0")
    out = Path(out)
    out.mkdir(parents=True)
    for name in ("attempts", "passed", "review"):
        (out / name).mkdir()
    history = {i: [] for i in range(len(prompts))}
    pending, review = list(range(len(prompts))), []
    with open(out / "attempts.jsonl", "x", encoding="utf-8") as index:
        for attempt in range(retries + 1):
            again, passed = [], 0
            for start in range(0, len(pending), pack):
                ids = pending[start:start + pack]
                seeds = [seed + i + attempt * len(prompts) for i in ids]
                images = draw([prompts[i] for i in ids], seeds)
                if len(images) != len(ids):
                    raise ValueError(f"drew {len(images)} sprites for {len(ids)} slots")
                files = [f"attempts/{i:06d}-{attempt}.png" for i in ids]
                for image, file in zip(images, files):
                    image.save(out / file)
                scores, warnings = score([out / file for file in files])
                scores = np.asarray(scores, dtype=np.float64)
                if scores.shape != (len(ids),) or not ((scores >= 0) & (scores <= 1)).all():
                    raise ValueError(f"invalid Sieve scores {scores.tolist()} for {len(ids)} sprites")
                for i, s, file, value, warning in zip(ids, seeds, files, scores.tolist(), warnings):
                    history[i].append({"attempt": attempt, "seed": s, "score": value, "file": file})
                    row = {"slot": i, "prompt": prompts[i], "attempt": attempt, "seed": s, "file": file,
                           "score": round(value, 6), "threshold": threshold}
                    if value < threshold:
                        row["status"], row["copied_to"] = "passed", f"passed/{i:06d}.png"
                        passed += 1
                        shutil.copyfile(out / file, out / row["copied_to"])
                    elif attempt == retries:
                        best = min(history[i], key=lambda h: h["score"])
                        row["status"], row["copied_to"] = "review", f"review/{i:06d}.png"
                        shutil.copyfile(out / best["file"], out / row["copied_to"])
                        review.append({"slot": i, "prompt": prompts[i], "file": row["copied_to"],
                                       "best_attempt": best["attempt"], "best_score": round(best["score"], 6),
                                       "threshold": threshold,
                                       "attempts": [dict(h, score=round(h["score"], 6)) for h in history[i]]})
                    else:
                        row["status"] = "retry"
                        again.append(i)
                    if warning:
                        row["warning"] = warning
                    index.write(json.dumps(row) + "\n")
                index.flush()
            log(f"attempt {attempt}: {len(pending)} drawn, {passed} below {threshold}, "
                + (f"{len(again)} to redraw" if again else f"{len(pending) - passed} kept for review"))
            if not again:
                break
            pending = again
    with open(out / "review.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row) + "\n" for row in review)
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help=".safetensors or .onnx model")
    parser.add_argument("--prompt", help="one prompt (or use --prompts-file)")
    parser.add_argument("--prompts-file", type=Path,
                        help="many prompts, one per line (# comments and blank lines skipped)")
    parser.add_argument("--batch", type=int, default=1, help="sprites (slots) per prompt (default 1)")
    parser.add_argument("--pack", type=int, default=64, help="sprites drawn and scored in one pass (default 64)")
    parser.add_argument("--output", required=True, type=Path, help="a new folder")
    parser.add_argument("--threshold", type=float, default=0.95,
                        help="redraw sprites whose Sieve score is at or above this (default 0.95; a review "
                             "threshold, not a probability: tune it on your own prompts)")
    parser.add_argument("--retries", type=int, default=3,
                        help="redraws per slot after the first draw (default 3); 0 only scores")
    parser.add_argument("--seed", type=int, default=0,
                        help="slot i's attempt a uses seed + i + a * slots (default 0)")
    parser.add_argument("--sieve", type=Path,
                        help="a local copy of the Sieve repository (rank.py and the residual05 folder); default: download "
                             f"{SIEVE_REPO} at revision {SIEVE_REVISION[:7]}")
    parser.add_argument("--sieve-backend", choices=tuple(SIEVE_FILES), default="torch",
                        help="torch (default, Safetensors) or onnx (needs onnxruntime); Residual 05 fp32 either way; "
                             "runs on the CPU")
    parser.add_argument("--sieve-mirror", action="store_true",
                        help="average each sprite's score with its left-right mirror (rank.py --mirror)")
    G.add_sampling_options(parser)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--text-encoder", default="prism-60m",
                        help="as in generate.py: prism-60m (default), prism-140m, t5gemma, t5gemma-fp8, "
                             "prism-60m-fp8, prism-140m-fp8, or a repo id / folder")
    parser.add_argument("--text-encoder-dtype", choices=("bf16", "fp8", "fp32"), help="as in generate.py")
    parser.add_argument("--engine", choices=G.ENGINES, help="as in generate.py (default: from the file)")
    parser.add_argument("--cuda-graph", action="store_true", help="as in generate.py (torch engine)")
    parser.add_argument("--compile", choices=G.COMPILE_MODES, help="as in generate.py (torch engine)")
    parser.add_argument("--lora", type=Path, help="as in generate.py")
    parser.add_argument("--lora-strength", type=float, default=1.0)
    args = parser.parse_args()

    if bool(args.prompt) == bool(args.prompts_file):
        parser.error("give --prompt or --prompts-file")
    if args.output.exists():
        parser.error(f"{args.output} exists; choose a new output folder")
    if args.batch < 1:
        parser.error("--batch must be positive")
    try:
        G.validate_sampling(args.checkpoint, args.steps, args.sampler, args.scheduler, args.guidance, args.text_encoder,
                            args.text_encoder_dtype, args.engine, args.lora, cuda_graph=args.cuda_graph,
                            compile=args.compile)
        args.checkpoint = G.solstice_hub.checkpoint(args.checkpoint)
        G.pick_engine(args.checkpoint, args.engine)
        prompts = [args.prompt] if args.prompt else G.read_prompts(args.prompts_file)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    if not prompts:
        parser.error(f"{args.prompts_file} has no prompts")
    slots = [p for p in prompts for _ in range(args.batch)]

    rank, model = load_sieve(args.sieve, args.sieve_backend)
    score = sieve_scorer(rank, model, args.sieve_mirror)
    device = G.resolve_device(args.device)
    backend = G.make_backend(args.checkpoint, device, args.lora, args.lora_strength, args.cuda_graph, args.engine,
                             args.compile)
    steps, sampler = G.resolve_sampling(backend, args.steps, args.sampler, args.scheduler)
    encoder = G.TextEncoder(args.text_encoder or G.TEXT_ENCODER, device, args.text_encoder_dtype)
    static = args.cuda_graph or args.compile or getattr(backend, "engine", None) is not None

    def draw(texts, seeds):
        rows = list(zip(texts, seeds))
        if static:   # one batch shape for every pass, as in generate.py's --prompts-file
            rows += [rows[-1]] * (args.pack - len(rows))
        unique = list(dict.fromkeys(t for t, _ in rows))
        cond, uncond = encoder.encode_many(unique)
        where = torch.tensor([unique.index(t) for t, _ in rows])
        cond = tuple(c.index_select(0, where.to(c.device)) for c in cond)
        x = G.sample(backend, cond, uncond, steps, args.guidance, rows[0][1], sampler, len(rows),
                     seeds=[s for _, s in rows], scheduler=args.scheduler)
        return G.to_images(x[:len(texts)])

    start = time.perf_counter()
    with torch.inference_mode():
        review = redraw(slots, args.output, draw, score, seed=args.seed, threshold=args.threshold,
                        retries=args.retries, pack=args.pack)
    run = {"checkpoint": args.checkpoint.name, "steps": steps, "sampler": sampler, "guidance": args.guidance,
           "scheduler": args.scheduler, "text_encoder": args.text_encoder, "lora": args.lora.name if args.lora else None,
           "lora_strength": args.lora_strength if args.lora else None, "prompts": len(prompts),
           "batch": args.batch, "slots": len(slots), "seed": args.seed, "threshold": args.threshold,
           "retries": args.retries, "sieve": str(args.sieve) if args.sieve else f"{SIEVE_REPO}@{SIEVE_REVISION}",
           "sieve_backend": args.sieve_backend, "sieve_mirror": args.sieve_mirror,
           "passed": len(slots) - len(review), "review": len(review)}
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"{len(slots) - len(review)} of {len(slots)} sprites scored below {args.threshold}, {len(review)} kept "
          f"for review, in {time.perf_counter() - start:.1f} s: {args.output}/")
    return 3 if review else 0


if __name__ == "__main__":
    sys.exit(main())
