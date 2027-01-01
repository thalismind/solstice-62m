"""Measure complete trainer processes with paired cold and warm compiler caches."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

MODES = {
    "base": [],
    "compile": ["--compile", "default"],
    "reduce": ["--compile", "reduce-overhead"],
    "reduce-cast": ["--compile", "reduce-overhead", "--fast-bf16"],
    "reduce-ab": ["--compile", "reduce-overhead", "--fuse-ab"],
    "reduce-qk": ["--compile", "reduce-overhead", "--triton-qk"],
    "reduce-ab-qk": ["--compile", "reduce-overhead", "--fuse-ab", "--triton-qk"],
    "reduce-stack-ab": ["--compile", "reduce-overhead", "--fuse-ab", "--triton-train", "all"],
    "graph": ["--train-graph"],
    "graph-dense": ["--train-graph", "--fast-bf16", "--fast-prompt"],
    "stack": ["--train-graph", "--fast-bf16", "--fast-prompt", "--triton-train", "all"],
}
for key in ("reduce-ab", "reduce-qk", "reduce-ab-qk", "reduce-stack-ab"):
    MODES[key + "-cast"] = MODES[key] + ["--fast-bf16"]
# Both benchmarks use the same opt-ins on top of the dense compiled BF16 stack.
BLACKWELL_OPTIONS = {
    "reduce-tiles": ["--ab-tiles"],
    "reduce-trim": ["--trim-prompt"],
    "reduce-buckets": ["--sparse-sc"],
    "reduce-tiles-trim": ["--ab-tiles", "--trim-prompt"],
    "reduce-tiles-buckets": ["--ab-tiles", "--sparse-sc"],
    "reduce-tiles-trim-buckets": ["--ab-tiles", "--trim-prompt", "--sparse-sc"],
    "reduce-tiles-prefetch": ["--ab-tiles", "--sparse-sc", "--prefetch-sc"],
    "reduce-tiles-trim-prefetch": ["--ab-tiles", "--trim-prompt", "--sparse-sc", "--prefetch-sc"],
    "reduce-tiles-trim-prefetch-kv": ["--ab-tiles", "--trim-prompt", "--sparse-sc", "--prefetch-sc", "--share-kv"],
    "reduce-tiles-trim-prefetch-kv-split": ["--ab-tiles", "--trim-prompt", "--sparse-sc", "--prefetch-sc", "--share-kv",
                                            "--ab-split"],
    "reduce-tiles-trim-prefetch-kv-split-shadow": ["--ab-tiles", "--trim-prompt", "--sparse-sc", "--prefetch-sc",
                                                   "--share-kv", "--ab-split", "--ab-shadow"],
}
for key, flags in BLACKWELL_OPTIONS.items():
    MODES[key] = MODES["reduce-stack-ab-cast"] + flags
MODES["stack-ab"] = MODES["stack"] + ["--fuse-ab"]
for key in ("norm", "gate", "qk"):
    MODES["without-" + key] = MODES["stack"] + ["--no-triton-" + key]
for key, flag in (("cast", "--fast-bf16"), ("prompt", "--fast-prompt")):
    MODES["without-" + key] = [arg for arg in MODES["stack"] if arg != flag]


def read_run(folder):
    records = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
    losses = [v for row in records for v in row.get("losses", [])]
    val = [row["val"] for row in records if "val" in row]
    if (len(losses) != 1000 or len(val) != 5 or not (folder / "lora.safetensors").is_file()
            or not all(map(math.isfinite, losses + val))):
        raise ValueError(f"Incomplete or nonfinite run in {folder}")
    times = {row["step"]: row["elapsed_s"] for row in records if "elapsed_s" in row}
    # Skip first interval and intervals containing validation.
    ms = statistics.median((times[i] - times[i - 50]) * 20 for i in times if i % 250 != 50)
    return dict(losses=losses, validation=val, steady_ms=ms, first_50_s=times[50])


def compare(result, reference):
    for key in ("losses", "validation"):
        pairs = list(zip(result[key], reference[key], strict=True))
        result[key + "_max_relative"] = max(abs(x-y) / max(abs(y), 1e-12) for x, y in pairs)
        result[key + "_max_absolute"] = max(abs(x-y) for x, y in pairs)
    result["pass"] = result["losses_max_relative"] <= .01 and result["validation_max_relative"] <= .005


def wait_idle(index, seconds):
    """Require consecutive low utilization samples before starting a new measurement."""
    quiet = 0
    while quiet < seconds:
        info = subprocess.check_output(["nvidia-smi", "-i", str(index),
                                        "--query-gpu=memory.free,utilization.gpu",
                                        "--format=csv,noheader,nounits"], text=True)
        free, busy = map(int, info.strip().split(","))
        quiet = quiet + 5 if free >= 8192 and busy < 10 else 0
        time.sleep(5)


def measure(args, mode, repeat, warm):
    name = f"{mode}-{repeat}"
    cache = args.out / "cache" / (f"{mode}-1" if args.reuse_cache else name)
    folder = args.out / (name + ("-warm" if warm else "-cold"))
    report = folder / "result.json"
    if report.exists():
        return json.loads(report.read_text())
    wait_idle(args.monitor_gpu, args.idle_seconds)
    folder.mkdir(parents=True, exist_ok=True)
    if not warm:
        cache.mkdir(parents=True, exist_ok=True)
        if any(cache.iterdir()):
            raise ValueError(f"Cold cache already populated at {cache}. Choose a fresh output folder.")
    env = os.environ.copy()
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        env[key] = str((cache / key).resolve())
    command = [sys.executable, str(Path(__file__).with_name("train_lora.py")), "train",
               "--model", "d62-1224", "--data", str(args.data), "--prior-dir", str(args.prior),
               "--steps", "1000", "--batch", "16", "--rank", "16", "--val-frac", "0.1",
               "--eval-every", "250", "--seed", "42", "--text-encoder-dtype", "fp8",
               "--log-step-losses", "--out", str(folder), *MODES[mode]]
    print(folder, time.ctime(), flush=True)
    with (folder / "trainer.log").open("w") as log:
        start = time.perf_counter()
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        elapsed = time.perf_counter() - start
    result = read_run(folder)
    peaks = re.findall(r"peak GPU memory.*?([0-9.]+) GB", (folder / "trainer.log").read_text())
    result.update(mode=mode, repeat=repeat, warm=warm, seconds=elapsed, peaks_GiB=list(map(float, peaks)))
    report.write_text(json.dumps(result, indent=1) + "\n")
    print({k: v for k, v in result.items() if k != "losses"}, flush=True)
    return result


def summarize(out):
    baseline = out / "base-1-cold/result.json"
    reference = json.loads(baseline.read_text()) if baseline.exists() else None
    groups = {}
    for report in sorted(out.glob("*-*/result.json")):
        trial = json.loads(report.read_text())
        if reference:
            compare(trial, reference)
        key = trial["mode"] + ("-warm" if trial["warm"] else "-cold")
        groups.setdefault(key, []).append(trial)
    summary = {}
    for key, trials in groups.items():
        row = dict(seconds=[t["seconds"] for t in trials],
                   median_s=statistics.median(t["seconds"] for t in trials),
                   steady_ms=statistics.median(t["steady_ms"] for t in trials))
        if reference:
            row["pass"] = all(t["pass"] for t in trials)
            for field in ("losses_max_relative", "validation_max_relative", "losses_max_absolute",
                          "validation_max_absolute"):
                row[field] = max(t[field] for t in trials)
        summary[key] = row
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reuse-cache", action="store_true",
                   help="run cold once per mode, then repeat warm trials in separate processes")
    p.add_argument("--idle-seconds", type=int, default=0, help="wait for a quiet GPU before each trial")
    p.add_argument("--monitor-gpu", type=int, default=0, help="physical nvidia-smi index for idle check")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=["base", "compile", "reduce", "stack"])
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    for repeat in range(1, args.repeats + 1):
        for mode in args.modes if repeat % 2 else reversed(args.modes):
            # Eager has no compiler to warm. Measure one process per repeat.
            for warm in ((False,) if mode == "base" else (False, True)):
                if args.reuse_cache and mode != "base" and repeat > 1 and not warm:
                    continue
                measure(args, mode, repeat, warm)
                summary = summarize(args.out)
    if any(not row.get("pass", True) for row in summary.values()):
        raise SystemExit("Loss comparison failed. Inspect summary.json.")


if __name__ == "__main__":
    main()
