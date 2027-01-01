"""Time Solstice 62M on one GPU and write timings.json: the numbers behind the card's Pick a model and Speed tables.

For every model in MODEL_DIR (the Regular model at 30 Heun steps with CFG 4, Guidance 40-step and the Turbo
students at their own step counts, all through generate.sample(), the sampler generate.py uses):

- sampler: PyTorch bf16 autocast eager and with --cuda-graph, and the ONNX exports in ONNX_DIR (fp32 and bf16 on
  the CUDA execution provider), at batch 1, 16 and 64, one prompt shared by the batch. The text encoder is not
  included. Each cell is warm-up runs, then the median (and mean, min, max) of timed runs, with the GPU synchronised.
- text_encoder: each encoder alone (T5Gemma-2b bf16, Solstice Prism 60M and 140M fp32): one prompt as generate.py
  encodes it (the prompt and the empty prompt), and 64 distinct prompts in one pass; time and peak GPU memory.
- chain: the whole chain with both models resident, from prompts to RGBA sprites on the CPU (encode, sample, convert),
  for Turbo 20-step and 5-step at batch 1 and 64 with 64 distinct real prompts; time per batch, sprites per second
  and peak GPU memory allocated by PyTorch (the CUDA context adds about 0.5 GB).

Clean numbers only: before and after every cell the script lists the other compute processes on the same GPU
(nvidia-smi). A cell that saw one is retried after a pause (--retries) and kept with "clean": false if it never ran
alone. --allow-process (a name) and --allow-pid name background processes to record but not count (for example video
decoders or an idle shared service on the card); --all-gpus counts processes on every GPU of the machine. Each cell
also records the card's utilization and the machine's load average just before it ran. The file records the GPU,
driver, CUDA, PyTorch, ONNX Runtime and transformers versions, the model files' SHA-256 prefixes and the settings;
no host names or paths.

    python benchmark.py pytorch/d62-1224 --onnx-dir onnx/d62-1224 --out timings.json
    python benchmark.py pytorch/d62-1224 --models student-20-step --sections sampler --engines torch cuda-graph

Dependencies: as generate.py (torch transformers safetensors numpy pillow), onnxruntime-gpu for the ONNX cells.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import torch

# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import generate as G

ROOT = Path(__file__).absolute().parent
SEED = 42
GUIDANCE = 4.0
PROMPT = "a red potion bottle"
PROMPTS_FILE = ROOT / "prompts" / "gallery-144.txt"
# card order; any other *.safetensors in MODEL_DIR (e.g. a second 2-step candidate) follows by name
MODEL_ORDER = ["teacher", "guidance-40-step", "student-20-step", "student-10-step", "student-8-step",
               "student-5-step", "student-4-step", "student-2-step"]
ENGINES = ("torch", "cuda-graph", "onnx-fp32", "onnx-bf16")
SECTIONS = ("sampler", "text_encoder", "chain")
ENCODERS = ("t5gemma", "prism-60m", "prism-140m")
CHAIN_MODELS = ("student-20-step", "student-5-step")
SCHEMA = 1


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_runs(fn, device, warmup=1, repeats=5, clock=time.perf_counter):
    """Run fn warmup times untimed, then repeats times timed (GPU synchronised around each run)."""
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(repeats):
        start = clock()
        fn()
        sync(device)
        times.append(clock() - start)
    return {"median_s": statistics.median(times), "mean_s": statistics.fmean(times), "min_s": min(times),
            "max_s": max(times), "warmup": warmup, "runs": repeats}


def compute_processes(uuid=None, query=None):
    """Other compute processes on the GPU with this UUID (all GPUs if None): [{"pid", "name", "memory_mib"}].
    Only the executable's base name is kept."""
    if query is None:
        def query():
            return subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                   "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                  timeout=30).stdout
    try:
        text = query()
    except Exception:  # noqa: BLE001  (no nvidia-smi: nothing to report)
        return []
    found = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        gpu, pid, name, memory = parts[0], int(parts[1]), parts[2], parts[3]
        if pid == os.getpid() or (uuid and not gpu.endswith(uuid)):
            continue
        found.append({"pid": pid, "name": os.path.basename(name),
                      "memory_mib": int(memory) if memory.isdigit() else None})
    return found


def gpu_utilization(uuid=None, query=None):
    """The GPU's utilization in percent from nvidia-smi (None if unknown)."""
    if query is None:
        def query():
            return subprocess.run(["nvidia-smi", "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=30).stdout
    try:
        text = query()
    except Exception:  # noqa: BLE001
        return None
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and (uuid is None or parts[0].endswith(uuid)) and parts[1].isdigit():
            return int(parts[1])
    return None


class Watch:
    """Measures a cell, retrying while other compute processes share the GPU."""

    def __init__(self, device, allow=(), retries=2, pause=30.0, lister=None, sleep=time.sleep, allow_pids=(),
                 utilization=None, all_gpus=False, load=None):
        self.device, self.allow, self.retries, self.pause, self.sleep = device, set(allow), retries, pause, sleep
        self.allow_pids = set(allow_pids)
        uuid = None
        if device.type == "cuda":
            uuid = str(getattr(torch.cuda.get_device_properties(device), "uuid", "") or "") or None
        # all_gpus: a process on any GPU of the machine counts (the whole system idle, not only this card)
        self.lister = lister or (lambda: compute_processes(None if all_gpus else uuid) if device.type == "cuda" else [])
        self.load = load or (lambda: round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None)
        self.utilization = utilization or (lambda: gpu_utilization(uuid) if device.type == "cuda" else None)

    def _background(self, p):
        return p["name"] in self.allow or p["pid"] in self.allow_pids

    def measure(self, fn):
        """fn() -> dict of results. Returns it with "clean" and the processes seen (background ones separately)."""
        for attempt in range(self.retries + 1):
            before = self.lister()
            idle = self.utilization()   # the card's utilization just before the cell, while this process is idle
            load = self.load()          # the machine's 1-minute load average just before the cell
            result = fn()
            seen = {p["pid"]: p for p in before + self.lister()}.values()
            others = [p for p in seen if not self._background(p)]
            background = [p for p in seen if self._background(p)]
            result.update(clean=not others, other_processes=others, background_processes=background,
                          utilization_before=idle, load_before=load, attempts=attempt + 1)
            if not others:
                return result
            if attempt < self.retries:
                print(f"  other compute processes on the GPU ({', '.join(p['name'] for p in others)}); "
                      f"retrying in {self.pause:.0f} s", flush=True)
                self.sleep(self.pause)
        print("  WARNING: kept with clean=false: never ran alone on the GPU", flush=True)
        return result


def read_prompts(path=PROMPTS_FILE, n=64):
    prompts = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            prompts.append(line.split("|", 1)[-1].strip())
    if len(prompts) < n:
        prompts = (prompts * (n // max(len(prompts), 1) + 1))
    return prompts[:n]


def sha256_prefix(path, n=12):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()[:n]


def find_models(model_dir, names=None):
    model_dir = Path(model_dir)
    if names:
        paths = [model_dir / f"{n}.safetensors" for n in names]
        missing = [str(p.name) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"not in the model folder: {', '.join(missing)}")
        return paths
    found = sorted(model_dir.glob("*.safetensors"))
    order = {n: i for i, n in enumerate(MODEL_ORDER)}
    return sorted(found, key=lambda p: (order.get(p.stem, len(order)), p.stem))


def evaluations(steps, sampler, guided, scheduler="uniform"):
    """Model forwards per sprite (batch rows not counted): CFG doubles the evaluations at t <= 0.75."""
    if G.uses_profile(sampler, scheduler):
        schedule, _ = G.regular_profile(steps, sampler, scheduler)
    else:
        schedule = torch.linspace(1, 0, steps + 1).tolist()
    count = 0
    for i, (t0, t1) in enumerate(zip(schedule, schedule[1:])):
        if sampler == "fireflow":
            points = ([t0] if i == 0 else []) + [(t0 + t1) / 2]
        else:
            points = [t0] + ([t1] if sampler == "heun" and i < steps - 1 else [])
        count += sum(1 if guided or t > 0.75 + 1e-5 else 2 for t in points)
    return count


def peak_gb(device):
    return round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else None


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def free(device):
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def bench_sampler(path, engine, condition, uncondition, args, device, watch, onnx_dir=None,
                  torch_backend=None, onnx_backend=None):
    """Records for one model and engine at every batch size, or [] if the engine has no file for this model."""
    torch_backend = torch_backend or G.TorchBackend
    onnx_backend = onnx_backend or G.OnnxBackend
    if engine.startswith("onnx"):
        variant = engine.split("-", 1)[1]
        onnx_file = Path(onnx_dir or "") / path.stem / f"{variant}.onnx"
        if onnx_dir is None or not onnx_file.exists():
            return []
        if variant == "bf16" and device.type != "cuda":
            return []
        backend = onnx_backend(onnx_file, device)
        condition = tuple(c.cpu() for c in condition)
        uncondition = tuple(c.cpu() for c in uncondition)
    else:
        if engine == "cuda-graph" and device.type != "cuda":
            return []
        backend = torch_backend(path, device, cuda_graph=engine == "cuda-graph")
    steps, sampler = G.resolve_sampling(backend, args.steps, args.sampler, args.scheduler)
    records = []
    for batch in args.batches:
        repeats = args.repeats if batch == 1 else args.batch_repeats

        def cell():
            stats = time_runs(lambda: G.sample(backend, condition, uncondition, steps, GUIDANCE, SEED,
                                               sampler, batch=batch, scheduler=args.scheduler),
                              device, args.warmup, repeats)
            seconds = stats["median_s"]
            return {"section": "sampler", "model": path.stem, "engine": engine, "batch": batch,
                    "steps": steps, "sampler": sampler, "scheduler": args.scheduler,
                    "evaluations": evaluations(steps, sampler, backend.guided, args.scheduler),
                    "seconds_per_batch": round(seconds, 5), "seconds_per_sprite": round(seconds / batch, 5),
                    "sprites_per_second": round(batch / seconds, 2), "stats": stats}

        record = watch.measure(cell)
        print(f"  {path.stem:<22} {engine:<10} batch {batch:>3}: {record['seconds_per_batch']:.4f} s per batch, "
              f"{record['sprites_per_second']:.1f} sprites/s{'' if record['clean'] else '  (NOT CLEAN)'}", flush=True)
        records.append(record)
    del backend
    free(device)
    return records


def bench_encoder(name, prompts, args, device, watch, encoder_class=None):
    encoder_class = encoder_class or G.TextEncoder
    reset_peak(device)
    encoder = encoder_class(name, device)
    records = []
    for batch in sorted({1, len(prompts)}):
        def cell():
            if batch == 1:   # what generate.py does for one prompt: the prompt and the empty prompt in one pass
                fn = lambda: encoder.encode(prompts[0])  # noqa: E731
            else:
                fn = lambda: encoder.encode_many(prompts[:batch])  # noqa: E731
            stats = time_runs(fn, device, args.warmup + 2, args.encoder_repeats)
            return {"section": "text_encoder", "encoder": name,
                    "dtype": "fp32" if getattr(encoder, "prism", False) else ("bf16" if device.type == "cuda" else "fp32"),
                    "batch": batch, "seconds": round(stats["median_s"], 5),
                    "prompts_per_second": round(batch / stats["median_s"], 1), "peak_gb": peak_gb(device),
                    "stats": stats}

        record = watch.measure(cell)
        print(f"  {name:<12} batch {batch:>3}: {record['seconds'] * 1000:.1f} ms, peak {record['peak_gb']} GB"
              f"{'' if record['clean'] else '  (NOT CLEAN)'}", flush=True)
        records.append(record)
    return encoder, records


def bench_chain(encoder_name, encoder, path, prompts, args, device, watch, torch_backend=None):
    torch_backend = torch_backend or G.TorchBackend
    backend = torch_backend(path, device)
    steps, sampler = G.resolve_sampling(backend, args.steps, args.sampler, args.scheduler)
    records = []
    for batch in sorted({1, len(prompts)}):
        chunk = prompts[:batch]

        def run():
            condition, uncondition = encoder.encode_many(chunk)
            x = G.sample(backend, condition, uncondition, steps, GUIDANCE, SEED, sampler, batch=batch,
                         seeds=[SEED + i for i in range(batch)], scheduler=args.scheduler)
            return G.to_images(x)

        def cell():
            run()   # first pass at this shape outside the peak window
            reset_peak(device)
            stats = time_runs(run, device, args.warmup, args.repeats if batch == 1 else args.batch_repeats)
            seconds = stats["median_s"]
            return {"section": "chain", "encoder": encoder_name, "model": path.stem, "batch": batch,
                    "steps": steps, "sampler": sampler, "scheduler": args.scheduler,
                    "evaluations": evaluations(steps, sampler, backend.guided, args.scheduler),
                    "seconds_per_batch": round(seconds, 5),
                    "sprites_per_second": round(batch / seconds, 2), "peak_gb": peak_gb(device), "stats": stats}

        record = watch.measure(cell)
        print(f"  {encoder_name:<12} {path.stem:<18} batch {batch:>3}: {record['seconds_per_batch']:.3f} s, "
              f"{record['sprites_per_second']:.1f} sprites/s, peak {record['peak_gb']} GB"
              f"{'' if record['clean'] else '  (NOT CLEAN)'}", flush=True)
        records.append(record)
    del backend
    free(device)
    return records


def version(*packages):
    for package in packages:
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return None


def environment(device):
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "onnxruntime": version("onnxruntime-gpu", "onnxruntime"), "transformers": version("transformers"),
           "device": device.type}
    try:
        import onnxruntime
        env["onnxruntime_providers"] = onnxruntime.get_available_providers()
    except Exception:  # noqa: BLE001
        env["onnxruntime_providers"] = []
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 1e9, 1),
                   compute_capability=f"{props.major}.{props.minor}")
        try:
            env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=30).stdout.split()[0]
        except Exception:  # noqa: BLE001
            env["driver"] = None
    else:
        env["cpu"] = platform.processor() or platform.machine()
    return env


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model_dir", help="folder with the .safetensors models (e.g. pytorch/d62-1224)")
    p.add_argument("--onnx-dir", help="folder with <model>/<variant>.onnx (e.g. onnx/d62-1224); no ONNX cells without it")
    p.add_argument("--models", nargs="+", help="model names (file stems); default every .safetensors in model_dir")
    p.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=SECTIONS)
    p.add_argument("--engines", nargs="+", default=list(ENGINES), choices=ENGINES)
    p.add_argument("--batches", nargs="+", type=int, default=[1, 16, 64])
    p.add_argument("--encoders", nargs="+", default=list(ENCODERS), help="--text-encoder names for the encoder and chain sections")
    G.add_sampling_options(p)
    p.add_argument("--sampler-encoder", default="t5gemma", help="encoder for the sampler section's prompt (not timed)")
    p.add_argument("--chain-models", nargs="+", default=list(CHAIN_MODELS))
    p.add_argument("--chain-batch", type=int, default=64, help="largest batch (distinct prompts) in encoder and chain cells")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5, help="timed runs at batch 1")
    p.add_argument("--batch-repeats", type=int, default=3, help="timed runs at larger batches")
    p.add_argument("--encoder-repeats", type=int, default=20)
    p.add_argument("--retries", type=int, default=2, help="re-runs of a cell that saw another compute process")
    p.add_argument("--pause", type=float, default=30.0, help="seconds to wait before such a re-run")
    p.add_argument("--allow-process", action="append", default=[],
                   help="process name to record but not count against a clean cell (repeatable)")
    p.add_argument("--allow-pid", action="append", type=int, default=[],
                   help="process id to record but not count, e.g. an idle shared service (repeatable)")
    p.add_argument("--all-gpus", action="store_true",
                   help="count compute processes on every GPU of the machine, not only the measured one")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="timings.json")
    args = p.parse_args(argv)
    if args.steps is not None and args.steps < 1:
        p.error("--steps must be positive")
    if not {"sampler", "chain"}.intersection(args.sections) and (args.steps or args.sampler or args.scheduler != "uniform"):
        p.error("sampling options need a sampler or chain section")
    if G.uses_profile(args.sampler, args.scheduler):
        try:
            G.regular_profile(args.steps, args.sampler, args.scheduler)
        except ValueError as e:
            p.error(str(e))
        if "sampler" in args.sections and (args.engines != ["torch"] or args.sampler_encoder != "prism-60m"):
            p.error("BNS and fitted need --engines torch --sampler-encoder prism-60m")
        if "chain" in args.sections and args.encoders != ["prism-60m"]:
            p.error("BNS and fitted need --encoders prism-60m for the chain section")
    return args


def run(args, torch_backend=None, onnx_backend=None, encoder_class=None, watch=None):
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    import solstice_hub   # released folders are downloaded when they are not here
    names = args.models or ["*"]
    args.model_dir = solstice_hub.folder(args.model_dir, [f"{n}.safetensors" for n in names])
    if args.onnx_dir:
        args.onnx_dir = solstice_hub.folder(args.onnx_dir, [f"{n}/{v}.onnx" for n in names for v in ("fp32", "bf16")])
    models = find_models(args.model_dir, args.models)
    chain_paths = [p for p in models if p.stem in args.chain_models] if "chain" in args.sections else []
    if G.uses_profile(args.sampler, args.scheduler):
        if "chain" in args.sections and not chain_paths:
            raise ValueError("BNS and fitted need --chain-models teacher and the Regular model")
        for path in models if "sampler" in args.sections else chain_paths:
            G.validate_sampling(path, args.steps, args.sampler, args.scheduler, GUIDANCE, "prism-60m")
    watch = watch or Watch(device, args.allow_process, args.retries, args.pause, allow_pids=args.allow_pid,
                           all_gpus=args.all_gpus)
    encoder_class = encoder_class or G.TextEncoder
    prompts = read_prompts(n=args.chain_batch)
    out = {"schema": SCHEMA, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "environment": environment(device),
           "settings": {"seed": SEED, "guidance": GUIDANCE, "prompt": PROMPT, "batches": args.batches,
                        "warmup": args.warmup, "repeats": args.repeats, "batch_repeats": args.batch_repeats,
                        "encoder_repeats": args.encoder_repeats, "sampler_encoder": args.sampler_encoder,
                        "chain_prompts": f"{PROMPTS_FILE.parent.name}/{PROMPTS_FILE.name}, first {len(prompts)}",
                        "allowed_background": sorted(args.allow_process) + sorted(args.allow_pid),
                        "all_gpus_watched": args.all_gpus,
                        "method": "generate.sample(); warm-up runs, then the median of timed runs, GPU synchronised; "
                                  "PyTorch in bf16 autocast; ONNX through generate.OnnxBackend"},
           "models": {p.stem: {"sha256": sha256_prefix(p)} for p in models},
           "background_at_start": watch.lister(),
           "records": []}
    records = out["records"]

    def save():
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")

    if "sampler" in args.sections:
        print(f"sampler: {len(models)} models, engines {' '.join(args.engines)}, batches {args.batches}", flush=True)
        encoder = encoder_class(args.sampler_encoder, device)
        condition, uncondition = encoder.encode(PROMPT)
        del encoder
        free(device)
        for path in models:
            for engine in args.engines:
                records += bench_sampler(path, engine, condition, uncondition, args, device, watch, args.onnx_dir,
                                         torch_backend, onnx_backend)
                save()
    if "text_encoder" in args.sections or "chain" in args.sections:
        for name in args.encoders:
            print(f"text encoder {name}", flush=True)
            if "text_encoder" in args.sections:
                encoder, recs = bench_encoder(name, prompts, args, device, watch, encoder_class)
                records += recs
            else:
                encoder = encoder_class(name, device)
            for path in chain_paths:
                records += bench_chain(name, encoder, path, prompts, args, device, watch, torch_backend)
            del encoder
            free(device)
            save()
    out["clean"] = all(r["clean"] for r in records)
    save()
    print(f"wrote {args.out}: {len(records)} cells, {'all clean' if out['clean'] else 'SOME NOT CLEAN'}")
    return out


def main(argv=None):
    try:
        run(parse_args(argv))
    except ValueError as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    sys.exit(main())
