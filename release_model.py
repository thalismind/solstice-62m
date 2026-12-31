"""Release files from a train_model.py run: the Regular model (teacher) from one or more EMA saves, and bf16 and
weight-only fp8 copies.

    # the teacher: one EMA save, or the mean of several from the same run (all inside the decay)
    python release_model.py teacher runs/my-model/ema_268000.safetensors --release my-1224 \\
        --out pytorch/my-1224/teacher.safetensors
    python release_model.py teacher runs/my-model/ema_{262000,268000,274000}.safetensors --min-step 228000 \\
        --release my-1224 --out pytorch/my-1224/teacher.safetensors

    # bf16 copies of every released file (same names, in a bf16/ folder)
    python release_model.py bf16 pytorch/my-1224/*.safetensors --out pytorch/my-1224/bf16

    # weight-only fp8 copies (same names, in an fp8/ folder; give the fp32 files)
    python release_model.py fp8 pytorch/my-1224/*.safetensors --out pytorch/my-1224/fp8

Then distil the teacher (distill.py chain --teacher pytorch/my-1224/teacher.safetensors --release my-1224 ...), copy
the chain's models/*.safetensors next to the teacher, and export each file with export_onnx.py: the release layout
is pytorch/<release>/{teacher,guidance-40-step,student-N-step}.safetensors, pytorch/<release>/bf16/ and
onnx/<release>/<model>/{fp32,bf16,bf16w,int8_dynamic}.onnx.

teacher. The inputs are ema_<step>.safetensors (or ema2_<step>.safetensors) files written by train_model.py. They
must be Regular models of one run (same `run` and `config` metadata) with the same tensors, shapes and dtypes;
--min-step refuses a file saved before that step (give the run's decay start: never average files from before
it). Floats are averaged in float64 (equal weights, or --weights) and stored in the inputs' dtype; a non-float
tensor must be equal in every file. The output keeps the first file's metadata with `checkpoint` set to --release,
`averaged_steps` (the source steps), `step` (the middle source step) and `note`.

bf16. Linear and Conv2d weights and biases are cast to bfloat16; norm weights, gates and embeddings stay fp32, which
is what PyTorch's bf16 autocast does with the fp32 file, so on CUDA generate.py draws the same sprites. The metadata
is copied with dtype=bf16 added.

fp8. Weight-only fp8, half the size of the bf16 file: every Linear and Conv2d weight is stored as float8_e4m3fn with one
bfloat16 scale per output row (`<module>.weight_scale`, [out, 1] or [out, 1, 1, 1]; weight = weight.float() * scale),
except the input and output convolutions (stem_conv, out_conv: under 15k weights), which stay bf16 with the biases;
norm weights, gates and embeddings stay fp32, as in the bf16 file. The metadata is copied with dtype=fp8,
weight_dtype=fp8_e4m3fn_rowscale and weight_layout added and "(fp8)" on modelspec.title. generate.py dequantises the
weights to fp32 at load (PyTorch 2.1 or newer, any device), so the model in use is the same size as from the bf16
file. Quantise from the fp32 files: the scales come from the full-precision weights.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import solstice_metadata as SM
from model import SolsticeGenerator

ROOT = Path(__file__).absolute().parent


class Refused(ValueError):
    pass


def read(path):
    """(metadata, state dict) of a .safetensors file."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {}), {k: f.get_tensor(k) for k in f.keys()}


def average(states, weights=None):
    """The (weighted) mean of state dicts with the same keys, shapes and dtypes; non-float tensors must be equal."""
    keys = list(states[0])
    for i, sd in enumerate(states[1:], 1):
        if set(sd) != set(keys):
            raise Refused(f"file {i}: tensors differ from file 0 (extra {sorted(set(sd) - set(keys))[:5]}, "
                          f"missing {sorted(set(keys) - set(sd))[:5]})")
        for k in keys:
            if sd[k].shape != states[0][k].shape or sd[k].dtype != states[0][k].dtype:
                raise Refused(f"file {i}: {k} is {tuple(sd[k].shape)} {sd[k].dtype}, file 0 has "
                              f"{tuple(states[0][k].shape)} {states[0][k].dtype}")
    ws = weights or [1.0 / len(states)] * len(states)
    out = {}
    for k in keys:
        t0 = states[0][k]
        if t0.is_floating_point():
            acc = torch.zeros(t0.shape, dtype=torch.float64)
            for sd, w in zip(states, ws):
                acc += w * sd[k].to(torch.float64)
            out[k] = acc.to(t0.dtype).contiguous()
        else:
            if any(not torch.equal(sd[k], t0) for sd in states[1:]):
                raise Refused(f"non-float tensor {k} differs between the files")
            out[k] = t0.clone().contiguous()
    return out


def teacher(a):
    paths = [Path(p) for p in a.files]
    if len(set(map(str, paths))) != len(paths):
        raise Refused("the same file is listed twice")
    out = Path(a.out)
    if out.exists() and not a.force:
        raise Refused(f"{out} exists (use --force)")
    metas, states = zip(*(read(p) for p in paths))
    for p, m in zip(paths, metas):
        if m.get("model_kind") != "teacher" or m.get("guidance_distilled") == "true":
            raise Refused(f"{p.name} is not a Regular model (model_kind {m.get('model_kind')!r})")
        if "step" not in m:
            raise Refused(f"{p.name} has no step in its metadata")
    for key in ("run", "config", "size", "pred", "self_cond"):
        vals = {m.get(key) for m in metas}
        if len(vals) > 1:
            raise Refused(f"the files differ in {key}: {sorted(map(str, vals))} (average saves of one run only)")
    steps = [int(m["step"]) for m in metas]
    low = [f"{p.name} ({s})" for p, s in zip(paths, steps) if s < a.min_step]
    if low:
        raise Refused(f"below --min-step {a.min_step}: {', '.join(low)}")
    weights = None
    if a.weights:
        weights = [float(x) for x in a.weights.split(",")]
        if len(weights) != len(paths) or min(weights) <= 0:
            raise Refused("--weights needs one positive weight per file")
        weights = [w / sum(weights) for w in weights]
    sd = states[0] if len(states) == 1 else average(list(states), weights)
    order = sorted(steps)
    meta = dict(metas[0])
    run = meta.get("run", "")
    note = a.note or (f"EMA weights at step {steps[0]} of run {run}" if len(steps) == 1 else
                      f"{'weighted mean' if weights else 'mean'} of the EMA weights at steps "
                      f"{', '.join(map(str, order))} of run {run}" + (f" (weights {a.weights})" if weights else "")
                      + "; step is the middle one")
    meta.update({"checkpoint": a.release, "step": str(order[(len(order) - 1) // 2]),
                 "averaged_steps": ",".join(map(str, order)), "note": note, "weights": "ema"})
    native = {k: meta[k] for k in SM.CKPT_NATIVE if k in meta}
    out.parent.mkdir(parents=True, exist_ok=True)
    SM.save_safetensors(sd, out, SM.checkpoint_metadata(native, release=a.release))
    print(f"{out}: {len(sd)} tensors, {note}")
    return out


def load_config(name, override=""):
    path = Path(override or name)
    if not path.is_file():
        path = ROOT / (override or name)
    if not path.is_file():
        raise Refused(f"model config {override or name!r} not found: give --config")
    return json.loads(path.read_text())


def bf16_names(config, guided):
    """The Linear and Conv2d parameter names of the model in `config`."""
    m = SolsticeGenerator(**dict(config["constructor"], guidance=guided))
    return {f"{n}.{p}" for n, mod in m.named_modules() if type(mod) in (torch.nn.Linear, torch.nn.Conv2d)
            for p, _ in mod.named_parameters(recurse=False)}


def bf16(a):
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for src in map(Path, a.files):
        dst = out_dir / src.name
        if dst.resolve() == src.resolve():
            raise Refused(f"{src}: --out is the input's own folder")
        if dst.exists() and not a.force:
            raise Refused(f"{dst} exists (use --force)")
        meta, state = read(src)
        if meta.get("dtype") == "bf16":
            raise Refused(f"{src} is already bf16")
        cast = bf16_names(load_config(meta.get("config", ""), a.config), meta.get("guidance_distilled") == "true")
        missing = sorted(cast - set(state))
        if missing:
            raise Refused(f"{src.name}: the config's Linear/Conv2d tensors are not all in the file, e.g. {missing[:3]}")
        out = {k: (v.to(torch.bfloat16).contiguous() if k in cast and v.is_floating_point() else v.contiguous())
               for k, v in state.items()}
        meta["dtype"] = "bf16"
        meta["dtype_fp32_kept"] = "norm weights, gates and embeddings, which bf16 autocast runs in fp32"
        SM.save_safetensors(out, dst, meta)
        kept = sum(1 for v in out.values() if v.dtype == torch.float32)
        print(f"{dst}: {len(out) - kept} tensors bf16, {kept} kept fp32")
        done.append(dst)
    return done


FP8_KEPT = ("stem_conv", "out_conv")   # the input and output convolutions: tiny, and every pixel passes through them


def fp8_names(config, guided):
    """{tensor name: "fp8" | "bf16"} for the Linear and Conv2d parameters of the model in `config`."""
    m = SolsticeGenerator(**dict(config["constructor"], guidance=guided))
    out = {}
    for n, mod in m.named_modules():
        if type(mod) in (torch.nn.Linear, torch.nn.Conv2d):
            for p, _ in mod.named_parameters(recurse=False):
                out[f"{n}.{p}"] = "fp8" if p == "weight" and n not in FP8_KEPT else "bf16"
    return out


def fp8_state(state, kinds):
    """The weight-only fp8 state dict: kinds[name] "fp8" -> float8_e4m3fn + <name>_scale, "bf16" -> bfloat16, every
    other tensor unchanged."""
    from generate import _fp8_rows
    out = {}
    for k, v in state.items():
        kind = kinds.get(k) if v.is_floating_point() else None
        if kind == "fp8":
            out[k], out[f"{k}_scale"] = (t.contiguous() for t in _fp8_rows(v))
        elif kind == "bf16":
            out[k] = v.to(torch.bfloat16).contiguous()
        else:
            out[k] = v.contiguous()
    return out


def fp8(a):
    from generate import FP8_WEIGHTS, need_float8
    need_float8()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for src in map(Path, a.files):
        dst = out_dir / src.name
        if dst.resolve() == src.resolve():
            raise Refused(f"{src}: --out is the input's own folder")
        if dst.exists() and not a.force:
            raise Refused(f"{dst} exists (use --force)")
        meta, state = read(src)
        if meta.get("weight_dtype"):
            raise Refused(f"{src} is already {meta['weight_dtype']}")
        if meta.get("dtype") == "bf16" and not a.from_bf16:
            raise Refused(f"{src} is a bf16 file: quantise the fp32 file (or pass --from-bf16)")
        kinds = fp8_names(load_config(meta.get("config", ""), a.config), meta.get("guidance_distilled") == "true")
        missing = sorted(set(kinds) - set(state))
        if missing:
            raise Refused(f"{src.name}: the config's Linear/Conv2d tensors are not all in the file, e.g. {missing[:3]}")
        out = fp8_state(state, kinds)
        meta["dtype"] = "fp8"
        meta["weight_dtype"] = FP8_WEIGHTS
        meta["weight_layout"] = ("<module>.weight float8_e4m3fn and <module>.weight_scale bfloat16 [out, 1, ...] for "
                                 "Linear and Conv2d weights, weight = weight.float() * weight_scale; "
                                 f"{', '.join(FP8_KEPT)} and biases bfloat16; norm weights, gates and embeddings float32")
        meta.pop("dtype_fp32_kept", None)
        title = meta.get("modelspec.title")
        if title and "(fp8)" not in title:
            meta["modelspec.title"] = f"{title} (fp8)"
        desc = meta.get("modelspec.description")
        if desc and "fp8" not in desc:
            meta["modelspec.description"] = (f"{desc} Weight-only fp8 (float8_e4m3fn, one scale per output row), "
                                             "dequantised at load.")
        SM.save_safetensors(out, dst, meta)
        n8 = sum(1 for v in out.values() if v.dtype == torch.float8_e4m3fn)
        print(f"{dst}: {n8} weights fp8, {len(out) - 2 * n8} other tensors, {dst.stat().st_size / 2**20:.1f} MiB")
        done.append(dst)
    return done


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teacher", help="the Regular model from one EMA save or the mean of several")
    t.add_argument("files", nargs="+", help="ema_<step>.safetensors files of one train_model.py run")
    t.add_argument("--release", required=True, help="the release name written to the `checkpoint` metadata, e.g. d62-1224")
    t.add_argument("--out", required=True, help="e.g. pytorch/<release>/teacher.safetensors")
    t.add_argument("--min-step", type=int, default=0, help="refuse files saved before this step (the run's decay start)")
    t.add_argument("--weights", default="", help="comma weights in file order (normalised); default equal")
    t.add_argument("--note", default="", help="the `note` metadata (default: which steps of which run)")
    t.add_argument("--force", action="store_true", help="overwrite --out")
    b = sub.add_parser("bf16", help="bf16 copies (Linear and Conv2d weights) of released .safetensors files")
    b.add_argument("files", nargs="+")
    b.add_argument("--out", required=True, help="folder, e.g. pytorch/<release>/bf16")
    b.add_argument("--config", default="", help="model config, when a file's metadata names none")
    b.add_argument("--force", action="store_true")
    f = sub.add_parser("fp8", help="weight-only fp8 copies (Linear and Conv2d weights) of released fp32 .safetensors files")
    f.add_argument("files", nargs="+")
    f.add_argument("--out", required=True, help="folder, e.g. pytorch/<release>/fp8")
    f.add_argument("--config", default="", help="model config, when a file's metadata names none")
    f.add_argument("--from-bf16", action="store_true", help="accept bf16 inputs (scales from the rounded weights)")
    f.add_argument("--force", action="store_true")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return {"teacher": teacher, "bf16": bf16, "fp8": fp8}[a.cmd](a)
    except Refused as e:
        print(f"release_model {a.cmd}: refused: {e}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
