"""Export a Solstice model (Regular, Guidance or Turbo) to ONNX, and check the files against PyTorch.

    python export_onnx.py pytorch/d62-1224/student-20-step.safetensors             # -> onnx/d62-1224/student-20-step/
    python export_onnx.py runs/my-distill/models/student-5-step.safetensors --out onnx/my-model/student-5-step
    python export_onnx.py MODEL.safetensors --dry-run                               # what would be written, and how long
    python export_onnx.py MODEL.safetensors --skip-sampling                         # files and the one-forward check only
    python generate.py onnx/my-model/student-5-step/fp32.onnx --prompt "red potion bottle" --output potion.png

One model forward per file, opset 18, dynamic batch:
    inputs  x [B, 4, 32, 32] f32, t [B] f32, pool [B, D] f32, tokens [B, L, D] f32, mask [B, L] bool,
            and w [B] f32 (Guidance and Turbo models: the guidance scale)
            or  sc [B, 4, 32, 32] f32 (a self-conditioning Regular model: the previous clean-sprite estimate, zeros first)
    output  v [B, 4, 32, 32] f32, the velocity
A model trained at another size (train_model.py --size 64) has that size in place of 32.
The sampling loop and the text encoder stay outside, as in generate.py. A Regular model's file gives the plain
conditional velocity; guidance is two calls per step for t <= 0.75 (the prompt and the empty prompt).

Files written to --out (default onnx/<release>/<model>, the layout generate.py reads the step count from):
    fp32.onnx           the export (CPU and CUDA)
    bf16.onnx           every float tensor and op in bfloat16 except the ops ONNX or the CUDA provider cannot run in it;
                        f32 only at the inputs and the output (CUDA only)
    bf16w.onnx          bfloat16 weights, each cast to f32 at load: f32 compute, half the file (CPU and CUDA)
    int8_dynamic.onnx   the linear layers' weights as int8, activations quantised at run time (CPU)
    report.json         versions, sizes, the checks below, peak memory; sheets/*.png the side-by-side sheets

Checks, against PyTorch fp32 from the same weights:
    one forward   max and mean |difference| of the output on fixed synthetic inputs, per file and provider (the
                  reference runs on the CPU, so the CPU rows are the like-for-like ones)
    sampled       the full sampler on fixed prompts and noise, per file: mean RGB difference (0-255) over pixels both
                  draw, the share of pixels off by more than 8 levels, and the share of alpha flips
The sampled check needs text conditioning: the prompts are encoded with the text encoder (T5Gemma-2b, loaded once,
then freed), or read from --cache when a text cache holds them.

A LoRA cannot be applied to an ONNX file later: merge it at export with --lora.

Needs, beyond generate.py's packages: onnx, onnxscript, onnxruntime (or onnxruntime-gpu for the bf16 file and the
faster check) and ml_dtypes. Tested with torch 2.15, onnx 1.23.2, onnxscript 0.7.2, onnxruntime-gpu 1.32.0,
ml_dtypes 0.7.0. One export at a time: see docs/fine-tuning.md for time and memory.
"""
import argparse
import gc
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import distill as DS
import solstice_data as D
import solstice_metadata as SM
import solstice_textcache as TC
import train_model as TM

ROOT = Path(__file__).absolute().parent
VARIANTS = ("fp32", "bf16", "bf16w", "int8_dynamic")
NAMES_ALL = ["x", "t", "pool", "tokens", "mask", "w"]
# computed in f32 inside bf16.onnx: ONNX opset 18 has no bfloat16 for Conv, Sin, Cos, InstanceNormalization and Resize;
# the norm and softmax ops stay f32 as PyTorch autocast keeps them; the CUDA provider has no bfloat16 Clip
FP32_OPS = {"Conv", "Sin", "Cos", "InstanceNormalization", "Resize", "Pow", "ReduceMean", "Sqrt", "Reciprocal", "Softmax", "Clip"}
SIZE_SHARE = {"fp32": 1.0, "bf16": 0.52, "bf16w": 0.52, "int8_dynamic": 0.29}      # of 4 bytes per parameter, measured on d62


# --- the exported modules -------------------------------------------------------------------------------
class Wrap(torch.nn.Module):
    """A Guidance or Turbo model: w is an input."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, pool, tokens, mask, w):
        return self.model(x, t, pool, tokens, mask, w)


class WrapBase(torch.nn.Module):
    """A Regular model: no w input; guidance is two calls at run time."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, pool, tokens, mask):
        return self.model(x, t, pool, tokens, mask)


class WrapBaseSC(torch.nn.Module):
    """A self-conditioning Regular model: the previous x0 estimate is the extra input sc."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, pool, tokens, mask, sc):
        return self.model(x, t, pool, tokens, mask, sc=sc)


def input_names(guided, selfc=False):
    return NAMES_ALL if guided else NAMES_ALL[:5] + (["sc"] if selfc else [])


def forward(model, args, selfc=False):
    """One forward from the export's input tuple (sc goes in by keyword: the 6th positional is w)."""
    return model(*args[:5], sc=args[5]) if selfc else model(*args)


def example(ctor, n=2, seed=0, guided=True, selfc=False, size=32):
    """Fixed synthetic inputs (CPU tensors): mid-trajectory x, text states at the encoder's scale with prompts of
    different lengths. Used to trace the export and for the one-forward check."""
    g = torch.Generator().manual_seed(seed)
    L, Dm = ctor["text_tokens"], ctor["text_dim"]
    x0 = torch.randn((n, 4, size, size), generator=g).clamp(-1, 1)
    t = torch.linspace(0.1, 1.0, n)
    x = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * torch.randn(x0.shape, generator=g)
    length = torch.randint(3, L + 1, (n,), generator=g)
    mask = torch.arange(L)[None] < length[:, None]
    tok = 0.11 * torch.randn((n, L, Dm), generator=g) * mask[..., None]
    pool = tok.sum(1) / length[:, None]
    out = (x, t, pool, tok, mask, torch.full((n,), 4.0))
    if selfc:
        return out[:5] + ((x0 + 0.1 * torch.randn(x0.shape, generator=g)).clamp(-1, 1),)
    return out if guided else out[:5]


# --- export and conversions -----------------------------------------------------------------------------
def export_fp32(model, ctor, path, guided, selfc):
    wrap = (Wrap(model) if guided else WrapBaseSC(model) if selfc else WrapBase(model)).cpu().float().eval()
    args = example(ctor, 2, guided=guided, selfc=selfc, size=model.size)
    names = input_names(guided, selfc)
    b = torch.export.Dim("batch", min=1, max=1024)
    how = "dynamo"
    try:
        torch.onnx.export(wrap, args, str(path), input_names=names, output_names=["v"], opset_version=18, dynamo=True,
                          dynamic_shapes={k: {0: b} for k in names}, external_data=False)
    except Exception as e:      # the TorchScript exporter as a second try; recorded in the report
        how = f"torchscript (dynamo failed: {type(e).__name__}: {str(e)[:200]})"
        torch.onnx.export(wrap, args, str(path), input_names=names, output_names=["v"], opset_version=18, dynamo=False,
                          dynamic_axes={k: {0: "batch"} for k in names + ["v"]})
    # the exporter records each node's Python stack trace (source paths of this machine); remove it before the other
    # files are made from this one. Module names, which ONNX LoRA loaders match on, stay.
    SM.strip_onnx(path)
    return how


def _bf16_tensor(t):
    import ml_dtypes
    import onnx
    from onnx import numpy_helper
    a = numpy_helper.to_array(t).astype(ml_dtypes.bfloat16)
    out = onnx.TensorProto()
    out.name, out.data_type = t.name, onnx.TensorProto.BFLOAT16
    out.dims.extend(a.shape)
    out.raw_data = a.tobytes()
    return out


def to_bf16w(src, dst, min_size=64):
    """bfloat16 weights, f32 compute: every float initializer is stored as bfloat16 and cast back to f32."""
    import onnx
    from onnx import TensorProto as TP, helper
    m = onnx.load(str(src))
    g = m.graph
    casts = []
    for i, t in enumerate(list(g.initializer)):
        if t.data_type == TP.FLOAT and int(np.prod(t.dims)) >= min_size:
            name = t.name
            nt = _bf16_tensor(t)
            nt.name = name + "__bf16"
            g.initializer[i].CopyFrom(nt)
            casts.append(helper.make_node("Cast", [nt.name], [name], to=TP.FLOAT, name=f"bf16w_cast_{len(casts)}"))
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(m, str(dst))
    return len(casts)


def to_bf16(src, dst, fp32_ops=FP32_OPS):
    """Mixed precision: float tensors are bfloat16 except around the ops in `fp32_ops`, which compute in f32.
    Weights are stored as bfloat16; the graph inputs and the output stay f32. Returns the casts inserted."""
    import onnx
    from onnx import TensorProto as TP, helper
    m = onnx.load(str(src))
    g = m.graph
    is_float = {v.name for v in list(g.input) + list(g.value_info) + list(g.output) if v.type.tensor_type.elem_type == TP.FLOAT}
    is_float |= {t.name for t in g.initializer if t.data_type == TP.FLOAT}
    for node in g.node:      # Constant outputs may lack value_info
        if node.op_type == "Constant":
            for a in node.attribute:
                if (a.type == onnx.AttributeProto.TENSOR and a.t.data_type == TP.FLOAT) or a.name in ("value_float", "value_floats"):
                    is_float.add(node.output[0])
    canon = {i.name: "f32" for i in g.input if i.name in is_float}          # canonical precision per float tensor
    for i, t in enumerate(list(g.initializer)):
        if t.data_type == TP.FLOAT:
            g.initializer[i].CopyFrom(_bf16_tensor(t))
            canon[t.name] = "bf16"
    for node in g.node:
        for o in node.output:
            if o in is_float:
                canon[o] = "f32" if node.op_type in fp32_ops else "bf16"
    alias, new_nodes = {}, []

    def as_(name, want):
        if canon[name] == want:
            return name
        if (name, want) not in alias:
            alias[(name, want)] = f"{name}__{want}"
            new_nodes.append(helper.make_node("Cast", [name], [alias[(name, want)]], to=TP.FLOAT if want == "f32" else TP.BFLOAT16,
                                              name=f"mix_cast_{len(alias)}"))
        return alias[(name, want)]
    for node in g.node:
        want = "f32" if node.op_type in fp32_ops else "bf16"
        for i, n in enumerate(node.input):
            if n in canon:
                node.input[i] = as_(n, want)
        if want == "bf16":
            for a in list(node.attribute):
                if a.type == onnx.AttributeProto.TENSOR and a.t.data_type == TP.FLOAT:
                    a.t.CopyFrom(_bf16_tensor(a.t))
                elif node.op_type == "Cast" and a.name == "to" and a.i == TP.FLOAT:
                    a.i = TP.BFLOAT16
                elif node.op_type == "Constant" and a.name in ("value_float", "value_floats"):
                    vals = np.array([a.f] if a.name == "value_float" else list(a.floats), np.float32)
                    t = onnx.numpy_helper.from_array(vals.reshape(() if a.name == "value_float" else (-1,)))
                    node.attribute.remove(a)
                    node.attribute.append(helper.make_attribute("value", _bf16_tensor(t)))
        new_nodes.append(node)
    for o in g.output:
        if canon.get(o.name) == "bf16":       # the producer writes NAME__bf16, a final cast restores NAME in f32
            for node in new_nodes:
                for seq in (node.input, node.output):
                    for i, n in enumerate(seq):
                        if n == o.name:
                            seq[i] = o.name + "__bf16"
            new_nodes.append(helper.make_node("Cast", [o.name + "__bf16"], [o.name], to=TP.FLOAT, name=f"out_cast_{o.name}"))
    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    onnx.save(m, str(dst))
    return len(alias)


def to_int8_dynamic(fp32, dst, report):
    """The linear layers (MatMul / Gemm with a constant weight) with int8 weights; activations are quantised at run
    time. Made from ONNX Runtime's pre-processed graph when that step works."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = Path(dst).with_name("fp32_pre.onnx")
    before = set(Path.cwd().glob("*.data"))
    try:
        quant_pre_process(str(fp32), str(pre))
        report["int8_pre_process"] = "ok (symbolic shape inference + ORT optimisation)"
    except Exception as e:
        try:
            quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
            report["int8_pre_process"] = f"ok without symbolic shape inference (it failed: {str(e)[:120]})"
        except Exception as e2:
            report["int8_pre_process"] = f"failed, quantising the raw export: {str(e2)[:300]}"
            pre = Path(fp32)
    try:
        quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                         extra_options={"MatMulConstBOnly": True})
    finally:
        if pre != Path(fp32):
            pre.unlink(missing_ok=True)
        # the pre-processing step leaves scratch files in the working folder: <uuid>.data and a shape-inference copy
        for junk in set(Path.cwd().glob("*.data")) - before:
            if len(junk.stem) == 36 and junk.stem.count("-") == 4:
                junk.unlink(missing_ok=True)
        Path("sym_shape_infer_temp.onnx").unlink(missing_ok=True)


# --- ONNX Runtime ---------------------------------------------------------------------------------------
def cuda_ep_available():
    import onnxruntime as ort
    return torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers()


def preload_cuda():
    """onnxruntime-gpu can use the CUDA libraries torch ships, plus curand (not in torch's wheels)."""
    import ctypes
    import glob
    import site
    import onnxruntime as ort
    for sp in site.getsitepackages():
        for f in glob.glob(sp + "/nvidia/**/libcurand.so.*", recursive=True):
            try:
                ctypes.CDLL(f)
            except OSError:
                pass
    if torch.cuda.is_available():
        torch.zeros(1).cuda()
    try:
        ort.preload_dlls()
    except Exception:
        pass


def session(path, provider="cpu", threads=0, strict=False, gpu_mem_gb=16):
    import onnxruntime as ort
    path = path if isinstance(path, bytes) else str(path)
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    so.log_severity_level = 3
    if provider == "cpu":
        so.enable_cpu_mem_arena = False
        return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    preload_cuda()
    if strict:
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    opts = {"device_id": 0, "gpu_mem_limit": int(gpu_mem_gb * 2**30), "arena_extend_strategy": "kSameAsRequested"}
    s = ort.InferenceSession(path, so, providers=[("CUDAExecutionProvider", opts)] + ([] if strict else ["CPUExecutionProvider"]))
    if "CUDAExecutionProvider" not in s.get_providers():
        raise RuntimeError("the CUDA execution provider failed to load (check the CUDA and cuDNN libraries onnxruntime-gpu needs)")
    return s


def bf16_kernel_probe(path, providers=("cpu", "cuda")):
    """Which op types of the bfloat16 graph have no kernel: one single-node model per (op type, input types), session
    creation only. -> {"<provider>_missing": op types, "<provider>_errors": the first error text each}"""
    import onnx
    from onnx import TensorProto as TP, helper
    m = onnx.load(str(path))
    try:
        m = onnx.shape_inference.infer_shapes(m)
    except Exception as e:
        return {"error": f"shape inference failed: {str(e)[:300]}"}
    g = m.graph
    types = {v.name: v.type for v in list(g.input) + list(g.value_info) + list(g.output)}
    inits = {t.name: t for t in g.initializer}
    seen, cases = set(), []
    for node in g.node:
        ins = [i for i in node.input if i]
        ty = tuple(inits[i].data_type if i in inits else (types[i].tensor_type.elem_type if i in types else -1) for i in ins)
        outs_ty = tuple(types[o].tensor_type.elem_type if o in types else -1 for o in node.output if o)
        if TP.BFLOAT16 not in ty + outs_ty or (node.op_type, ty) in seen or -1 in ty + outs_ty:
            continue
        seen.add((node.op_type, ty))
        gi = [helper.make_value_info(i, types[i]) for i in ins if i not in inits]
        go = [helper.make_value_info(o, types[o]) for o in node.output if o]
        sub = helper.make_model(helper.make_graph([node], "probe", gi, go, [inits[i] for i in ins if i in inits]),
                                opset_imports=list(m.opset_import))
        sub.ir_version = m.ir_version
        cases.append((node.op_type, sub.SerializeToString()))
    out = {"op_types_with_bf16": sorted({c[0] for c in cases})}
    for prov in providers:
        bad, first = set(), {}
        for op, blob in cases:
            try:
                session(blob, prov, strict=(prov == "cuda"))
            except Exception as e:
                bad.add(op)
                first.setdefault(op, str(e).replace("\n", " ")[:220])
        out[f"{prov}_missing"] = sorted(bad)
        out[f"{prov}_errors"] = first
    return out


# --- running the variants ---------------------------------------------------------------------------------
def guided_vel(call, cond, uncond, w, guided, selfc=False):
    """vel(x, t) from call(x, tt, tok, mask, pool, sc) -> v. A Guidance / Turbo model takes w as an input (inside
    `call`); a Regular model gets classifier-free guidance: a second, unconditional call for t <= 0.75, and with
    self-conditioning both calls get the previous evaluation's x0 estimate (zeros at the first)."""
    sc = [None]

    def vel(x, t):
        tt = torch.full((len(x),), t, device=x.device)
        s = (torch.zeros_like(x) if sc[0] is None else sc[0]) if selfc else None
        vc = call(x, tt, *cond, s)
        if guided or w == 1.0 or t > DS.INTERVAL + 1e-5:
            v = vc
        else:
            vu = call(x, tt, *uncond, s)
            v = vu + w * (vc - vu)
        if selfc:
            sc[0] = (x - t * v).clamp(-1, 1)
        return v
    return vel


def torch_call(model, w, autocast, guided):
    def call(x, tt, tok, mask, pool, sc=None):
        extra = (torch.full((len(x),), float(w), device=x.device),) if guided else ()
        kw = {} if sc is None else {"sc": sc}
        with torch.autocast(x.device.type, torch.bfloat16, enabled=autocast):
            return model(x, tt, pool, tok, mask, *extra, **kw).float()
    return call


def ort_call(sess, w, guided, cap=64):
    """One ONNX Runtime call, in batches of at most `cap`."""
    def one(x, tt, tok, mask, pool, sc):
        feed = {"x": x.cpu().numpy().astype(np.float32), "t": tt.cpu().numpy().astype(np.float32),
                "pool": pool.cpu().numpy().astype(np.float32), "tokens": tok.cpu().numpy().astype(np.float32),
                "mask": mask.cpu().numpy()}
        if guided:
            feed["w"] = np.full((len(x),), w, np.float32)
        if sc is not None:
            feed["sc"] = sc.cpu().numpy().astype(np.float32)
        return torch.from_numpy(sess.run(None, feed)[0]).to(x.device)

    def call(x, tt, tok, mask, pool, sc=None):
        outs = []
        for i in range(0, len(x), cap):
            j = slice(i, i + cap)
            outs.append(one(x[j], tt[j], tok[j], mask[j], pool[j], None if sc is None else sc[j]))
        return torch.cat(outs)
    return call


@torch.no_grad()
def sample_all(text, device, make_vel, steps, seeds, groups, sampler="euler", size=32):
    """-> {group: raw [P, S, 4, size, size] on the CPU}. One noise draw per (group, seed) for all of its prompts, from the
    generator seeded seed base + seed index on `device`: the same noise for every variant."""
    out = {}
    for name, (strings, tmpl, seed0) in groups.items():
        ids = text.ids(strings, tmpl)
        cond, uncond = text.get(ids), text.get(torch.zeros_like(ids))
        per = []
        for s in range(seeds):      # a fresh vel per trajectory (it carries the self-conditioning state)
            g = torch.Generator(device=device).manual_seed(seed0 + s)
            x = torch.randn((len(ids), 4, size, size), generator=g, device=device)
            per.append(DS.integrate(make_vel(cond, uncond), x, steps, sampler).cpu())
        out[name] = torch.stack(per, 1)
    return out


def compare(ref, got):
    """Sampled sprites of one variant against the reference's, over every group."""
    r, g = torch.cat([v.flatten(0, 1) for v in ref.values()]), torch.cat([v.flatten(0, 1) for v in got.values()])
    a, b = D.decode(r).astype(np.int32), D.decode(g).astype(np.int32)
    both = (a[..., 3] > 0) & (b[..., 3] > 0)
    d = np.abs(a[..., :3] - b[..., :3])[both]
    return {"raw_max_abs": float((r - g).abs().max()), "raw_mean_abs": float((r - g).abs().mean()),
            "rgb_mean_diff_255": float(d.mean()) if d.size else 0.0,
            "rgb_off_by_gt8_share": float((d.max(-1) > 8).mean()) if d.size else 0.0,
            "alpha_flip_share": float(((a[..., 3] > 0) != (b[..., 3] > 0)).mean()),
            "sprites": int(len(r))}


def default_groups(prompts_file=""):
    """name -> (prompts, template, seed base). Default: the gate's colour-binding and two-object prompts."""
    t32 = D.size_template(32)
    if prompts_file:
        lines = [x.split("|", 1)[-1].strip() for x in open(prompts_file) if x.strip()]
        if not lines:
            DS.die(f"--prompts {prompts_file}: no prompts")
        return {"prompts": (lines, t32, 0)}
    return {"bind": ([p for p, _, _ in DS.pair_prompts()], t32, 100), "accept": (list(DS.ACCEPT), t32, 200)}


def rss_gb():
    """(current, peak) resident memory of this process in GB (Linux; zeros elsewhere)."""
    try:
        st = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
        return round(int(st["VmRSS"].split()[0]) / 2**20, 2), round(int(st["VmHWM"].split()[0]) / 2**20, 2)
    except Exception:
        return 0.0, 0.0


def timing(fn_for_batch, batches=(1, 8, 64), reps=(8, 4, 2)):
    out = {}
    for b, n in zip(batches, reps):
        fn = fn_for_batch(b)
        fn()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        out[f"b{b}_forward_ms"] = round(1000 * float(np.median(ts)), 2)
    return out


def sampled_check(rep, save, files, model, text, device, groups, steps, sampler, w, seeds, guided, selfc, out,
                  use_cuda, cpu_seeds=None, gpu_batch=64, cpu_batch=16, threads=0, sheet_scale=3):
    """The full sampler per file against PyTorch fp32, one session at a time (each is closed before the next opens).
    fp32 / bf16 / bf16w run on the CUDA provider when there is one, int8 on the CPU; without CUDA, fp32, bf16w and int8
    run on the CPU and bf16 is skipped (it has no CPU kernels)."""
    def mk(call):
        return lambda c, u: guided_vel(call, c, u, w, guided, selfc)
    cpu_seeds = cpu_seeds or seeds
    t0 = time.time()
    ref = sample_all(text, device, mk(torch_call(model, w, False, guided)), steps, seeds, groups, sampler, model.size)
    chk = {"steps": steps, "sampler": sampler, "w": w, "forwards_per_sprite": DS.forwards(guided, steps, sampler),
           "grid": {k: {"prompts": len(v[0]), "seeds": seeds, "seed0": v[2]} for k, v in groups.items()},
           "reference": f"PyTorch fp32 on {device.type}", "reference_s": round(time.time() - t0, 1), "variants": {}}
    rep["sampled_check"], rep["sampled"] = chk, {}
    runs = {}
    if device.type == "cuda":
        runs["torch bf16"] = sample_all(text, device, mk(torch_call(model, w, True, guided)), steps, seeds, groups, sampler, model.size)
        rep["sampled"]["torch bf16"] = compare(ref, runs["torch bf16"])
    save()
    for k, f in files.items():
        cpu_only = k.startswith("int8")
        provider = "cpu" if cpu_only or not use_cuda else "cuda"
        v = chk["variants"][k] = {"provider": provider}
        if k == "bf16" and provider == "cpu":
            v["skipped"] = "bf16.onnx has no CPU kernels; it needs the CUDA provider (onnxruntime-gpu)"
            continue
        ns = cpu_seeds if provider == "cpu" else seeds
        t0, s = time.time(), None
        try:
            s = session(f, provider, threads)
            got = sample_all(text, device, mk(ort_call(s, w, guided, gpu_batch if provider == "cuda" else cpu_batch)),
                             steps, ns, groups, sampler, model.size)
            name = f"onnx {k} ({provider})"
            rep["sampled"][name] = compare({g: ref[g][:, :ns] for g in groups}, got)
            rep["sampled"][name]["seeds"] = ns
            if ns == seeds:
                runs[name] = got
        except Exception as e:
            v["error"] = str(e).replace("\n", " ")[:600]
        finally:
            s = None
            gc.collect()
        v["seconds"] = round(time.time() - t0, 1)
        v["rss_gb"], v["peak_rss_gb"] = rss_gb()
        save()
        print(k, json.dumps(v), json.dumps(rep["sampled"].get(f"onnx {k} ({provider})")), flush=True)
    (out / "sheets").mkdir(exist_ok=True)
    for name, (strings, _, seed0) in groups.items():
        labels = ["torch fp32 (reference)"] + list(runs)
        pngs = []
        for raw in [ref[name]] + [r[name] for r in runs.values()]:
            img = np.stack([D.decode(raw[:, s]) for s in range(seeds)], 1)
            pngs.append(TM.grid([img[i, s] for i in range(len(strings)) for s in range(seeds)], seeds, scale=sheet_scale))
        DS.compose(pngs, labels).save(out / "sheets" / f"{name}.png")
        (out / "sheets" / f"{name}.txt").write_text("columns: " + " | ".join(labels) + f"\n{seeds} seeds per block, seed {seed0}..\n"
                                                    + "\n".join(f"{i:2d} {s}" for i, s in enumerate(strings)) + "\n")
    chk["failed"] = [k for k, v in chk["variants"].items() if "error" in v]
    return ref, runs


# --- main -----------------------------------------------------------------------------------------------
def model_name(meta, guided, steps):
    kind = meta.get("model_kind") or ("student" if guided else "teacher")
    if not guided:
        return "teacher"
    return f"guidance-{steps}-step" if kind == "guidance" else f"student-{steps}-step"


def load_model(path, config_override="", lora="", lora_strength=1.0):
    """-> (model on the CPU in fp32, config, metadata, guided)."""
    sd, meta, rec = DS.read_ckpt(path)
    config, _ = DS.resolve_config(meta.get("config"), config_override)
    guided = bool(rec)
    from model import SolsticeGenerator
    model = SolsticeGenerator(**dict(config["constructor"], guidance=guided))
    model.load_state_dict(sd, strict=True)
    if int(meta.get("image_size", 32)) != 32:   # written by train_model.py --size
        model.resize(int(meta["image_size"]))
    if lora:
        import generate as G
        G.merge_lora(model, lora, lora_strength)
    return model.float().eval().requires_grad_(False), config, meta, guided


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="a Regular, Guidance or Turbo model, .safetensors")
    p.add_argument("--out", default="", help="output folder (default: onnx/<release>/<model>, e.g. onnx/d62-1224/student-20-step)")
    p.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=VARIANTS, help="files to make (fp32 is always made)")
    p.add_argument("--config", default="", help="model config, when the model's metadata names none")
    p.add_argument("--lora", default="", help="merge this LoRA into the weights before the export")
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=0, help="sampling steps of the sampled check (default: the model's own)")
    p.add_argument("--sampler", default="", choices=["", "euler", "heun"], help="sampler of the sampled check (default: the model's own; euler for Guidance and Turbo models)")
    p.add_argument("--w", type=float, default=4.0, help="guidance scale of the checks")
    p.add_argument("--seeds", type=int, default=8, help="seeds per prompt in the sampled check")
    p.add_argument("--cpu-seeds", type=int, default=0, help="seeds per prompt for the files checked on the CPU (default: --seeds)")
    p.add_argument("--prompts", default="", help="a text file of prompts for the sampled check (default: 26 built-in prompts)")
    p.add_argument("--cache", default="", help="a text cache to read the prompts' conditioning from when it holds them")
    p.add_argument("--skip-sampling", action="store_true", help="files and the one-forward check only (no text encoder needed)")
    p.add_argument("--timing", action="store_true", help="also time one forward per file at batch 1 / 8 / 64")
    p.add_argument("--device", default="auto", help="device of the PyTorch reference: auto, cuda, cuda:N, cpu")
    p.add_argument("--provider", default="auto", choices=["auto", "cpu", "cuda"],
                   help="ONNX Runtime provider of the checks (auto: CUDA when onnxruntime-gpu and a GPU are there)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads for ONNX Runtime (0: its default)")
    p.add_argument("--gpu-batch", type=int, default=64)
    p.add_argument("--cpu-batch", type=int, default=16)
    p.add_argument("--dry-run", action="store_true", help="check the inputs and print what would be written, sizes and time estimates")
    a = p.parse_args(argv)

    model, config, meta, guided = load_model(a.model, a.config, a.lora, a.lora_strength)
    ctor = config["constructor"]
    selfc = bool(ctor.get("self_cond")) and not guided
    # the sampled check uses the model's own sampler: Euler at a Guidance / Turbo model's step count, and what a
    # Regular model's metadata names (the released ones: 30 Heun steps)
    steps = a.steps or int(meta.get("sampling_steps", DS.GUIDANCE_STEPS))
    sampler = a.sampler or ("euler" if guided else meta.get("sampler", "euler"))
    name = model_name(meta, guided, int(meta.get("sampling_steps", steps)))
    release = meta.get("checkpoint") or meta.get("run") or "custom"
    out = Path(a.out) if a.out else Path("onnx") / str(release) / name
    variants = ["fp32"] + [v for v in a.variants if v != "fp32"]
    n_param = sum(p.numel() for p in model.parameters())
    groups = default_groups(a.prompts)
    fwd_per_sprite = DS.forwards(guided, steps, sampler)
    n_sprites = sum(len(v[0]) for v in groups.values()) * a.seeds
    try:
        import ml_dtypes  # noqa: F401
        import onnx
        import onnxruntime as ort
        import onnxscript  # noqa: F401
    except ImportError as e:
        DS.die(f"{e.name} is not installed: pip install onnx onnxscript onnxruntime ml_dtypes (onnxruntime-gpu for bf16)")
    use_cuda = a.provider == "cuda" or (a.provider == "auto" and cuda_ep_available())
    if a.provider == "cuda" and not cuda_ep_available():
        DS.die("--provider cuda: ONNX Runtime has no CUDA provider here (install onnxruntime-gpu, and a GPU PyTorch can see)")
    device = DS.pick_device(a)

    if a.dry_run:
        size = {v: round(n_param * 4 * SIZE_SHARE[v] / 2**20) for v in variants}
        print(json.dumps({
            "dry_run": True, "model": Path(a.model).name, "kind": name, "release": release, "out": str(out),
            "inputs": input_names(guided, selfc), "files_mb": size, "disk_mb": sum(size.values()) + round(n_param * 4 / 2**20),
            "onnxruntime_provider": "cuda" if use_cuda else "cpu",
            "bf16": "made" + ("" if use_cuda else "; not checked here (it needs the CUDA provider)") if "bf16" in variants else "not made",
            "sampled_check": "skipped" if a.skip_sampling else {
                "prompts": sum(len(v[0]) for v in groups.values()), "seeds": a.seeds, "sprites": n_sprites, "steps": steps,
                "sampler": sampler, "forwards_per_sprite": fwd_per_sprite,
                "model_forwards_per_file": n_sprites * fwd_per_sprite,
                "text": "from --cache where it holds the prompts, else the text encoder (T5Gemma-2b) is loaded once"},
            "time": "see docs/fine-tuning.md (ONNX export): measured times per model on a GPU and on the CPU"}, indent=1))
        return None

    out.mkdir(parents=True, exist_ok=True)
    rep = {"model": Path(a.model).name, "kind": name, "release": release, "steps": steps, "sampler": sampler, "w": a.w,
           "guided": guided, "self_cond": selfc, "forwards_per_sprite": fwd_per_sprite, "params": n_param,
           "onnx": onnx.__version__, "onnxruntime": ort.__version__, "torch": torch.__version__,
           "onnxruntime_provider": "cuda" if use_cuda else "cpu"}
    if a.lora:
        rep["lora"] = {"file": Path(a.lora).name, "strength": a.lora_strength}
    t_start = time.time()

    def save():
        rep["seconds"] = round(time.time() - t_start, 1)
        rep["rss_gb"], rep["peak_rss_gb"] = rss_gb()
        (out / "report.json").write_text(json.dumps(rep, indent=1))

    # 1. the files
    names = input_names(guided, selfc)
    rep["exporter"] = export_fp32(model, ctor, out / "fp32.onnx", guided, selfc)
    m = onnx.load(str(out / "fp32.onnx"))
    rep["opset"] = [(o.domain, o.version) for o in m.opset_import]
    del m
    files = {"fp32": out / "fp32.onnx"}
    print(f"fp32.onnx written ({rep['exporter']})", flush=True)
    if "bf16" in variants:
        try:
            ops = set(FP32_OPS)
            for _ in range(6):      # the CUDA provider may lack more bfloat16 kernels: those ops move to f32 too
                rep["bf16_casts"] = to_bf16(out / "fp32.onnx", out / "bf16.onnx", ops)
                if not use_cuda:
                    break
                probe = bf16_kernel_probe(out / "bf16.onnx", ("cuda",))
                if not probe.get("cuda_missing"):
                    break
                ops |= set(probe["cuda_missing"])
            rep["bf16_fp32_ops"] = sorted(ops)
            if not use_cuda:
                rep["bf16_note"] = "made without a CUDA provider: the kernel probe did not run and the file was not checked here"
            files["bf16"] = out / "bf16.onnx"
        except Exception:
            rep["bf16_convert_error"] = traceback.format_exc()[-900:]
    if "bf16w" in variants:
        try:
            rep["bf16w_cast_count"] = to_bf16w(out / "fp32.onnx", out / "bf16w.onnx")
            files["bf16w"] = out / "bf16w.onnx"
        except Exception:
            rep["bf16w_convert_error"] = traceback.format_exc()[-900:]
    if "int8_dynamic" in variants:
        try:
            to_int8_dynamic(out / "fp32.onnx", out / "int8_dynamic.onnx", rep)
            files["int8_dynamic"] = out / "int8_dynamic.onnx"
        except Exception:
            rep["int8_convert_error"] = traceback.format_exc()[-900:]
    rep["size_mb"] = {k: round(Path(v).stat().st_size / 2**20, 1) for k, v in files.items()}
    save()
    print("files:", json.dumps(rep["size_mb"]), flush=True)

    # 2. one forward against PyTorch fp32 (CPU), on fixed synthetic inputs
    ex = example(ctor, 8, guided=guided, selfc=selfc, size=model.size)
    feed = {n: v.numpy() for n, v in zip(names, ex)}
    with torch.no_grad():
        ref1 = forward(model, list(ex), selfc).float().numpy()
    rep["one_forward"], rep["runs_on"] = {}, {}
    for k, f in files.items():
        # every provider a file can run on: bf16 has no CPU kernels, int8 is a CPU format
        tries = (["cpu"] if k != "bf16" else []) + (["cuda"] if use_cuda and not k.startswith("int8") else [])
        if not tries:
            rep["one_forward"][k] = "not checked: bf16.onnx needs the CUDA provider (onnxruntime-gpu)"
        for prov in tries:
            s = None
            try:
                s = session(f, prov, a.threads)
                v = s.run(None, feed)[0]
                rep["one_forward"][f"{k} ({prov})"] = {"max_abs": float(np.abs(v - ref1).max()), "mean_abs": float(np.abs(v - ref1).mean())}
                rep["runs_on"].setdefault(k, []).append(prov)
                if a.timing:
                    rep.setdefault("timing", {})[f"{k} ({prov})"] = timing(
                        lambda b, s=s: (lambda fd={n: v.numpy() for n, v in zip(names, example(ctor, b, guided=guided, selfc=selfc, size=model.size))}: s.run(None, fd)))
            except Exception as e:
                rep.setdefault("load_errors", {})[f"{k} ({prov})"] = str(e).replace("\n", " ")[:300]
            finally:
                s = None
                gc.collect()
    save()
    print("one forward:", json.dumps(rep["one_forward"]), flush=True)

    # 3. the full sampler on fixed prompts and noise
    if not a.skip_sampling:
        cache = TC.TextCache(a.cache, device) if a.cache else None
        text = DS.Texts(cache, device, ctor["text_tokens"])
        model_d = model.to(device)
        sampled_check(rep, save, files, model_d, text, device, groups, steps, sampler, a.w, a.seeds, guided, selfc, out,
                      use_cuda, a.cpu_seeds, a.gpu_batch, a.cpu_batch, a.threads)
    save()
    print(json.dumps({k: v for k, v in rep.items() if k in ("size_mb", "one_forward", "sampled", "seconds", "peak_rss_gb")}, indent=1))
    print(f"done: {out}", flush=True)
    return rep


if __name__ == "__main__":
    main()
