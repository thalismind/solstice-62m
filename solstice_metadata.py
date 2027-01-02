"""Shared metadata for Solstice Safetensors checkpoints and LoRAs, and clean ONNX exports (standard library only;
`onnx` is needed only by strip_onnx / onnx_strings).

One copy lives in pixelgen/solstice/metadata.py (the training repo) and a byte-identical copy as solstice_metadata.py in
the model repo, next to train_lora.py (tests/test_release_metadata.py checks they match). Every writer calls it: the
LoRA trainers, export_safetensors.py, the ONNX exporters, and scripts/release/release_metadata.py (check / fix).

What a file carries:
- the native keys the loaders read (generate.py, train_lora.py, the ComfyUI node pack): checkpoints `config`,
  `guidance_distilled` ("true"/"false"), `sampling_steps`, `sampler`, ...; LoRAs `rank`, `alpha`, `blocks`, `layers`,
  `base`, `trigger` (NO_TRIGGER = "" for LoRAs and sliders without a trigger word), ... with canonical values; heads
  (the 64 px head: model_kind "head64") `model_kind`, `base_model`, `factor`, `output_size`, `width`, `blocks`, ...;
  other modules (text encoders, classifiers: kind "module") keep their own keys;
- kohya sd-scripts style ss_* keys (network dim / alpha / args, steps, learning rate, optimizer, scheduler, batch,
  seed, flip, precision, image counts, resolution) and SAI modelspec.* keys, so other tools and people can see how a
  file was trained and which base it fits (modelspec.architecture names the release: a LoRA fits only its release);
- sshs_model_hash / modelspec.hash_sha256: sha256 of the tensor data region (everything after the header), as kohya
  computes it, added by finalize_safetensors after the file is written.

What it never carries: absolute paths, user or host names, e-mail addresses (personal() finds them; scrub() shortens
paths inside values to their last two components), or dataset layout and per-caption statistics (ss_dataset_dirs,
ss_tag_frequency, ss_bucket_info, ...).

ONNX: the PyTorch dynamo exporter records each node's Python stack trace (source file paths of the export machine) in
the node prop pkg.torch.onnx.stack_trace. strip_onnx removes only that prop; name_scopes / namespace / class_hierarchy
(LoRA target matching, e.g. the WebGPU Space's onnxlora.js) and the graph's ExportedProgram signature stay.
"""
import getpass
import hashlib
import json
import os
import re
import socket
import struct
from pathlib import Path

LORA_FORMAT = "<module>.A [rank, in], <module>.B [out, rank]; W += strength * alpha / rank * B @ A"
IMPLEMENTATION = "https://huggingface.co/ThalisAI/solstice-62m-pixel-art"
LICENSE = "apache-2.0"
CKPT_NATIVE = ("architecture", "checkpoint", "model_kind", "weights", "guidance_distilled", "pred", "self_cond", "config",
               "sampling_steps", "sampler", "step", "run", "size", "image_size", "averaged_steps", "note", "picked", "distill")
LORA_NATIVE = ("format", "rank", "alpha", "layers", "blocks", "trigger", "base", "train_steps", "train_sprites",
               "prior_preservation", "prior_frac", "val_loss", "version", "caption")
SS_KEYS = ("ss_network_module", "ss_network_dim", "ss_network_alpha", "ss_network_args", "ss_base_model_version",
           "ss_sd_model_name", "ss_new_sd_model_hash", "ss_max_train_steps", "ss_steps", "ss_num_train_images",
           "ss_num_reg_images", "ss_resolution", "ss_output_name", "ss_training_comment", "ss_learning_rate",
           "ss_unet_lr", "ss_optimizer", "ss_lr_scheduler", "ss_lr_warmup_steps", "ss_batch_size_per_device",
           "ss_total_batch_size", "ss_gradient_accumulation_steps", "ss_seed", "ss_flip_aug", "ss_mixed_precision",
           "ss_caption_template", "ss_discrete_flow_shift", "ss_caption_dropout_rate", "sshs_model_hash")
MODELSPEC_KEYS = ("modelspec.sai_model_spec", "modelspec.architecture", "modelspec.implementation", "modelspec.title",
                  "modelspec.author", "modelspec.date", "modelspec.description", "modelspec.license",
                  "modelspec.resolution", "modelspec.prediction_type", "modelspec.trigger_phrase",
                  "modelspec.usage_hint", "modelspec.tags", "modelspec.hash_sha256")
NEVER = ("ss_dataset_dirs", "ss_reg_dataset_dirs", "ss_tag_frequency", "ss_bucket_info", "ss_datasets")
HASH_KEYS = ("sshs_model_hash", "modelspec.hash_sha256")
ONNX_STRIP = ("pkg.torch.onnx.stack_trace",)
NO_TRIGGER = ""      # the trigger of a LoRA / slider that has no trigger word (kept, never dropped as empty)
KEEP_EMPTY = ("trigger", "modelspec.trigger_phrase")
HEAD_REQUIRED = ("model_kind", "base_model", "factor", "output_size", "version", "license")
# keys that make a release file useful to people and other tools (check warns when one is missing)
USEFUL = {"lora": ("modelspec.title", "modelspec.description", "modelspec.date", "modelspec.author",
                   "modelspec.license", "modelspec.resolution", "modelspec.trigger_phrase"),
          "head": ("modelspec.title", "modelspec.description", "modelspec.date", "modelspec.author",
                   "modelspec.license", "modelspec.resolution"),
          "checkpoint": ("modelspec.title", "modelspec.description", "modelspec.date", "modelspec.license",
                         "modelspec.resolution"),
          "module": ("modelspec.title", "modelspec.description", "modelspec.date", "modelspec.license")}
DISPLAY = {"d62": "Solstice 62M", "l62": "Solstice 62M"}   # r80 / s80 were larger (73.1M / 76.6M): plain "Solstice"

PATH_RE = re.compile(r"(?:(?<![\w.])/(?:home|mnt|root|Users|workspace|tmp|var|opt|data|srv)/[^\s\"',;)\]]+)"
                     r"|(?:\b[A-Za-z]:\\[^\s\"']+)|(?:(?<![\w/])~/[^\s\"',;)\]]+)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


# ---- personal info ----

def deny_words(extra=()):
    """Words that must not appear: RELEASE_METADATA_DENY (comma-separated), `extra`, the local user and host names."""
    words = {w.strip().lower() for w in os.environ.get("RELEASE_METADATA_DENY", "").split(",") if w.strip()}
    words |= {w.lower() for w in extra if w}
    try:
        local = [getpass.getuser(), socket.gethostname().split(".")[0]]
    except Exception:
        local = []
    words |= {w.lower() for w in local if w and len(w) >= 3 and w.lower() not in ("root", "localhost", "user")}
    return sorted(words)


def personal(text, deny=None):
    """Personal strings in `text`: absolute paths, e-mail addresses, denied words."""
    deny = deny_words() if deny is None else deny
    found = PATH_RE.findall(text) + EMAIL_RE.findall(text)
    low = text.lower()
    found += [w for w in deny if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", low)]
    return sorted(set(found))


def short_path(p):
    """runs/distill/solstice-62m-d-s20-best/ema.pt -> solstice-62m-d-s20-best/ema.pt"""
    parts = [x for x in re.split(r"[\\/]", p) if x and x != "~" and not x.endswith(":")]
    return "/".join(parts[-2:])


def scrub(value):
    """Shorten absolute paths anywhere in a (possibly JSON) string."""
    return PATH_RE.sub(lambda m: short_path(m.group(0)), str(value))


# ---- values ----

def bool_str(v):
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return "true"
    if s in ("false", "0", "no", "off", "none", ""):
        return "false"
    try:
        return "true" if float(s) > 0 else "false"
    except ValueError:
        return s


def release_of(text):
    m = re.search(r"\b([dlrs]\d{2}-\d{4})\b", text or "")
    return m.group(1) if m else None


def architecture(release):
    """modelspec.architecture for a release; a LoRA fits only the release it was trained on."""
    return f"solstice-{release}" if release else "solstice"


def _clean(meta):
    return {k: scrub(v) for k, v in meta.items()
            if v is not None and k not in NEVER and (str(v) not in ("", "None") or (k in KEEP_EMPTY and v == ""))}


def _kept(old, meta, drop=("template",)):
    """Keys of an existing file's metadata `old` that a builder does not produce (slider ends and range, dtype,
    modelspec.date, ...): kept with paths shortened, so fix never removes a key the file already carries."""
    return {k: scrub(v) for k, v in old.items() if k not in meta and k not in NEVER and k not in drop}


# ---- builders (used when a file is written) ----

def lora_metadata(*, rank, alpha, blocks, layers, base, trigger, train_steps, train_sprites, prior_frac=0.0,
                  prior_images=None, lr=None, warmup=None, batch=None, seed=None, flip=None, optimizer="AdamW",
                  scheduler="constant_with_warmup", mixed_precision="bf16", val_loss=None, version=None, caption=None,
                  name=None, release=None, arch=None, title=None, base_hash=None, resolution=32, flow_shift=None,
                  init_b=None, init_compensate=None, trained_rank=None, init_lora=None, init_lora_hash=None,
                  start_step=None, weight_decay=None, caption_dropout=None, set_batch=None, consistency=None,
                  **extra):
    """Metadata for a LoRA file. `base` names the teacher ("d62-1211 teacher"); `release` defaults to the one in it;
    `flow_shift` (the trainer's --flow-shift; 1.0 = unshifted) is written as kohya's ss_discrete_flow_shift whenever
    it is given, so a file says explicitly which timestep distribution it was trained with; init_b /
    init_compensate / trained_rank (non-zero B init, compensated adapters saved at rank 2r) go into ss_network_args
    when they differ from the defaults, while rank / alpha stay the file's own tensor rank and alpha; a warm start
    records its parent there too (init_lora = the file name only, init_lora_hash = its sshs_model_hash,
    start_step); weight_decay > 0 is written into ss_optimizer ("AdamW(weight_decay=0.01)"), caption_dropout (the
    share of empty prompts) as ss_caption_dropout_rate, and set_batch / consistency (whole 16-tile sets per batch,
    the tile-agreement loss weight) into ss_network_args when on;
    `arch` overrides modelspec.architecture (e.g. "nyx-image-36m" for Nyx LoRAs)."""
    release = release or release_of(str(base))
    arch = arch or architecture(release)
    display = DISPLAY.get((release or "")[:3], "Solstice")
    trigger = NO_TRIGGER if trigger is None or str(trigger) == "None" else trigger
    meta = {
        "format": LORA_FORMAT, "rank": rank, "alpha": alpha, "blocks": blocks, "layers": layers, "base": base,
        "trigger": trigger, "train_steps": train_steps, "train_sprites": train_sprites,
        "prior_preservation": bool_str(float(prior_frac or 0) > 0), "prior_frac": prior_frac if prior_frac else None,
        "val_loss": val_loss, "version": version, "caption": caption,
        "ss_network_module": "solstice.lora", "ss_network_dim": rank, "ss_network_alpha": alpha,
        "ss_network_args": json.dumps(network_args(blocks, layers, init_b, init_compensate, trained_rank, init_lora,
                                                   init_lora_hash, start_step, set_batch, consistency)),
        "ss_base_model_version": arch,
        "ss_sd_model_name": base, "ss_new_sd_model_hash": base_hash, "ss_max_train_steps": train_steps,
        "ss_steps": train_steps, "ss_num_train_images": train_sprites, "ss_num_reg_images": prior_images,
        "ss_resolution": f"({resolution}, {resolution})", "ss_output_name": name, "ss_training_comment": version,
        "ss_learning_rate": lr, "ss_unet_lr": lr,
        "ss_optimizer": optimizer_name(optimizer, weight_decay) if lr is not None else None,
        "ss_lr_scheduler": scheduler if lr is not None else None, "ss_lr_warmup_steps": warmup,
        "ss_batch_size_per_device": batch, "ss_total_batch_size": batch, "ss_seed": seed,
        "ss_flip_aug": bool_str(flip) if flip is not None else None, "ss_mixed_precision": mixed_precision,
        "ss_caption_template": caption, "ss_discrete_flow_shift": flow_shift, "ss_caption_dropout_rate": caption_dropout,
        "modelspec.sai_model_spec": "1.0.0", "modelspec.architecture": f"{arch}/lora",
        "modelspec.implementation": IMPLEMENTATION, "modelspec.license": LICENSE,
        "modelspec.resolution": f"{resolution}x{resolution}", "modelspec.prediction_type": "x0",
        "modelspec.trigger_phrase": trigger,
        "modelspec.title": title or (f"{display} {name} LoRA ({release})" if name and release else None),
    }
    meta.update(extra)
    return _clean(meta)


def optimizer_name(optimizer, weight_decay=None):
    """ss_optimizer: the name, with kohya-style arguments when weight decay is on ("AdamW(weight_decay=0.01)")."""
    try:
        wd = float(weight_decay or 0)
    except (TypeError, ValueError):
        wd = 0.0
    return f"{optimizer}(weight_decay={wd:g})" if wd and "(" not in str(optimizer) else optimizer


def network_args(blocks, layers, init_b=None, init_compensate=None, trained_rank=None, init_lora=None,
                 init_lora_hash=None, start_step=None, set_batch=None, consistency=None):
    """ss_network_args: blocks and layers, plus the init settings when they are not the defaults (zero B, no
    compensation, trained rank = file rank, no warm start) and the set-batch settings when on. init_lora keeps only
    the file name."""
    out = {"blocks": blocks, "layers": layers}
    try:
        if init_b is not None and float(init_b) != 0:
            out["init_b"] = float(init_b)
    except (TypeError, ValueError):
        pass
    if init_compensate is not None and bool_str(init_compensate) == "true":
        out["init_compensate"] = True
    if trained_rank not in (None, "", "None"):
        out["trained_rank"] = int(trained_rank)
    if init_lora not in (None, "", "None"):
        out["init_lora"] = re.split(r"[\\/]", str(init_lora))[-1]
        if init_lora_hash not in (None, "", "None"):
            out["init_lora_hash"] = str(init_lora_hash)
        if start_step not in (None, "", "None"):
            out["start_step"] = int(start_step)
    if set_batch is not None and bool_str(set_batch) == "true":
        out["set_batch"] = True
        try:
            if consistency is not None and float(consistency) != 0:
                out["consistency"] = float(consistency)
        except (TypeError, ValueError):
            pass
    return out


def checkpoint_title(meta, release):
    kind, steps = meta.get("model_kind"), meta.get("sampling_steps", "")
    name = {"teacher": "Regular", "guidance": f"Guidance {steps}-step"}.get(kind, f"Turbo {steps}-step")
    return f"{DISPLAY.get((release or '')[:3], 'Solstice')} {release} {name}" if release else None


def checkpoint_metadata(native, title=None, release=None, **extra):
    """Metadata for a checkpoint file from its native keys (architecture, checkpoint, model_kind, ...). `release`
    names the release when `checkpoint` does not (the s80-1201 files say only "72k"), e.g. the file's folder name."""
    meta = {k: native[k] for k in CKPT_NATIVE if k in native}
    if "guidance_distilled" in meta:
        meta["guidance_distilled"] = bool_str(meta["guidance_distilled"])
    release = release_of(str(meta.get("checkpoint", ""))) or (release if release_of(str(release)) else None)
    steps, sampler = meta.get("sampling_steps"), meta.get("sampler", "euler")
    guided = meta.get("guidance_distilled") == "true"
    side = meta.get("image_size", 32)   # only files of another sprite size carry it (train_model.py --size)
    meta.update({
        "ss_steps": meta.get("step"),
        "modelspec.sai_model_spec": "1.0.0", "modelspec.architecture": architecture(release_of(str(release))),
        "modelspec.implementation": IMPLEMENTATION, "modelspec.license": LICENSE, "modelspec.resolution": f"{side}x{side}",
        "modelspec.prediction_type": meta.get("pred", "x0"),
        "modelspec.usage_hint": f"{sampler}, {steps} steps" + ("" if guided else ", guidance 4.0") if steps else None,
        "modelspec.title": title or checkpoint_title(meta, release),
    })
    meta.update(extra)
    return _clean(meta)


def normalize(old, kind, name=None, extra=None, release=None):
    """Canonical metadata for an existing file's metadata `old` (fix): native keys kept and normalised, paths
    shortened, ss_* / modelspec.* derived; `extra` (manifest / --set) adds or overrides keys. Hash keys are left to
    finalize_safetensors."""
    extra = dict(extra or {})
    if kind == "lora":
        pp = str(old.get("prior_preservation", "")).strip()
        # one older file stored the fraction in prior_preservation; others say only true/false (fraction unknown)
        frac = old.get("prior_frac") or (pp if re.fullmatch(r"0?\.\d+|1(\.0+)?", pp) else None)
        args = dict(rank=old.get("rank"), alpha=old.get("alpha"), blocks=old.get("blocks"), layers=old.get("layers"),
                    base=old.get("base"), trigger=old.get("trigger"), train_steps=old.get("train_steps"),
                    train_sprites=old.get("train_sprites"), prior_frac=frac, val_loss=old.get("val_loss"),
                    version=old.get("version"), caption=old.get("caption") or old.get("template"), name=name)
        # training values a trainer already wrote as ss_* keys survive a re-normalisation (manifest / --set win)
        for k, ss in (("lr", "ss_learning_rate"), ("warmup", "ss_lr_warmup_steps"), ("batch", "ss_batch_size_per_device"),
                      ("seed", "ss_seed"), ("flip", "ss_flip_aug"), ("prior_images", "ss_num_reg_images"),
                      ("optimizer", "ss_optimizer"), ("scheduler", "ss_lr_scheduler"),
                      ("mixed_precision", "ss_mixed_precision"), ("flow_shift", "ss_discrete_flow_shift"),
                      ("base_hash", "ss_new_sd_model_hash"), ("caption_dropout", "ss_caption_dropout_rate")):
            if ss in old:
                args[k] = old[ss]
        try:                                       # init settings recorded in ss_network_args
            net = json.loads(old.get("ss_network_args") or "{}")
        except ValueError:
            net = {}
        for k in ("init_b", "init_compensate", "trained_rank", "init_lora", "init_lora_hash", "start_step", "set_batch",
                  "consistency"):
            if k in net:
                args[k] = net[k]
        for k in list(extra):
            if k in args or k in ("lr", "warmup", "batch", "seed", "flip", "prior_images", "optimizer", "scheduler",
                                  "mixed_precision", "release", "arch", "title", "base_hash", "flow_shift",
                                  "init_b", "init_compensate", "trained_rank", "init_lora", "init_lora_hash",
                                  "start_step", "weight_decay", "caption_dropout", "set_batch", "consistency"):
                args[k] = extra.pop(k)
        meta = lora_metadata(**args)
        if bool_str(pp) == "true" and "prior_frac" not in meta:
            meta["prior_preservation"] = "true"
        meta.update(_kept(old, meta, drop=("template", "prior_frac", "ss_num_reg_images")))
    elif kind in ("head", "module"):
        meta = module_metadata(old, kind, **{k: extra.pop(k) for k in ("title", "release") if k in extra})
    else:
        meta = checkpoint_metadata({k: scrub(v) for k, v in old.items()}, title=extra.pop("title", None),
                                   release=extra.pop("release", release))
        meta.update(_kept(old, meta, drop=()))
    meta.update({k: scrub(v) for k, v in extra.items()})
    return _clean(meta)


def module_metadata(old, kind, title=None, release=None):
    """Metadata for a head (the 64 px head) or another module (text encoder, classifier) from its own keys: every key
    kept (paths shortened), modelspec.* derived where the file tells (license, release from base_model / used_by,
    resolution from output_size); title, description, date, ... come from the manifest."""
    meta = {k: scrub(v) for k, v in old.items() if k not in NEVER}
    lic = old.get("license") or old.get("modelspec.license")
    release = release_of(str(old.get("base_model", ""))) or release_of(str(old.get("used_by", ""))) or \
        (release if release_of(str(release)) else None)
    derived = {"modelspec.sai_model_spec": "1.0.0", "modelspec.license": lic}
    if title:
        meta["modelspec.title"] = title
    if kind == "head":
        size = old.get("output_size")
        derived.update({
            "modelspec.architecture": f"{architecture(release)}/{old.get('model_kind', 'head')}",
            "modelspec.implementation": IMPLEMENTATION, "modelspec.prediction_type": "x0",
            "modelspec.resolution": f"{size}x{size}" if size else None})
    for k, v in derived.items():
        if v is not None and k not in meta:
            meta[k] = v
    return meta


def check(meta, kind, deny=None, data_digest=None):
    """(errors, warnings) for a file's metadata. Kinds: lora, checkpoint, head, module (Solstice text encoders and
    classifiers: personal info, license and the useful keys only), unknown (not a Solstice file, or a Solstice file
    with no metadata the rules can read: personal info only; NEVER keys are warnings)."""
    deny = deny_words() if deny is None else deny
    errors, warnings = [], []
    for k, v in meta.items():
        if k in NEVER:
            (warnings if kind == "unknown" else errors).append(f"{k} must not be published")
        hits = personal(f"{k} {v}", deny)
        if hits:
            errors.append(f"personal info in {k}: {', '.join(hits[:3])}")
    if kind == "unknown":
        warnings.append("no Solstice metadata: checked for personal info only (give it a kind in the manifest)")
        return errors, warnings
    for k in USEFUL.get(kind, ()):
        if k not in meta:
            warnings.append(f"no {k} (manifest value + release_metadata.py fix)")
    if kind in ("head", "module"):
        for k in (HEAD_REQUIRED if kind == "head" else ()):
            if k not in meta:
                errors.append(f"missing native key {k}")
        if not (meta.get("license") or meta.get("modelspec.license")):
            errors.append("no license / modelspec.license")
        if data_digest:
            for k in HASH_KEYS:
                if k in meta and meta[k].removeprefix("0x") != data_digest:
                    errors.append(f"{k} does not match the tensor data")
        if "sshs_model_hash" not in meta:
            warnings.append("no sshs_model_hash (run release_metadata.py fix)")
        return errors, warnings
    if kind == "lora":
        for k in ("rank", "alpha", "blocks", "layers", "base", "trigger", "train_steps"):
            if k not in meta:
                errors.append(f"missing native key {k}")
        if meta.get("prior_preservation") not in (None, "true", "false"):
            warnings.append(f"prior_preservation={meta['prior_preservation']!r} (canonical: true / false + prior_frac)")
        if meta.get("format") not in (None, LORA_FORMAT):
            warnings.append("format string is not the canonical one")
        pairs = [("ss_network_dim", "rank"), ("ss_network_alpha", "alpha"), ("ss_max_train_steps", "train_steps"),
                 ("ss_num_train_images", "train_sprites"), ("modelspec.trigger_phrase", "trigger")]
    else:
        for k in ("architecture", "model_kind", "guidance_distilled", "checkpoint"):
            if k not in meta:
                errors.append(f"missing native key {k}")
        if meta.get("guidance_distilled") not in (None, "true", "false"):
            errors.append(f"guidance_distilled={meta['guidance_distilled']!r} (loaders compare with 'true')")
        if "sampling_steps" in meta and not str(meta["sampling_steps"]).isdigit():
            errors.append(f"sampling_steps={meta['sampling_steps']!r} is not an integer")
        pairs = []
    for ss, nat in pairs:
        if ss in meta and nat in meta and meta[ss] != meta[nat]:
            errors.append(f"{ss}={meta[ss]!r} disagrees with {nat}={meta[nat]!r}")
    if data_digest:
        for k in HASH_KEYS:
            if k in meta and meta[k].removeprefix("0x") != data_digest:
                errors.append(f"{k} does not match the tensor data")
    for k in ("modelspec.architecture", "sshs_model_hash"):
        if k not in meta:
            warnings.append(f"no {k} (run release_metadata.py fix)")
    return errors, warnings


# ---- Safetensors header I/O (the tensor data region is copied byte for byte) ----

def read_header(path):
    """(header dict, data offset)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def data_hash(path, offset=None):
    """sha256 of the tensor data region (kohya's sshs_model_hash)."""
    if offset is None:
        offset = read_header(path)[1]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_metadata(path, meta, out=None):
    """Replace a Safetensors file's __metadata__ (tensor table and data unchanged); writes `out` (default: in place)."""
    header, offset = read_header(path)
    new = {"__metadata__": {k: str(v) for k, v in meta.items()}}
    new.update({k: v for k, v in header.items() if k != "__metadata__"})
    raw = json.dumps(new, separators=(",", ":"), ensure_ascii=False).encode()
    raw += b" " * (-len(raw) % 8)
    out = Path(out or path)
    tmp = out.with_name(out.name + ".tmp")
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(struct.pack("<Q", len(raw)) + raw)
        src.seek(offset)
        for chunk in iter(lambda: src.read(1 << 24), b""):
            dst.write(chunk)
    os.replace(tmp, out)


def finalize_safetensors(path):
    """Add sshs_model_hash / modelspec.hash_sha256 (the data region's sha256) to a written file; returns the hash."""
    header, offset = read_header(path)
    digest = data_hash(path, offset)
    meta = dict(header.get("__metadata__") or {})
    meta["sshs_model_hash"], meta["modelspec.hash_sha256"] = digest, "0x" + digest
    write_metadata(path, meta)
    return digest


def save_safetensors(tensors, path, meta):
    """safetensors save_file + finalize_safetensors."""
    from safetensors.torch import save_file
    save_file(tensors, str(path), metadata={k: str(v) for k, v in meta.items()})
    return finalize_safetensors(path)


def parse_value(v):
    """Read a metadata value written either as a plain string (this module) or JSON-encoded (older internal files)."""
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return v


# ---- ONNX ----

def onnx_strings(model_or_path):
    """(location, string) for every doc string and metadata prop of an ONNX model."""
    import onnx
    m = onnx.load(str(model_or_path), load_external_data=False) if isinstance(model_or_path, (str, Path)) else model_or_path
    out = [("producer", f"{m.producer_name} {m.producer_version}"), ("model.doc", m.doc_string)]
    out += [(f"model.prop:{p.key}", p.value) for p in m.metadata_props]

    def graph(g, where):
        out.append((f"{where}.doc", g.doc_string))
        out.extend((f"{where}.prop:{p.key}", p.value) for p in getattr(g, "metadata_props", []))
        for n in g.node:
            out.append(("node.doc", n.doc_string))
            out.extend((f"node.prop:{p.key}", p.value) for p in n.metadata_props)
            for a in n.attribute:
                if a.HasField("g"):
                    graph(a.g, "subgraph")
                for sg in a.graphs:
                    graph(sg, "subgraph")
    graph(m.graph, "graph")
    for fn in m.functions:
        out.append(("function.doc", fn.doc_string))
        for n in fn.node:
            out.extend((f"function.node.prop:{p.key}", p.value) for p in n.metadata_props)
    return [(w, s) for w, s in out if s]


def strip_onnx(path, out=None, deny=None):
    """Remove the exporter's per-node stack traces (pkg.torch.onnx.stack_trace) from an ONNX file and check nothing
    personal is left; initializers and nodes are checked unchanged. Returns the number of props removed. Raises
    ValueError (and writes nothing) if personal strings remain elsewhere."""
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    before = ({t.name: t.SerializeToString() for t in m.graph.initializer},
              [(n.op_type, tuple(n.input), tuple(n.output)) for n in m.graph.node])
    removed = 0

    def strip(nodes):
        nonlocal removed
        for n in nodes:
            keep = [p for p in n.metadata_props if p.key not in ONNX_STRIP]
            removed += len(n.metadata_props) - len(keep)
            del n.metadata_props[:]
            n.metadata_props.extend(keep)
            for a in n.attribute:
                if a.HasField("g"):
                    strip(a.g.node)
                for sg in a.graphs:
                    strip(sg.node)
    strip(m.graph.node)
    for fn in m.functions:
        strip(fn.node)
    after = ({t.name: t.SerializeToString() for t in m.graph.initializer},
             [(n.op_type, tuple(n.input), tuple(n.output)) for n in m.graph.node])
    if after != before:
        raise ValueError(f"{path}: stripping changed the graph")
    deny = deny_words() if deny is None else deny
    left = [(w, h) for w, s in onnx_strings(m) for h in personal(s, deny)]
    if left:
        raise ValueError(f"{path}: personal strings outside {ONNX_STRIP}: {left[:3]}")
    out = Path(out or path)
    if removed == 0 and out == Path(path):
        return 0            # nothing to strip: leave the file's bytes alone
    tmp = out.with_name(out.name + ".tmp")
    onnx.save(m, str(tmp))
    os.replace(tmp, out)
    return removed
