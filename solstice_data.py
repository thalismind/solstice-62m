"""Training data for Solstice: sprites, captions and held-out splits. Shared by train_model.py and the other trainers.

Two on-disk forms, both read by load_data():

  a sprite folder   32x32 RGBA PNGs with a caption each, the same layout train_lora.py reads: <name>.txt next to
                    <name>.png, or one captions.jsonl with a {"file", "caption"} line per image. A captions.jsonl
                    line may also carry "design" (sprites of one subject share a design id), "row" (the design's
                    short description), "source", "flip" (false = never mirror) and "split".
  a pack            pack_32.npz (index [N, 32, 32] uint8, 0 = transparent, k = palette[k - 1]; palette [N, 255, 3])
                    plus sprites.jsonl, line n describing sprite n. The fast form for large sets (build_pack.py).

A record is a dict: row, cell (the sprite's caption), design, split (train | holdout_design | holdout_sprite),
flip, source, native (the size in the caption prefix, 32), n (its index in the pack).

Caption forms (see docs/dataset.md): prompt() is the full caption, short_row() the design row, short_captions() the
short forms, mirror_text() the caption of the mirrored sprite; all_strings() lists every string a run can look up.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SPLITS = ("train", "holdout_sprite", "holdout_design")
REORDER_FILE = "reorder_variants.jsonl"


class DataError(SystemExit):
    """A problem with the input data, reported as a plain message."""


# --- captions ---------------------------------------------------------------------------------------
# A mirrored sprite is trained on its mirrored caption: side words swap. Drawn writing is never mirrored, so with
# flip mode "aware" a sprite whose caption mentions text, letters, digits or cards is not flipped at all.
_NO_FLIP = re.compile(r"\b(cards?|numbers|numbered|letter|letters|digit|digits|number \d|numeral|text|word|words|written|reading|lettering|"
                      r"alphabet|initials?|monogram|label(?:led)? with|sign(?:post)? (?:with|reading|saying)|"
                      r"[a-z]-shaped)\b", re.I)
_SIDE = {"left": "right", "right": "left", "leftward": "rightward", "rightward": "leftward",
         "leftwards": "rightwards", "rightwards": "leftwards", "clockwise": "anticlockwise",
         "anticlockwise": "clockwise", "counterclockwise": "clockwise", "counter-clockwise": "clockwise"}
_SIDE_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _SIDE), key=len, reverse=True)) + r")\b", re.I)


def mirror_text(s):
    """The caption of the mirrored sprite: side words swapped, case kept ("Left" -> "Right")."""
    def swap(m):
        w = _SIDE[m.group(0).lower()]
        return w.capitalize() if m.group(0)[0].isupper() else w
    return _SIDE_RE.sub(swap, s or "")


def prompt(row, cell):
    """The full caption of a sprite: the design row, then the sprite's own line if it adds words."""
    row, cell = (row or "").strip(), (cell or "").strip()
    if not cell or cell == row:
        return row
    if not row or row in cell:
        return cell
    return f"{row}, {cell}"


def flip_ok(r, mode="aware"):
    """May this sprite be trained mirrored? aware: the record's flip flag, and no writing in its caption;
    all: the flip flag only; off: never."""
    if mode == "off" or not r.get("flip"):
        return False
    if mode == "all":
        return True
    return not (_NO_FLIP.search(prompt(r.get("row"), r.get("cell"))) or _NO_FLIP.search(r.get("row") or ""))


def size_template(native=32):
    """The caption prefix: "pixel art, 32px, " with the sprite's native size."""
    return f"pixel art, {int(native)}px, "


def templated(record, text):
    return size_template(record.get("native", 32)) + text if text else text


_SHORT_CUT = re.compile(r"\s+(?:with|in|on|holding|wearing|carrying|and a|and an|made of|riding|sitting|standing|lying|"
                        r"kneeling|crouching|walking|running|flying|swimming|leaping|facing|pointing|seen|drawn|from)\b.*$")
_SHORT_LEAD = re.compile(r"^(?:a|an|the)\s+")
# Optional extra rules for short forms, for words your own captions use. Off unless a rules file is loaded:
# load_caption_rules(path), or the SOLSTICE_CAPTION_RULES environment variable (see docs/train-your-own.md).
_RULES = {}
_NUDE = _PERSON = None                # the "when" and "subject" patterns of the loaded rules


def load_caption_rules(path=None):
    """Load short-form rules from a JSON file; no path (and no SOLSTICE_CAPTION_RULES) turns them off. Keys, all
    optional: "drop" [[pattern, replacement], ...] applied to every short form; "when" / "subject" / "prefix": a
    short form whose full caption matches `when` and whose head matches `subject` starts with `prefix`, and its
    tail is `prefix` plus the subject word; "already": a head matching this takes no second prefix."""
    global _RULES, _NUDE, _PERSON
    path = path or os.environ.get("SOLSTICE_CAPTION_RULES")
    raw = json.loads(Path(path).read_text()) if path else {}
    unknown = set(raw) - {"drop", "when", "subject", "prefix", "already"}
    if unknown:
        raise ValueError(f"{path}: unknown caption rule keys {sorted(unknown)}")
    if bool(raw.get("when")) != bool(raw.get("subject")) or bool(raw.get("when")) != bool(raw.get("prefix")):
        raise ValueError(f"{path}: \"when\", \"subject\" and \"prefix\" go together")
    _RULES = {"drop": [(re.compile(a), b) for a, b in raw.get("drop", [])], "prefix": raw.get("prefix", ""),
              "already": re.compile(raw["already"]) if raw.get("already") else None}
    _NUDE = re.compile(raw["when"]) if raw.get("when") else None
    _PERSON = re.compile(raw["subject"]) if raw.get("subject") else None
    return bool(raw)


def rule_marked(text):
    """Does `text` match the loaded rules' "when" pattern? False with no rules."""
    return bool(_NUDE and _NUDE.search(text))


def rule_subject(text):
    """Does `text` hold one of the loaded rules' subject words? False with no rules."""
    return bool(_PERSON and _PERSON.search(text))


_TAIL_KEEP = re.compile(r"\b(?:and|over|under|beside|above|behind|between|around|near|inside|by|at|to|for|held|of|reading)\b")
# "an" by sound, not by letter: "a unicorn", "a ukulele", "a one-eyed ...", "an hourglass"
_AN = re.compile(r"^(?:(?!uni(?![nm]|dent)|us[beu]|uku|ufo|ut[ei]|ur[aio]|u-|ewe|eu|one\b|once\b)[aeiou]|hour|heir|honest|honou?r|x-ray)",
                 re.I)
_NUM_WORD = re.compile(r"^(?:one|two|three|four|five|six|seven|eight|nine|ten|pair|set|row|pile|stack|group|bunch)\b")


load_caption_rules()


def short_captions(caption, context=None):
    """Short prompts cut from a caption. Returns (head, tail, article):
      head    the opening phrase up to its first "with / in / holding / facing ..." ("red spellbook");
      tail    the last two words of head ("cargo bicycle"); head itself when it has two words or fewer, or holds
              "and", a preposition, "of" or quoted text (the last two words would name the wrong thing);
      article "a <head>" / "an <head>"; empty for plurals and counted heads.
    `context` is the full caption when `caption` is only part of it (a short design row). Nothing outside the
    caption is added, unless a rules file says so (load_caption_rules)."""
    c = (caption or "").strip()
    full = context or c
    head = _SHORT_LEAD.sub("", _SHORT_CUT.sub("", c.split(",")[0].strip())).strip()
    if not head or "view" in head.split():
        return "", "", ""
    dropped = head
    for pat, rep in _RULES.get("drop", ()):
        dropped = pat.sub(rep, dropped)
    head = dropped.strip() or head
    w = head.split()
    if rule_marked(full) and rule_subject(head):
        pre = _RULES["prefix"]
        if not (_RULES["already"] and _RULES["already"].search(head)):
            head = f"{pre} {head}"
        people = [x for x in head.split() if _PERSON.fullmatch(x)]
        tail = f"{pre} " + (people[-1] if people else head.split()[-1])
    else:
        tail = " ".join(w[-2:]) if len(w) > 2 else head
        if '"' in head or _TAIL_KEEP.search(head):
            tail = head
    art = ""
    if not (_NUM_WORD.match(head) or head.split()[-1].endswith("s") or '"' in head):
        art = ("an " if _AN.match(head) else "a ") + head
    return head, tail, art


def short_row(row, caption):
    """The design row as trained: a row of five words or fewer goes through the short-caption rules."""
    if row and len(row.replace(",", " ").split()) <= 5:
        h = short_captions(row, context=caption)[0]
        return h or row
    return row


def all_strings(records, extra=(), template=True):
    """Every string a run can look up for these records, entry 0 the empty string (the unconditional prompt):
    full captions, design rows, short forms and the mirrored form of each, prefixed by the record's size template;
    `extra` prompts (sample sheets) are prefixed by the 32 px template."""
    s = set()
    for r in records:
        full = prompt(r["row"], r["cell"])
        for t in (full, r["row"], short_row(r["row"], full), *short_captions(full)):
            if not t:
                continue
            s.add(templated(r, t) if template else t)
            m = mirror_text(t)
            if m != t:
                s.add(templated(r, m) if template else m)
    s.update((size_template(32) + e if e else e) if template else e for e in extra)
    s.discard("")
    return [""] + sorted(s)


def load_variants(folder, path=""):
    """caption -> [reordered variant, ...] from <data>/reorder_variants.jsonl (lines {"caption", "variants"});
    {} when there is none."""
    p = Path(path) if path else Path(folder) / REORDER_FILE
    out = {}
    if p.exists():
        with open(p) as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    out[d["caption"]] = d["variants"]
    return out


def variant_strings(records, table, template=True):
    """Every string a reordered-caption draw can use: each record's variants and their mirrored forms."""
    s = {}
    for r in records:
        for v in table.get(prompt(r["row"], r["cell"]), ()):
            for t in (v, mirror_text(v)):
                s[templated(r, t) if template else t] = None
    s.pop("", None)
    return list(s)


# --- reading ------------------------------------------------------------------------------------------
def is_pack(folder):
    return (Path(folder) / "pack_32.npz").exists() and (Path(folder) / "sprites.jsonl").exists()


def read_records(folder):
    """A pack's sprites.jsonl: line n describes sprite n."""
    with open(Path(folder) / "sprites.jsonl") as fh:
        recs = [json.loads(line) for line in fh]
    for i, r in enumerate(recs):
        r.setdefault("n", i)
    return recs


def read_sprite_folder(folder, max_errors=10, size=32):
    """A sprite folder -> (records, rgba uint8 [N, size, size, 4]). Every file is checked first; all problems found
    (up to max_errors) are reported together: wrong size, no transparency channel, missing or empty caption."""
    from PIL import Image
    folder = Path(folder)
    if not folder.is_dir():
        raise DataError(f"{folder}: not a folder")
    meta = {}
    if (folder / "captions.jsonl").exists():
        for k, line in enumerate(open(folder / "captions.jsonl"), 1):
            if line.strip():
                try:
                    r = json.loads(line)
                    meta[r["file"]] = r
                except (ValueError, KeyError, TypeError):
                    raise DataError(f'{folder / "captions.jsonl"} line {k}: expected a JSON object with "file" and "caption"')
    files = sorted(folder.glob("*.png"))
    if not files:
        raise DataError(f"{folder}: no .png files (expected {size}x{size} RGBA sprites with captions, or a pack made by build_pack.py)")
    errors, records, images = [], [], []
    for p in files:
        m = meta.get(p.name, {})
        text = m.get("caption")
        if text is None and p.with_suffix(".txt").exists():
            text = p.with_suffix(".txt").read_text()
        text = (text or "").strip()
        if not text:
            errors.append(f"{p.name}: no caption (add it to captions.jsonl or {p.with_suffix('.txt').name})")
            continue
        try:
            im = Image.open(p)
            im.load()
        except Exception as e:  # noqa: BLE001
            errors.append(f"{p.name}: not a readable PNG ({e})")
            continue
        if im.size != (size, size):
            errors.append(f"{p.name}: {im.size[0]}x{im.size[1]}; sprites are {size}x{size} (use native {size} px art: downscaled images teach blurry pixels)")
            continue
        if not (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
            errors.append(f"{p.name}: mode {im.mode} has no transparency; sprites are RGBA with a transparent background")
            continue
        a = np.asarray(im.convert("RGBA"))
        if not (a[..., 3] > 127).any():
            errors.append(f"{p.name}: fully transparent")
            continue
        row = (m.get("row") or text.split(",")[0]).strip()
        rec = {"id": m.get("id", p.stem), "file": p.name, "row": row, "cell": text,
               "design": str(m["design"]) if m.get("design") not in (None, "") else f"sprite:{p.stem}",
               "has_design": m.get("design") not in (None, ""), "flip": bool(m.get("flip", True)),
               "source": str(m.get("source", "")), "native": int(m.get("native", 32)), "n": len(records)}
        if m.get("split"):
            if m["split"] not in SPLITS:
                errors.append(f'{p.name}: split "{m["split"]}" is not one of {", ".join(SPLITS)}')
                continue
            rec["split"] = m["split"]
        records.append(rec)
        images.append(a)
    if errors:
        more = f"\n  ... and more ({len(files)} files checked)" if len(errors) > max_errors else ""
        raise DataError(f"{folder}: {len(errors)} of {len(files)} sprites have problems:\n  " + "\n  ".join(errors[:max_errors]) + more)
    return records, np.stack(images)


def _order(key, seed):
    return hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()


def assign_splits(records, seed=0, holdout=0.02, min_designs=20):
    """Give every record a split, in place, unless the data already has them. Whole designs are held out
    (holdout_design: `holdout` of the designs, at least 4, at most 1,000); where designs have several sprites, one
    sprite each of a few more designs is held out too (holdout_sprite). The choice depends only on `seed` and the
    design ids / sprite ids, never on file order. Returns the counts per split."""
    if any("split" in r for r in records):
        if not all("split" in r for r in records):
            raise DataError('some records have a "split" and some do not: give all of them one, or none')
    elif holdout <= 0:
        for r in records:
            r["split"] = "train"
    else:
        designs = {}
        for r in records:
            designs.setdefault(r["design"], []).append(r)
        if len(designs) < min_designs:
            raise DataError(f"too little data for a held-out split: {len(designs)} designs ({len(records)} sprites), "
                            f"need at least {min_designs}. Add sprites, or pass --holdout 0 to train without held-out evals")
        names = sorted(designs, key=lambda d: _order(d, seed))
        k = min(1000, max(4, round(holdout * len(names))))
        held = set(names[:k])
        multi = [d for d in names[k:] if len(designs[d]) >= 3][:min(200, k)]
        for r in records:
            r["split"] = "holdout_design" if r["design"] in held else "train"
        for d in multi:
            min(designs[d], key=lambda r: _order(r.get("id", r["n"]), seed))["split"] = "holdout_sprite"
    out = {k: sum(r["split"] == k for r in records) for k in SPLITS}
    if not out["train"]:
        raise DataError("no training sprites: every record is held out")
    return out


class Pack:
    """All sprites on one device; batch(ids) builds them in [-1, 1]: RGB 0 under transparency, alpha +1 / -1.
    Built from a pack folder (indexed colour) or from an RGBA uint8 array [N, 32, 32, 4] (alpha > 127 is opaque)."""

    def __init__(self, folder=None, device="cpu", rgba=None):
        self.index = self.rgba = None
        if rgba is not None:
            self.rgba = torch.from_numpy(np.ascontiguousarray(rgba)).to(device)
            self.n = len(self.rgba)
            return
        z = np.load(Path(folder) / "pack_32.npz")
        self.index = torch.from_numpy(z["index"]).to(device)
        pal = np.concatenate([np.zeros((len(z["palette"]), 1, 3), np.uint8), z["palette"]], 1)
        self.palette = torch.from_numpy(pal).to(device)                      # [N, 256, 3], entry 0 unused
        self.n = len(self.index)

    def rgba_u8(self, ids):
        """(rgb [B, 32, 32, 3] integer, opaque [B, 32, 32] bool)."""
        if self.rgba is not None:
            x = self.rgba[ids]
            return x[..., :3].long(), x[..., 3] > 127
        idx = self.index[ids].long()
        rgb = torch.gather(self.palette[ids].long(), 1, idx.flatten(1)[..., None].expand(-1, -1, 3))
        return rgb.view(len(ids), 32, 32, 3), idx > 0

    def batch(self, ids, flip=None):
        rgb, opaque = self.rgba_u8(ids)
        x = rgb.float().permute(0, 3, 1, 2) / 127.5 - 1.0
        op = opaque[:, None].float()
        x = torch.cat([x * op, op * 2 - 1], 1)
        if flip is not None:
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        return x


def load_data(path, device="cpu", seed=0, holdout=0.02, size=32):
    """(records, Pack, info) from a pack or a sprite folder; a folder gets its held-out split here (assign_splits)."""
    if is_pack(path):
        if size != 32:
            raise DataError(f"{path}: packs hold 32x32 sprites; give --size {size} a folder of {size}x{size} PNGs")
        records = read_records(path)
        pack = Pack(path, device)
        if pack.n != len(records):
            raise DataError(f"{path}: pack_32.npz holds {pack.n} sprites, sprites.jsonl {len(records)} lines")
        kind = "pack"
    else:
        records, rgba = read_sprite_folder(path, size=size)
        pack = Pack(device=device, rgba=rgba)
        kind = "folder"
    counts = assign_splits(records, seed, holdout)
    designs = {r["design"] for r in records if r["split"] == "train"}
    return records, pack, {"kind": kind, "sprites": len(records), "splits": counts, "train_designs": len(designs)}


def write_pack(out, records, rgba):
    """Write a pack: indexed colour (a palette of up to 255 colours per sprite) plus sprites.jsonl."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = len(records)
    index = np.zeros((n, 32, 32), np.uint8)
    palette = np.zeros((n, 255, 3), np.uint8)
    for i, a in enumerate(rgba):
        vis = a[..., 3] > 127
        colours, inverse = np.unique(a[vis][:, :3], axis=0, return_inverse=True)
        if len(colours) > 255:
            raise DataError(f"{records[i].get('file', i)}: {len(colours)} colours; a pack sprite holds at most 255 "
                            "(pixel art rarely passes 64: is this a photo or a painted image?)")
        index[i][vis] = inverse.ravel() + 1
        palette[i, :len(colours)] = colours
    np.savez_compressed(out / "pack_32.npz", index=index, palette=palette)
    with open(out / "sprites.jsonl", "w") as fh:
        for i, r in enumerate(records):
            fh.write(json.dumps({**r, "n": i}) + "\n")


# --- tensors ------------------------------------------------------------------------------------------
def decode(x):
    """Model output [B, 4, 32, 32] in [-1, 1] -> uint8 RGBA [B, 32, 32, 4] with binary alpha."""
    x = x.float().clamp(-1, 1)
    rgb = ((x[:, :3] + 1) * 127.5).round().clamp(0, 255)
    opaque = x[:, 3] > 0
    return torch.cat([rgb * opaque[:, None], (opaque.float() * 255)[:, None]], 1).permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy()


def channel_weights(x0):
    """Loss weights: RGB 0.15 background / 1.0 sprite / +0.5 on the silhouette ring; alpha 1 + 1 on the ring."""
    fg = (x0[:, 3:4] > 0).float()
    p = F.pad(fg, (1, 1, 1, 1))
    edge = (F.max_pool2d(p, 3, 1) + F.max_pool2d(-p, 3, 1)).clamp(0, 1)
    rgb = 0.15 * (1 - fg) + fg + 0.5 * edge
    return torch.cat([rgb.expand(-1, 3, -1, -1), 1 + edge], 1)
