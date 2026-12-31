"""Showcase sheet for any Solstice release: 36 sprites in a 12 x 3 grid, one fixed seed per prompt (nothing is
cherry-picked), guidance 4, binary alpha, 4x nearest-neighbour. Run it with each new model version:

    python showcase.py pytorch/d62-1224/student-20-step.safetensors --out images/showcase-d62-1224-s20.png
    python showcase.py onnx/d62-1224/student-20-step/fp32.onnx --prompts nyx --out showcase-nyx.png

--prompts caption (default): the 36 subjects written the way the training captions are (subject, colours and
materials, parts, pose, view, facing or pointing). --prompts nyx: the prompts of the r80-1202 showcase, which
followed Nyx-36M's banner. --prompts FILE: your own, one "Label | prompt" per line (12 per row; the sheet grows with
the row count; prompts/ holds the files behind the README's sheets). --lora FILE draws the sheet with a LoRA merged
into a teacher checkpoint, with its trigger put before every prompt.
Steps and sampler come from the checkpoint (a student uses its own Euler steps). The title names the release and the
model kind from the file's metadata; --title overrides it. Each sprite is also saved as a PNG next to the sheet.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).absolute().parent
# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))


def _font(bold, size):
    for p in (f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
              f"DejaVuSans{'-Bold' if bold else ''}.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


LABELS = ["Christmas Tree", "Golden Crown", "Dragon Sword", "Lavender Shield", "Haunted Armor", "Mana Potion",
          "Health Potion", "Battleaxe", "Poison Dagger", "Elven Bow", "Steel Helmet", "Golden Chalice",
          "Slime Monster", "Baby Dragon", "Shadow Wizard", "Skeleton Warrior", "Cool Cat", "Treasure Chest",
          "Crystal Ball", "Spooky Ghost", "Snowy Owl", "Arctic Fox", "Retro Robot", "Jack-o'-Lantern",
          "Ramen Bowl", "Grandfather Clock", "Red Armchair", "Starfighter", "Golden Key", "Pink Donut",
          "Tavern Mug", "Spellbook", "Campfire", "Arcade Cabinet", "Blue Diamond", "Christmas Gift"]
SEED, GUIDANCE = 42, 4.0
# NYX_PROMPTS=1: Nyx does not publish its
# banner prompts. Six are its config's benchmark prompts, verbatim (marked *); the other 30 describe what the Nyx banner
# sprite visibly shows (colour + object), written by eye from showcase_36m.png.
NYX = {"Christmas Tree": "green christmas tree with a gold star and red ornaments",
       "Golden Crown": "golden crown with rubies",                                  # *
       "Dragon Sword": "flaming dragon sword with a brown hilt",
       "Lavender Shield": "striped lavender shield",                                # *
       "Haunted Armor": "haunted scale mail",                                       # *
       "Mana Potion": "blue mana potion in a round glass flask with a cork",
       "Health Potion": "red health potion in a round glass flask with a cork",
       "Battleaxe": "steel battleaxe with a wooden handle",
       "Poison Dagger": "green poison dagger",
       "Elven Bow": "wooden elven bow",
       "Steel Helmet": "steel knight helmet with white wings",
       "Golden Chalice": "golden chalice",
       "Slime Monster": "green slime monster",
       "Baby Dragon": "small red baby dragon",
       "Shadow Wizard": "old wizard with a white beard in a purple robe and pointed hat with a staff",
       "Skeleton Warrior": "skeleton warrior with a sword and a dark cape",
       "Cool Cat": "orange cat wearing black sunglasses",
       "Treasure Chest": "golden treasure chest",
       "Crystal Ball": "crystal ball on a bronze stand",
       "Spooky Ghost": "white spooky ghost",
       "Snowy Owl": "white snowy owl",
       "Arctic Fox": "orange fox sitting with a white chest",
       "Retro Robot": "small grey retro robot with an antenna",
       "Jack-o'-Lantern": "carved orange jack-o'-lantern pumpkin",
       "Ramen Bowl": "steaming bowl of ramen",                                      # *
       "Grandfather Clock": "wooden grandfather clock",
       "Red Armchair": "red armchair",                                              # *
       "Starfighter": "white starfighter spaceship with a blue cockpit",
       "Golden Key": "golden key",
       "Pink Donut": "pink frosted donut with sprinkles",
       "Tavern Mug": "wooden tavern mug of foaming beer",
       "Spellbook": "brown leather spellbook with a gold emblem",
       "Campfire": "campfire with burning logs",
       "Arcade Cabinet": "red arcade cabinet",
       "Blue Diamond": "blue diamond",
       "Christmas Gift": "gold wrapped christmas gift box with a bow"}


# CAPTION_PROMPTS=1: the same
# 36 subjects written the way our training captions are (docs/caption-rules.md): subject -> colours and materials ->
# parts with real counts -> pose -> view -> facing or pointing; plain words, 8-25 words, no booru, no brand names.
CAPTION = {
    "Christmas Tree": "green christmas tree with a gold star on top, red and gold ornaments and a brown trunk, front view",
    "Golden Crown": "gold crown with five points and red gems set in the band, front view",
    "Dragon Sword": "steel sword with a flaming orange blade, a brown leather grip and a gold dragon-head crossguard, pointing up-right",
    "Lavender Shield": "round shield with lavender and white stripes, a dark iron rim and a central boss, front view",
    "Haunted Armor": "empty suit of dark grey scale armour with glowing green eyes inside the helmet, standing, front view",
    "Mana Potion": "round glass flask of glowing blue liquid with a cork stopper and a white shine on the glass, front view",
    "Health Potion": "round glass flask of red liquid with a cork stopper and a white shine on the glass, front view",
    "Battleaxe": "steel battleaxe with a curved double blade and a long wooden handle wrapped in brown leather, pointing up-right",
    "Poison Dagger": "short steel dagger with a dripping green blade and a black grip, pointing up-right",
    "Elven Bow": "curved wooden longbow with gold leaf carvings and a pale string, upright, string on the left",
    "Steel Helmet": "steel knight helmet with a closed visor and two white wings on the sides, three-quarter view, facing front-left",
    "Golden Chalice": "gold chalice with a wide cup, a thin stem and red gems around the rim, front view",
    "Slime Monster": "round green slime monster with two black eyes and a wide smile, a white shine on top, front view",
    "Baby Dragon": "young red dragon with small wings, a cream belly and short horns, sitting, three-quarter view, facing front-left",
    "Shadow Wizard": "elderly wizard with a long white beard, a purple robe and pointed hat, holding a wooden staff, front view",
    "Skeleton Warrior": "skeleton warrior with a rusty sword, a round wooden shield and a torn dark cape, standing, side view, facing left",
    "Cool Cat": "orange cat wearing black sunglasses, sitting, front view, facing the viewer",
    "Treasure Chest": "wooden treasure chest with gold bands, open and full of gold coins, three-quarter view, facing front-left",
    "Crystal Ball": "clear crystal ball with a purple glow inside, on a bronze stand with three feet, front view",
    "Spooky Ghost": "white ghost with a wavy tail, two black eyes and an open mouth, floating, front view",
    "Snowy Owl": "white owl with black flecks and yellow eyes, perched, front view, facing the viewer",
    "Arctic Fox": "white fox with a fluffy tail and dark eyes, sitting, side view, facing left",
    "Retro Robot": "grey boxy robot with an antenna, round blue eyes and red buttons on its chest, standing, front view",
    "Jack-o'-Lantern": "orange carved pumpkin with a glowing face, triangle eyes and a jagged grin, a green stem, front view",
    "Ramen Bowl": "white bowl of ramen with noodles, a halved egg, green onions and steam rising, front view",
    "Grandfather Clock": "tall wooden grandfather clock with a white clock face and a gold pendulum, front view",
    "Red Armchair": "red velvet armchair with rolled arms and short wooden legs, three-quarter view, facing front-left",
    "Starfighter": "white starfighter spaceship with a blue cockpit, red stripes and two engines, pointing up-right",
    "Golden Key": "gold key with a round bow and a toothed bit, diagonal, pointing down-right",
    "Pink Donut": "round donut with pink frosting and colourful sprinkles, front view",
    "Tavern Mug": "wooden mug with iron bands and a handle, full of foaming beer, side view, handle on the right",
    "Spellbook": "brown leather spellbook with a gold emblem on the cover and a red ribbon bookmark, closed, front view",
    "Campfire": "campfire with crossed brown logs, orange and yellow flames and a ring of grey stones, front view",
    "Arcade Cabinet": "red arcade cabinet with a glowing blue screen, a joystick and two buttons, three-quarter view, facing front-left",
    "Blue Diamond": "faceted blue diamond with a white shine, front view",
    "Christmas Gift": "gift box wrapped in gold paper with a red ribbon and a red bow on top, front view",
}


def prompt(label):
    import os
    if os.environ.get("NYX_PROMPTS"):
        return NYX[label]
    if os.environ.get("CAPTION_PROMPTS"):
        return CAPTION[label]
    return "a " + label.lower()


def render(sprites, out, title, subtitle):
    BG, CARD, EDGE, INK, MUTE = (17, 21, 33), (27, 32, 48), (44, 50, 70), (236, 239, 246), (140, 148, 170)
    rows = max(1, -(-len(sprites) // 12))       # 36 sprites -> 3 rows (624 px, as before); 12 -> 1 row
    W, H = 1812, 104 + rows * 170 + 10
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    bold = _font(True, 21)
    small = _font(False, 14)
    label_f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    icon = sprites[0].resize((64, 64), Image.NEAREST)
    im.paste(icon, (24, 18), icon)
    dr.text((104, 28), title, font=bold, fill=INK)
    dr.text((104, 58), subtitle, font=small, fill=MUTE)
    x0, y0, cw, ch, gap = 24, 104, 136, 156, 12
    for i, (spr, lab) in enumerate(zip(sprites, LABELS)):
        x, y = x0 + (i % 12) * (cw + gap), y0 + (i // 12) * (ch + 14)
        dr.rectangle([x, y, x + cw - 1, y + ch - 1], fill=CARD, outline=EDGE)
        cell = Image.new("RGB", (128, 128), CARD)   # dark checkerboard under the sprite, as in the reference
        cd = ImageDraw.Draw(cell)
        for cy in range(0, 128, 8):
            for cx in range(0, 128, 8):
                if (cx // 8 + cy // 8) % 2:
                    cd.rectangle([cx, cy, cx + 7, cy + 7], fill=(31, 36, 53))
        big = spr.resize((128, 128), Image.NEAREST)
        cell.paste(big, (0, 0), big)
        im.paste(cell, (x + 4, y + 4))
        tw = dr.textlength(lab, font=label_f)
        dr.text((x + (cw - tw) / 2, y + ch - 20), lab, font=label_f, fill=INK)
    im.save(out)


def describe(path):
    """(title, subtitle) from the checkpoint's metadata or path."""
    path = Path(path)
    kind, release, steps = "model", path.parent.name, None
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        release = meta.get("checkpoint", release)
        kind = meta.get("model_kind", kind)
        steps = meta.get("sampling_steps")
    stem = path.stem if path.suffix == ".safetensors" else path.parent.name
    name = {"teacher": "Teacher", "guidance": "Guidance Model"}.get(kind) or stem.replace("-", " ").title()
    if steps and kind == "student":
        name = f"{steps}-Step Student"
    fmt = "ONNX " + path.stem if path.suffix == ".onnx" else "PyTorch"
    return f"Solstice 62M {release} • Native 32×32 RGBA • {name} ({fmt})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from solstice_hub import checkpoint_arg
    ap.add_argument("checkpoint", type=checkpoint_arg, help=".safetensors or .onnx model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompts", default="caption", help="caption | nyx | FILE with 'Label | prompt' lines")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--guidance", type=float, default=GUIDANCE)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--title", default="")
    ap.add_argument("--lora", type=Path, default=None, help="a LoRA .safetensors (teacher checkpoints only)")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--trigger", default=None, help="put before every prompt (default: the LoRA's own trigger)")
    a = ap.parse_args()
    import generate as g
    if a.prompts == "caption":
        items = [(l, CAPTION[l]) for l in LABELS]
    elif a.prompts == "nyx":
        items = [(l, NYX[l]) for l in LABELS]
    else:
        items = [tuple(x.strip() for x in line.split("|", 1)) for line in open(a.prompts) if "|" in line]
    device = g.resolve_device(a.device)
    ck = str(a.checkpoint)
    if a.lora and ck.endswith(".onnx"):
        raise SystemExit("LoRAs apply to .safetensors teacher checkpoints, not ONNX exports")
    backend = (g.OnnxBackend(a.checkpoint, device) if ck.endswith(".onnx")
               else g.TorchBackend(a.checkpoint, device, a.lora, a.lora_strength))
    if a.lora:
        from safetensors import safe_open
        with safe_open(str(a.lora), framework="pt") as f:
            trigger = a.trigger if a.trigger is not None else (f.metadata() or {}).get("trigger", "")
        if trigger:
            items = [(lab, f"{trigger}, {text}") for lab, text in items]
    enc = g.TextEncoder(g.TEXT_ENCODER, device)
    sprites = []
    for lab, text in items:
        cond, uncond = enc.encode(text)
        x = g.sample(backend, cond, uncond, backend.steps, a.guidance, a.seed, backend.sampler)
        sprites.append(g.to_image(x))
        print(lab, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for (lab, _), s in zip(items, sprites):
        s.save(a.out.parent / f"{lab.lower().replace(' ', '_').replace(chr(39), '')}.png")
    LABELS[:] = [lab for lab, _ in items]   # render() labels the grid from LABELS
    render(sprites, str(a.out), a.title or describe(a.checkpoint),
           f"{len(sprites)} sprites • {backend.steps} {backend.sampler.title()} steps, guidance {a.guidance} • "
           f"seed {a.seed}, not cherry-picked • Binary Alpha Transparency"
           + (f" • LoRA strength {a.lora_strength:g}" if a.lora else "")
           + (f" • prompts: {a.prompts}" if a.prompts in ("caption", "nyx") else ""))
    print("showcase", a.out)


if __name__ == "__main__":
    main()
