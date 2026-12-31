"""Evaluation probes for train_model.py --probes / --term-probe (ported from the d62-1211 beta trainer).

1. `PAIRS`: two-object prompts "a {A} {creature} with a {B} {object} {place}" in both colour orders.
   Scored from pixels: the object sits on top, so the top third of the sprite's opaque box should
   hold more B than A and the rest more A than B. `score_binding` counts samples where both hold.
2. `swaps(records)`: held-out captions with one colour word replaced (colour use) and captions with
   two different colour words exchanged (word order / binding). The model's flow loss on the true
   caption should be lower than on the edited one.
3. `term_swaps(records)`: held-out captions with one clothing / anatomy / object term replaced by its
   pair from `TERM_PAIRS` (bra -> bikini top, nude -> topless, ...). Same scoring as 2. Opt-in
   (`train_model.py --term-probe`; train_model.py and build_text_cache.py add the extra strings to the cache).
"""
import random
import re

import numpy as np

COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white",
           "grey", "gold", "silver", "teal"]
COLOUR_RE = re.compile(r"\b(" + "|".join(COLOURS) + r")\b")

PAIRS = [  # creature, object, place, colour A (creature), colour B (object)
    ("slime", "hat", "on its head", "green", "blue"),
    ("crab", "hat", "on its head", "red", "purple"),
    ("frog", "crown", "on its head", "green", "red"),
    ("mushroom", "star", "on top", "red", "yellow"),
    ("cat", "hat", "on its head", "orange", "blue"),
    ("ghost", "crown", "on its head", "blue", "yellow"),
    ("bear", "bow", "on its head", "purple", "yellow"),
    ("chicken", "helmet", "on its head", "yellow", "green"),
]
ACCEPT = ["a mudcrab with a purple X on its head", "a mudcrab with a purple hat on its head",
          "a skeleton holding a green sword", "a knight with a red shield", "a white cat with a black hat",
          "a black cat with a white hat", "a purple potion bottle with a gold cork",
          "a gold potion bottle with a purple cork", "a red crab", "a purple X"]


# Structure probes (scores improved last run while the model got worse, so runs are judged by eye):
# the 72k model's known failures -- straight square shapes, counted parts, views and facing -- drawn every
# --images-every steps into structure_STEP.png, 8 seeds per prompt, for side-by-side judging across checkpoints.
STRUCTURE = ["domino tile, front view, upright rectangle split by a line, three pips above and four pips below",
             "domino tile, side view, lying flat, two pips on the left and five pips on the right",
             "six-sided die, front view, face showing five pips", "playing card, front view, five of hearts",
             "wooden crate, front view, a square box with three horizontal planks",
             "small house, front view, one door and two windows, red roof",
             "red crab, side view, two claws raised, six legs", "open hand, front view, five fingers spread apart",
             "cat face, front view, two eyes, two ears and a small nose", "spider face with eight eyes",
             "knight in armour, back view, standing", "knight in armour, side view, facing left, walking",
             "knight in armour, side view, facing right, walking", "arrow pointing right",
             "woman with a sad face, front view", "burnt black steak"]


# Bare-name probes (short prompts are unreliable):
# 36 names (measured failures, fruit and plants, controls, thin and missing names, people, colour heads) and the
# 20 RPG items from a public tester's report, as the bare name and "a/an <name>", plus the tester's sentences.
# Drawn every eval into bare_STEP.png, 4 seeds per prompt, judged by eye.
BARE_NAMES = ["pineapple", "lemon", "pine tree", "autumn leaf", "bananas", "grapes", "carrot", "avocado", "cherries",
              "palm tree", "red rose", "tulips", "clover", "bonsai", "knight", "bed", "lantern", "octopus", "guitar",
              "helicopter", "burger", "tabby cat", "duckling", "ladybug", "longsword", "warhammer", "quiver",
              "poison vial", "dairy cow", "ruby ring", "magic scroll", "woman", "man", "old man", "red spellbook",
              "orange fox"]
RPG_ITEMS = ["axe", "shield", "helmet", "boots", "coin", "scroll", "apple", "ring", "gold ingot", "poison potion", "sword",
             "health potion", "mana potion", "stamina potion", "magic crystal", "bow", "dagger", "staff", "leather",
             "iron ore"]
RPG_SENTENCES = ["a red health potion in a glass bottle",
                 "steel longsword with a leather-wrapped grip and a gold crossguard, pointing up-right",
                 "grey iron ore rock with brown rust spots and a few small chips, single boulder, three-quarter view",
                 "rolled brown leather hide tied with a dark strap, cylinder with a visible spiral end, side view"]


def _a(x):
    return x if x.endswith("s") and x not in ("boots",) else ("an " if x[0] in "aeiou" else "a ") + x


BARE = BARE_NAMES + RPG_ITEMS + [_a(x) for x in RPG_ITEMS if not x.endswith("s")] + RPG_SENTENCES

# Terms that must stay distinct for the nude / clothed people sprites, then garments, armour and props.
# From the dual captions; a pair is only probed in the direction(s)
# whose source term occurs in the held-out captions. No names, no booru tags.
TERM_PAIRS = [
    ("bra", "bikini top"), ("thong", "briefs"), ("nude", "topless"), ("bikini bottom", "briefs"),
    ("thong", "bikini bottom"), ("loincloth", "briefs"), ("loincloth", "skirt"), ("bra", "corset"),
    ("corset", "bodice"), ("crop top", "bra"), ("crop top", "blouse"), ("underwear", "lingerie"),
    ("leotard", "bikini"), ("stockings", "leggings"), ("stockings", "boots"), ("skirt", "shorts"),
    ("dress", "robe"), ("tunic", "shirt"), ("cloak", "cape"), ("gauntlets", "gloves"),
    ("greaves", "boots"), ("pauldrons", "gauntlets"), ("breastplate", "bra"), ("undergarments", "armour"),
    ("nude", "clothed"), ("nude", "naked"), ("topless", "shirtless"), ("bare breasts", "bra"),
    ("bare breasts", "bare chest"), ("breasts", "chest"), ("nipples", "breasts"), ("buttocks", "thighs"),
    ("buttocks", "back"), ("pubic hair", "briefs"), ("groin", "belly"), ("cleavage", "breasts"),
    ("midriff", "belly"), ("katana", "scimitar"), ("longsword", "lance"), ("pistol", "raygun"),
    ("whip", "rope"), ("washtub", "barrel"),
    # explicit anatomy (clinical words); probed once the captions use them
    ("penis", "vagina"), ("penis", "vulva"), ("vulva", "vagina"), ("labia", "vulva"), ("testicles", "scrotum"),
    ("scrotum", "penis"), ("nipples", "areolae"), ("anus", "buttocks"), ("vulva", "pubic hair"),
    ("penis", "pubic hair"), ("erect penis", "flaccid penis"), ("erect", "flaccid"), ("penis", "briefs"),
    ("vulva", "thong"), ("nude male", "nude female"), ("nude man", "nude woman"),
]


def _word(term):
    return re.compile(r"(?<![A-Za-z\-])" + re.escape(term) + r"(?![A-Za-z\-])")


def term_swaps(records, pairs=TERM_PAIRS, per_direction=40, seed=0, splits=("holdout_design", "holdout_sprite")):
    """[(true caption, edited caption, sprite n, term in the caption, term swapped in)].
    A caption is used for a pair only if it holds the source term and not the target (so the edit is
    wrong for that sprite, not a second true statement). At most `per_direction` rows per (a -> b)."""
    from solstice_data import prompt
    rng = random.Random(seed)
    held = [r for r in records if r["split"] in splits]
    rng.shuffle(held)
    rows = []
    for x, y in pairs:
        for a, b in ((x, y), (y, x)):
            pa, pb, k = _word(a), _word(b), 0
            for r in held:
                p = prompt(r["row"], r["cell"])
                # "bare breasts" -> "bra" must not fire inside a caption that already says bra, and
                # "bikini bottom" must not match inside "bikini bottoms"
                if pa.search(p) and not pb.search(p):
                    rows.append((p, pa.sub(b, p, count=1), r["n"], a, b))
                    k += 1
                    if k >= per_direction:
                        break
    return rows


def pair_prompts():
    out = []
    for cr, ob, pl, a, b in PAIRS:
        out.append((f"a {a} {cr} with a {b} {ob} {pl}", a, b))
        out.append((f"a {b} {cr} with a {a} {ob} {pl}", b, a))
    return out


def probe_strings(records=None, terms=False):
    s = [p for p, _, _ in pair_prompts()] + ACCEPT + STRUCTURE + BARE
    if records is not None:
        for kind, rows in swaps(records).items():
            for true, edit, _ in rows:
                s += [true, edit]
        if terms:
            for true, edit, _, _, _ in term_swaps(records):
                s += [true, edit]
    return s


def swaps(records, limit=600, seed=0):
    from solstice_data import prompt
    rng = random.Random(seed)
    held = [r for r in records if r["split"] in ("holdout_design", "holdout_sprite")]
    rng.shuffle(held)
    one, two = [], []
    for r in held:
        p = prompt(r["row"], r["cell"])
        cols = COLOUR_RE.findall(p)
        if cols and len(one) < limit:
            c = cols[0]
            new = rng.choice([x for x in COLOURS if x != c and x not in cols])
            one.append((p, COLOUR_RE.sub(lambda m, c=c: new if m.group(0) == c else m.group(0), p, count=0), r["n"]))
        distinct = list(dict.fromkeys(cols))
        if len(distinct) >= 2 and len(two) < limit:
            a, b = distinct[:2]
            edit = COLOUR_RE.sub(lambda m: b if m.group(0) == a else (a if m.group(0) == b else m.group(0)), p)
            if edit != p:
                two.append((p, edit, r["n"]))
    return {"colour": one, "order": two}


# --- pixel colour classes ------------------------------------------------------------------------
def colour_class(rgb):
    """rgb uint8 [...,3] -> class index into COLOURS (-1 = unclassified)."""
    x = rgb.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.zeros_like(mx)
    m = d > 1e-6
    hr = ((g - b) / np.maximum(d, 1e-6)) % 6
    hg = (b - r) / np.maximum(d, 1e-6) + 2
    hb = (r - g) / np.maximum(d, 1e-6) + 4
    h = np.where(mx == r, hr, np.where(mx == g, hg, hb)) * 60
    h = np.where(m, h, 0)
    out = np.full(mx.shape, -1)
    chrom = (s > 0.3) & (mx > 0.25)
    name = lambda n: COLOURS.index(n)  # noqa: E731
    out[chrom & ((h < 15) | (h >= 340))] = name("red")
    out[chrom & (h >= 15) & (h < 40)] = name("orange")
    out[chrom & (h >= 40) & (h < 70)] = name("yellow")
    out[chrom & (h >= 70) & (h < 165)] = name("green")
    out[chrom & (h >= 165) & (h < 255)] = name("blue")
    out[chrom & (h >= 255) & (h < 300)] = name("purple")
    out[chrom & (h >= 300) & (h < 340)] = name("pink")
    # brown = dark orange/red; gold counted as yellow
    out[chrom & (h >= 10) & (h < 45) & (mx < 0.6)] = name("brown")
    return out


def score_binding(rgba, a, b):
    """rgba [32,32,4] uint8. Returns (bound, a_share_total, b_share_total)."""
    op = rgba[..., 3] > 0
    if op.sum() < 8:
        return False, 0.0, 0.0
    ys = np.where(op.any(1))[0]
    top, bot = ys.min(), ys.max()
    cut = top + max(1, (bot - top + 1) // 3)
    cls = colour_class(rgba[..., :3])
    ia, ib = COLOURS.index(a), COLOURS.index(b)
    # yellow vs gold, brown vs orange: count them together
    def share(region, i):
        n = (op & region).sum()
        return ((cls == i) & op & region).sum() / max(n, 1)
    rows = np.arange(32)[:, None] < cut
    upper, lower = np.broadcast_to(rows, op.shape), np.broadcast_to(~rows, op.shape)
    ok = share(upper, ib) > share(upper, ia) and share(lower, ia) > share(lower, ib) and share(upper, ib) > 0.05
    full = np.ones_like(op)
    return bool(ok), float(share(full, ia)), float(share(full, ib))


# --- pixel statistics (logged for comparison only, never an objective) ---------------------------------
def pixel_stats(sprites):
    """Pixel-art statistics of generated RGBA uint8 sprites (medians), as the converter judging measures them:
    dark edge = share of silhouette-edge pixels darker than luminance 80; isolated = share of opaque pixels unlike
    all 4 neighbours; cell colours = mean distinct colours per 2x2 cell. Logged for comparison only."""
    dark, iso, cell = [], [], []
    for x in sprites:
        a = x[..., 3] > 0
        if a.sum() < 8:
            continue
        rgb = x[..., :3].astype(np.int32)
        key = rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]
        key = np.where(a, key, -1)
        p = np.pad(a, 1)
        edge = a & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
        lum = rgb @ np.array([0.299, 0.587, 0.114])
        dark.append(float(((lum < 80) & edge).sum() / max(edge.sum(), 1)))
        k = np.pad(key, 1, constant_values=-2)
        same = (k[:-2, 1:-1] == key) | (k[2:, 1:-1] == key) | (k[1:-1, :-2] == key) | (k[1:-1, 2:] == key)
        iso.append(float((a & ~same).sum() / a.sum()))
        c = key.reshape(16, 2, 16, 2).transpose(0, 2, 1, 3).reshape(256, 4)
        occ = c.max(1) >= 0
        cell.append(float(np.mean([len(set(r[r >= 0])) for r in c[occ]])) if occ.any() else 0.0)
    med = lambda v: float(np.median(v)) if v else float("nan")
    return {"edge_dark_frac": med(dark), "isolated_frac": med(iso), "cell_colours": med(cell)}
