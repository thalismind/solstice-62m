"""The test behind README.md: a source sprite is redrawn in eight materials after its map, by the fixed guide and by nets.

    python research/controlnet/evaluate_controlnet.py table                      # README.md's tables, strict and tolerant, from our scores (CPU)
    python research/controlnet/evaluate_controlnet.py score --kind edge          # score our drawings again (Turbo: 1 of the 4 seeds)
    python research/controlnet/evaluate_controlnet.py draw --control my-edge-1.safetensors my-edge-2.safetensors --strength 0.6 \\
        --out my-test/turbo                                           # the same test for your own nets; then score, then table

`score` needs `transformers` and downloads SigLIP. A folder of drawings has one PNG per method: a row per subject, and in it
the materials from left to right, each with its seeds. `source.png` has the sprites that the maps are taken from.
"""
import argparse
import sys
from pathlib import Path

import controlnet as C
import maps as M
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "factorized-diffusion"))
import generate as G  # noqa: E402
from guides import Hold, retexture  # noqa: E402

HERE = Path(__file__).resolve().parent
SUBJECTS = [(name, view) for view_names in (
    "owl, front view; turtle, side view; wolf, side view; snake, side view",
    "wizard with a pointed hat, front view; farmer in overalls, front view; woman in a long dress, front view; skeleton warrior, front view",
    "axe, side view; bow, side view; hammer, side view; magic staff, side view",
    "castle tower, front view; windmill, front view; tent, front view; lighthouse, front view",
    "sailing ship, side view; train engine, side view; motorcycle, side view; hot air balloon, front view",
    "cactus, front view; cupcake, front view; apple, front view; sunflower, front view",
    "barrel, front view; backpack, front view; lantern, front view; armchair, three-quarter view",
) for name, view in (s.split(", ") for s in view_names.split("; "))]
MATERIALS = ["green emerald", "snow", "dark red brick", "rusty iron", "autumn leaves", "dark chocolate", "pink flowers", "blue water"]
REQUESTS = [(s, m) for s in range(len(SUBJECTS)) for m in range(len(MATERIALS))]
KINDS = ("edge", "depth", "segmentation", "scribble")
SIGLIP = "google/siglip-so400m-patch14-384"


def to_bytes(x):
    """[B, 4, 32, 32] in -1..1 -> uint8 [B, 32, 32, 4], clear or opaque."""
    opaque = x[:, 3:] > 0
    return torch.cat([((x[:, :3].float().clamp(-1, 1) + 1) * 127.5).round() * opaque, opaque * 255.0], 1).permute(0, 2, 3, 1).byte().cpu().numpy()


def to_sprites(rgba, device):
    x = torch.from_numpy(np.ascontiguousarray(rgba)).to(device).float().permute(0, 3, 1, 2) / 127.5 - 1
    opaque = x[:, 3:] > 0
    return torch.cat([x[:, :3] * opaque, opaque * 2.0 - 1], 1)


def save_sheet(path, rgba):
    """uint8 [224, seeds, 32, 32, 4]: a row per subject."""
    rows = rgba.reshape(len(SUBJECTS), -1, 32, 32, 4)
    Image.fromarray(rows.transpose(0, 2, 1, 3, 4).reshape(len(SUBJECTS) * 32, -1, 4)).save(path, optimize=True)


def load_sheet(path):
    with Image.open(path) as image:
        a = np.asarray(image.convert("RGBA"))
    a = a.reshape(len(SUBJECTS), 32, -1, 32, 4).transpose(0, 2, 1, 3, 4)
    return a.reshape(len(REQUESTS), -1, 32, 32, 4)


# --- the map score -------------------------------------------------------------------------------------------------------

def lines_shared(asked, drawn, reach):
    """F1 of two [B, 1, 32, 32] line drawings; a line counts as found if the other has one within `reach` pixels."""
    near = lambda v: F.max_pool2d(v, 2 * reach + 1, 1, reach)
    total = lambda v: v.sum((1, 2, 3))
    recall = total(asked * near(drawn)) / total(asked).clamp(min=1)
    precision = total(drawn * near(asked)) / total(drawn).clamp(min=1)
    return 2 * recall * precision / (recall + precision).clamp(min=1e-6)


def outline_score(asked, drawn):
    """F1 of the two outlines, with 1 pixel of tolerance. The tolerant success rule asks for more than 0.9."""
    ring = lambda rgba: M.outline(M.shape(to_sprites(rgba, "cpu")))
    return lines_shared(ring(asked), ring(drawn), 1).numpy()


def borders(regions):
    r = regions.float()[:, None]
    return ((F.pad((r[..., 1:] != r[..., :-1]).float(), (0, 1)) + F.pad((r[..., 1:, :] != r[..., :-1, :]).float(), (0, 0, 0, 1))) > 0).float()


def correlation(p, q):
    """Of two depth maps [B, 32, 32], on the pixels that both fill."""
    both = ((p > 0) & (q > 0)).float()
    count = both.sum((1, 2)).clamp(min=1)
    centred = [(v.float() - ((v * both).sum((1, 2)) / count)[:, None, None]) * both for v in (p, q)]
    return (centred[0] * centred[1]).sum((1, 2)) / ((centred[0] ** 2).sum((1, 2)) * (centred[1] ** 2).sum((1, 2))).sqrt().clamp(min=1e-6)


class Mapper:
    """One kind of map: what the net is given (`drawn`), what the score compares (`raw`), and the score."""

    def __init__(self, kind, device):
        self.kind, self.device, self.run = kind, device, None
        if kind in ("depth", "segmentation"):
            import estimate as E
            self.run = {"depth": E.Depth, "segmentation": E.Segmentation}[kind](E.MODELS[kind], device)

    def __call__(self, rgba):
        x = to_sprites(rgba, self.device)
        if self.run is None:
            drawn = {"edge": M.edge, "scribble": M.scribble}[self.kind](x)
            return drawn, drawn[:, :1]
        empty = np.zeros((32, 32), np.uint8)
        raw = torch.from_numpy(np.stack([self.run(p) if (p[..., 3] > 127).sum() > 8 else empty for p in rgba])).to(self.device)
        if self.kind == "segmentation":
            return M.region_colours(raw), raw
        return torch.cat([raw[:, None].float() / 255, M.shape(x), 0 * M.shape(x)], 1), raw

    def score(self, asked, drawn):
        if self.kind == "depth":
            return correlation(asked, drawn)
        if self.kind == "segmentation":
            return lines_shared(borders(asked), borders(drawn), 1)
        return lines_shared(asked, drawn, 0 if self.kind == "edge" else 1)


# --- the three commands --------------------------------------------------------------------------------------------------

@torch.inference_mode()
def draw(a):
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    steps = backend.steps if backend.guided else 30
    encoder = G.TextEncoder(a.text_encoder, device)
    nets = [C.load(backend.model, f) for f in a.control]
    if len({n.kind for n in nets}) != 1 or nets[0].kind == "pose":
        raise SystemExit("--control takes nets of one kind, and not pose")
    mapper, done = Mapper(nets[0].kind, device), {}
    jobs = [(i, k) for i in range(len(REQUESTS)) for k in range(a.seeds)]
    for start in range(0, len(jobs), a.batch):
        part = jobs[start:start + a.batch]
        named = [(*SUBJECTS[REQUESTS[i][0]], MATERIALS[REQUESTS[i][1]]) for i, _ in part]
        old, empty = encoder.encode_many([f"{s}, {v}" for s, v, _ in named])
        new, _ = encoder.encode_many([f"{s} made of {m}, {v}" for s, v, m in named])
        sample = lambda text, seeds, guide=None: G.sample(backend, text, empty, steps, 4.0, 0, backend.sampler, len(part), palette=guide, seeds=seeds)
        rgba = to_bytes(sample(old, [6000 + k for _, k in part]))
        source, asked = to_sprites(rgba, device), mapper(rgba)[0]
        noise = [990017 + 1000 * i + k for i, k in part]   # the same for every method, and unrelated to the source's
        drawn = {"source": rgba, "prompt": to_bytes(sample(new, noise))}
        for name, dark in (("guide", 0), ("guide-edge-kept", 2)):
            drawn[name] = to_bytes(sample(new, noise, Hold(lambda x, s, dark=dark: retexture(x, s, dark=dark), source)))
        for n, net in enumerate(nets, 1):
            net.map, net.strength = asked, a.strength
            drawn[f"{net.kind}-{n}"] = to_bytes(sample(new, noise))
            net.map = None
        for name, x in drawn.items():
            done.setdefault(name, []).append(x)
        print(f"{start + len(part)} of {len(jobs)}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, x in done.items():
        save_sheet(a.out / f"{name}.png", np.concatenate(x).reshape(len(REQUESTS), a.seeds, 32, 32, 4))


class Judge:
    """SigLIP: is this the right material of 8, and the right subject of 28?"""

    def __init__(self, device):
        from transformers import AutoModel, AutoProcessor
        self.device, self.dtype = device, torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(SIGLIP, dtype=self.dtype).to(device).eval()
        processor = AutoProcessor.from_pretrained(SIGLIP)
        words = lambda names: self.unit(self.model.get_text_features(**processor(
            text=[f"pixel art of a {n}" for n in names], padding="max_length", return_tensors="pt").to(device)))
        self.subjects, self.materials = words([s for s, _ in SUBJECTS]), words([f"object made of {m}" for m in MATERIALS])

    def unit(self, found):
        return F.normalize((found if torch.is_tensor(found) else found.pooler_output).float(), dim=-1)

    def __call__(self, rgba, subject, material):
        x = torch.from_numpy(np.ascontiguousarray(rgba)).to(self.device).float()
        alpha = x[..., 3:] / 255
        x = ((x[..., :3] * alpha + 255 * (1 - alpha)) / 127.5 - 1).permute(0, 3, 1, 2)   # on white
        seen = self.unit(self.model.get_image_features(pixel_values=x.repeat_interleave(12, 2).repeat_interleave(12, 3).to(self.dtype)))
        return (seen @ self.subjects.T).argmax(1).cpu().numpy() == subject, (seen @ self.materials.T).argmax(1).cpu().numpy() == material


@torch.inference_mode()
def score(a):
    device = G.resolve_device(a.device)
    judge, mapper, out = Judge(device), Mapper(a.kind, device), {}
    sheets = {p.stem: load_sheet(p) for p in sorted(a.drawings.glob("*.png"))}
    source = sheets.pop("source")
    seeds = source.shape[1]
    subject, material = (np.repeat([r[i] for r in REQUESTS], seeds) for i in (0, 1))
    flat = source.reshape(-1, 32, 32, 4)
    asked = torch.cat([mapper(flat[i:i + 64])[1] for i in range(0, len(flat), 64)])
    for name, sheet in sheets.items():
        if name.rsplit("-", 1)[0] in KINDS and not name.startswith(a.kind):
            continue
        x = sheet.reshape(-1, 32, 32, 4)
        follows, near, right, right_near = [], [], [], []
        for i in range(0, len(x), 64):
            j = slice(i, i + 64)
            found = mapper(x[j])[1]
            follows.append(mapper.score(asked[j], found).cpu().numpy())
            if a.kind == "edge":   # the other kinds have their tolerance already
                near.append(lines_shared(asked[j], found, 1).cpu().numpy())
            s, m = judge(x[j], subject[j], material[j])
            one, two = flat[j][..., 3] > 127, x[j][..., 3] > 127
            overlap = (one & two).sum((1, 2)) / np.maximum((one | two).sum((1, 2)), 1)
            right.append(s & m & (overlap > 0.9))
            right_near.append(s & m & (outline_score(flat[j], x[j]) > 0.9))
        out[f"{a.drawings.name}/{a.kind}/{name}/map"] = np.concatenate(follows).reshape(-1, seeds).astype(np.float32)
        out[f"{a.drawings.name}/{a.kind}/{name}/success"] = np.concatenate(right).reshape(-1, seeds)
        out[f"{a.drawings.name}/{a.kind}/{name}/success_tolerant"] = np.concatenate(right_near).reshape(-1, seeds)
        if near:
            out[f"{a.drawings.name}/{a.kind}/{name}/map_tolerant"] = np.concatenate(near).reshape(-1, seeds).astype(np.float32)
    if a.out.exists():
        out = {**np.load(a.out), **out}
    np.savez_compressed(a.out, **out)
    print_tables(out)


def interval(values, rng_seed=0):
    """Mean and 95% bootstrap interval over the subjects: a subject's materials and seeds move together."""
    per_subject = values.reshape(len(SUBJECTS), -1).mean(1)
    picks = np.random.default_rng(rng_seed).integers(0, len(SUBJECTS), (10000, len(SUBJECTS)))
    return per_subject.mean(), *np.percentile(per_subject[picks].mean(1), [2.5, 97.5])


def verdict(follows, success):
    """The rule, fixed before the test. Lists of (mean, low, high) of net minus guide, one for each training."""
    if all(low > 0 for _, low, _ in follows):
        if all(low > 0 for _, low, _ in success):
            return "better than the guide"
        if all(high >= 0 for _, _, high in success):
            return "follows the map better, no clear cost"
    return "not better"


def tables(scores, tolerant=False):
    """{(model, kind): {method: {map, success, map_gain, success_gain}, "verdict": text}}

    tolerant: outlines and edge lines may be a pixel off. Added after the strict results were known."""
    found = {}
    strict = {k: v for k, v in scores.items() if not k.endswith("_tolerant")}
    if tolerant:   # only an edge net's map score changes: the other maps have their tolerance already
        scores = {k: scores[k + "_tolerant"] if k.endswith("/success") or "/edge/" in k else v for k, v in strict.items()}
    else:
        scores = strict
    for key in scores:
        model, kind, method, what = key.split("/")
        value = np.asarray(scores[key], float)
        entry = found.setdefault((model, kind), {}).setdefault(method, {})
        entry[what] = interval(value)
        if method != "guide":
            entry[what + "_gain"] = interval(value - np.asarray(scores[f"{model}/{kind}/guide/{what}"], float))
    for (_, kind), methods in found.items():
        nets = [v for k, v in methods.items() if k.startswith(kind + "-")]
        methods["verdict"] = verdict([n["map_gain"] for n in nets], [n["success_gain"] for n in nets])
    return found


def print_tables(scores):
    for tolerant in (False, True):
        print("\n=== one pixel of tolerance ===" if tolerant else "\n=== strict ===")
        print_table(tables(scores, tolerant))


def print_table(found):
    for (model, kind), methods in found.items():
        print(f"\n{kind} on {model}: {methods.pop('verdict')}\n{'':18s}{'follows the map':26s}{'success, %':26s}{'map minus guide':28s}success minus guide, points")
        for name, v in methods.items():
            show = lambda what, digits, by: "{:.{d}f} ({:.{d}f} to {:.{d}f})".format(*(by * q for q in v[what]), d=digits) if what in v else ""
            print(f"{name:18s}{show('map', 3, 1):26s}{show('success', 1, 100):26s}{show('map_gain', 3, 1):28s}{show('success_gain', 1, 100)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw", help="run the test for your own nets")
    d.add_argument("--control", nargs="+", required=True, help="nets of one kind, one for each training")
    d.add_argument("--strength", type=float, default=1.0)
    d.add_argument("--seeds", type=int, default=4)
    d.add_argument("--batch", type=int, default=64)
    d.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    d.add_argument("--text-encoder", default="prism-60m")
    d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score", help="score a folder of drawings")
    s.add_argument("--kind", choices=KINDS, required=True)
    s.add_argument("--drawings", type=Path, default=HERE / "drawings/turbo")
    s.add_argument("--out", type=Path, default=Path("my-scores.npz"), help="an existing file is added to")
    for q in (d, s):
        q.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    t = sub.add_parser("table", help="print the tables")
    t.add_argument("--scores", type=Path, default=HERE / "scores.npz")
    a = p.parse_args(argv)
    if a.command == "table":
        print_tables(dict(np.load(a.scores)))
    else:
        {"draw": draw, "score": score}[a.command](a)


if __name__ == "__main__":
    main()
