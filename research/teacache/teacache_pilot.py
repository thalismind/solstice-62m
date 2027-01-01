"""Replay the Guidance 40 TeaCache comparison on one CUDA device."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generate as G
import solstice_hub
from research.tacache.trajectory import Trace
from research.tacache.tacache_results import PROMPTS, SEEDS, metrics
from teacache import Cache, calibrate, fixed
from teacache_analyze import report


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


def draw_sheets(out, seed, images):
    from PIL import Image, ImageDraw, ImageFont

    try:
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
        normal = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        bold = normal = ImageFont.load_default()
    for lo in (0, 8):
        sheet = Image.new("RGB", (1510, 600), "#292936")
        draw = ImageDraw.Draw(sheet)
        for j, (arm, label) in enumerate([("full", "Dense"), ("tea", "TeaCache"), ("fixed", "Fixed")]):
            y = 52 + 181 * j
            draw.text((14, y + 68), label, font=bold, fill="white")
            for i in range(8):
                x = 130 + 171 * i
                if not j:
                    draw.text((x, 10), PROMPTS[lo + i], font=normal, fill="white")
                tile = Image.fromarray(images[arm][lo + i]).resize((160, 160), Image.Resampling.NEAREST)
                draw.rectangle((x, y, x + 159, y + 159), fill="#888888")
                sheet.paste(tile, (x, y), tile)
        sheet.save(out / f"{seed}-{lo}.png")


def score(out, traces):
    import csv

    rows = []
    for seed in SEEDS:
        images = {}
        for arm in ("full", "tea", "fixed", "ta", "short"):
            name = f"{arm}-{seed}"
            with np.load(out / (name + ".npz"), allow_pickle=False) as z:
                raw, rgba, noise = z["x"], z["rgba"], z["initial"]
            if arm == "full":
                ref, base, initial = raw, rgba, noise
            assert raw.shape == noise.shape == (16, 4, 32, 32) and np.isfinite(raw).all()
            assert np.array_equal(initial, noise) and (noise == noise[0]).all()
            mask = raw[:, 3:] > 0
            rgb = np.rint((raw[:, :3].clip(-1, 1) + 1) * 127.5).astype("uint8")
            assert np.array_equal(np.concatenate((rgb * mask, mask * 255), axis=1).transpose(0, 2, 3, 1), rgba)
            images[arm] = rgba
            for i, prompt in enumerate(PROMPTS):
                values = metrics(raw[i], rgba[i], ref[i], base[i])
                if not values["common"]:
                    raise ValueError(f"{name}: no common foreground for {prompt}")
                rows.append(
                    dict(
                        seed=seed,
                        prompt=prompt,
                        arm=arm,
                        seconds_per_pack=traces[name]["seconds"],
                        **{k: values[k] for k in ("alpha_xor", "isolated", "rgb_mae", "mse")},
                    )
                )
        draw_sheets(out, seed, images)
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True)
    data = json.loads((HERE / "inputs.json").read_text())
    assert data["evaluation"] == PROMPTS and len(set(data["calibration"] + PROMPTS)) == 32
    device = torch.device("cuda")
    weights = solstice_hub.checkpoint("pytorch/d62-1224/guidance-40-step.safetensors")
    backend = G.TorchBackend(weights, device)
    assert (backend.guided, backend.self_cond, backend.sampler, backend.steps, backend.cuda_graph) == (
        True,
        False,
        "euler",
        40,
        False,
    )
    m = backend.model
    encoder = G.TextEncoder("prism-60m", device, "fp32")
    groups = [encoder.encode_many(data[k]) for k in ("calibration", "evaluation")]
    x = torch.randn(16, 4, 32, 32, device=device, generator=torch.Generator(device=device).manual_seed(310))
    args = (x, 0.625, groups[0][0], 4.0, None)
    expected = backend.call(*args)
    original = m.forward
    m.forward = Cache(m, "dense").forward
    try:
        assert torch.equal(backend.call(*args), expected)
    finally:
        m.forward = original

    traces = {}
    counts = Counter()
    initial = []

    def capture(_, args):
        if not initial:
            initial.append(args[0])

    def counter(key):
        def hook(module, inputs):
            counts[key] += 1

        return hook

    def sample(seed, group, cache):
        counts.clear()
        initial.clear()
        m.forward = cache.forward
        try:
            start = stamp()
            y = G.sample(backend, *group, steps=40, guidance=4.0, seed=seed, batch=16, seeds=[seed] * 16)
            seconds = stamp() - start
        finally:
            m.forward = original
        n = len(cache.calls)
        assert (
            cache.i == 40
            and torch.isfinite(y).all()
            and counts == dict(encoder=4 * n, core=24 * n, decoder=8 * n, pixel=80)
        )
        row = dict(seed=seed, mode=cache.mode, seconds=seconds, indices=cache.calls, blocks=dict(counts))
        traces[f"{cache.mode}-{seed}"] = row
        return y, row

    def save(name, noise, y):
        np.savez(out / (name + ".npz"), initial=noise.cpu().numpy(), x=y.cpu().numpy(), rgba=np.stack(G.to_images(y)))

    handles = []
    try:
        for name, blocks in [
            ("encoder", m.outer_encoder),
            ("core", m.bottleneck),
            ("decoder", m.outer_decoder),
            ("pixel", m.pix_blocks),
        ]:
            handles.extend(b.register_forward_pre_hook(counter(name)) for b in blocks)
        coef = delta = None
        dense = []
        for seed in (311, 312, 313, 314):
            cache = Cache(m, "dense", coef, delta)
            _, row = sample(seed, groups[int(seed >= 313)], cache)
            changes = torch.stack(cache.trace).cpu().tolist()
            row.update(changes=changes, drift=cache.drift)
            dense.append(changes)
            if seed == 312:
                start = stamp()
                coef, delta = calibrate(dense)
                traces["fit"] = dict(coef=coef, delta=delta, seconds=stamp() - start)
        handles.append(m.register_forward_pre_hook(capture))
        for seed in SEEDS:
            tea = Cache(m, "tea", coef, delta)
            for mode in ("tea", "fixed"):
                cache = tea if mode == "tea" else Cache(m, "fixed", indices=fixed(len(tea.calls)))
                y, row = sample(seed, groups[1], cache)
                assert len(cache.calls) == len(tea.calls)
                row.update(change=cache.change)
                save(f"{mode}-{seed}", initial[0], y)
    finally:
        for handle in handles:
            handle.remove()

    # The study reused saved controls. Redraw them here, outside the instrumented comparison.
    table = json.loads((HERE.parent / "tacache" / "table.json").read_text())
    for seed in SEEDS:
        for arm in ("full", "ta", "short"):
            name = f"{arm}-{seed}"
            steps = len(table["anchors"]) if arm == "short" else 40
            trace = Trace(backend, steps, table, arm)
            start = stamp()
            y = G.sample(trace, *groups[1], steps=steps, guidance=4.0, seed=seed, batch=16, seeds=[seed] * 16)
            seconds = stamp() - start
            assert trace.calls == sorted(trace.real) and trace.i == steps
            traces[name] = dict(seed=seed, mode=arm, seconds=seconds, indices=trace.calls)
            save(name, trace.initial, y)
    (out / "traces.json").write_text(json.dumps(traces, indent=2, allow_nan=False) + "\n")
    score(out, traces)
    report(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for traces, raw draws, scores and sheets"
    )
    args = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1:
        parser.error("Use one visible CUDA device and enable Python assertions")
    run(args.out)
