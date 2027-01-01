"""Count Turbo 20 core and decoder passes, one noise window at a time. CPU only."""
import argparse
import csv
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generate as G  # noqa: E402
import solstice_hub  # noqa: E402

PROMPT = "a red potion bottle"
SEED = 42
STEPS = 20
WINDOWS = {"full": None, "Q1": (.75, 1.), "Q2": (.5, .75), "Q3": (.25, .5), "Q4": (0., .25)}


def draw(backend, conditions, seeds=None):
    return G.sample(backend, *conditions, steps=STEPS, guidance=4., seed=SEED, sampler="euler",
                    batch=len(seeds) if seeds is not None else 1, seeds=seeds)


def measured_draw(backend, conditions, window, seeds=None):
    """Use a dedicated eager model: the pre-hook sets its loop bound for this forward only."""
    model = backend.model
    full = model.core_loops
    calls = []

    def begin(module, args):
        t = args[1][0].item()  # one time for the whole batch
        skip = window is not None and window[0] < t <= window[1]
        module.core_loops = full - int(skip)
        calls.append((t, []))

    def record(block, _args, _output):
        calls[-1][1].append(block)

    with ExitStack() as hooks:
        hooks.callback(setattr, model, "core_loops", full)
        hooks.enter_context(model.register_forward_pre_hook(begin))
        for block in [*model.bottleneck, *model.outer_decoder]:
            hooks.enter_context(block.register_forward_hook(record))
        output = draw(backend, conditions, seeds)

    # Check complete passes in order, not just the requested loop bounds.
    core, decoder = list(model.bottleneck), list(model.outer_decoder)
    trace = []
    for t, blocks in calls:
        n_core = blocks.count(core[0])
        n_decoder = blocks.count(decoder[0])
        if blocks != core * n_core + decoder * n_decoder:
            raise RuntimeError(f"Incomplete or out-of-order pass at t={t}")
        trace.append((t, n_core, n_decoder))
    return output, trace


def check(backend, conditions):
    model = backend.model
    if (backend.device.type != "cpu" or not backend.guided or backend.steps != STEPS
            or (model.core_loops, model.dec_loops) != (3, 2)):
        raise ValueError("Expected a CPU Turbo 20 backend with three core and two decoder passes")

    default = draw(backend, conditions)  # no hooks or changes to the model
    grid = torch.linspace(1, 0, STEPS + 1).tolist()[:-1]
    outputs, traces = {}, {}
    for quarter, (name, window) in enumerate(WINDOWS.items()):
        output, trace = measured_draw(backend, conditions, window)
        # Independent of the time comparison: expect five consecutive calls in each quarter.
        expected = [(t, 2 if 1 + i // 5 == quarter else 3, 2) for i, t in enumerate(grid)]
        if trace != expected or not output.isfinite().all():
            raise RuntimeError(f"{name}: unexpected trace or non-finite result: {trace}")
        outputs[name], traces[name] = output, trace

    if not torch.equal(default.view(torch.uint8), outputs["full"].view(torch.uint8)):
        raise RuntimeError("Full depth did not match the unmodified sampler bit for bit")
    return outputs, traces


def save(folder, outputs, traces):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "passes.csv").open("w", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["setting", "call", "t", "core_passes", "decoder_passes"])
        for name, trace in traces.items():
            for i, row in enumerate(trace, 1):
                rows.writerow([name, i, *row])
    sheet = Image.new("RGB", (32 * len(outputs), 32), "#bdbdbd")
    for i, output in enumerate(outputs.values()):
        sprite = G.to_image(output)
        sheet.paste(sprite, (32 * i, 0), sprite)
    sheet.resize((sheet.width * 4, sheet.height * 4), Image.Resampling.NEAREST).save(folder / "quarters.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory for passes.csv and quarters.png")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cpu = torch.device("cpu")
    backend = G.TorchBackend(solstice_hub.checkpoint("pytorch/d62-1224/student-20-step.safetensors"), cpu)
    conditions = G.TextEncoder("prism-60m", cpu, dtype="fp32").encode(PROMPT)
    outputs, traces = check(backend, conditions)
    print("Full depth matches the default bit for bit.")
    for name, trace in traces.items():
        _, core, decoder = zip(*trace)
        print(f"{name}: {len(trace)} calls, {sum(core)} core passes, {sum(decoder)} decoder passes")
    save(args.out, outputs, traces)


if __name__ == "__main__":
    main()
