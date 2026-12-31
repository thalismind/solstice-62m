"""Compare LoRAs, plain or looped, on held-out sprites.

    python research/looped-loras/evaluate.py passes --lora van-gogh.safetensors --data hf:ThalisAI/solstice-van-gogh-lora-dataset
    python research/looped-loras/evaluate.py compare --lora runs/plain/lora.safetensors runs/gates5/lora.safetensors \
        --data hf:ThalisAI/solstice-van-gogh-lora-dataset --drift-data my-other-sprites

passes   switches the LoRA off in one pass at a time and says how much of its benefit goes with it. Benefit is the drop
         in held-out loss from the base model to the LoRA. Works on any Solstice LoRA.
compare  held-out loss of each file, the same with every pass given the average of what the passes learned, and drift:
         how much the loss on --drift-data (captioned sprites that have nothing to do with the LoRA) goes up.

The other options are those of `python train_lora.py scan` (--trigger, --val-list, --val-frac, --model, --text-encoder...).
Use the training run's own split. A dataset with a validation folder needs neither --val-list nor --val-frac.
"""
import argparse
import json
from pathlib import Path

import looped as L

T, G = L.T, L.T.G


def passes_off(model):
    """{label: {stack: strength of each pass}} with the LoRA off in one pass, or in everything that runs once."""
    core, decoder = model.core_loops, model.dec_loops
    off = {}
    for stack, label, n in (("bottleneck", "core", core), ("outer_decoder", "decoder", decoder)):
        for i in range(n):
            off[f"{label} pass {i + 1}"] = {stack: [float(k != i) for k in range(n)]}
        off[f"{label}, every pass"] = {stack: [0.0] * n}
    off["encoder and pixel blocks"] = {"outer_encoder": [0.0], "pix_blocks": [0.0]}
    return off


def set_strength(adapters, by_stack):
    for m in adapters.values():
        m.strength = list(by_stack.get(m.stack, [1.0] * len(m.strength)))


def run(a, command, drift_data):
    device = G.resolve_device(a.device)
    if a.neg_dir:
        raise SystemExit("sliders are not supported here")
    T.open_data(a)
    images, texts, files, _ = T.read_data(a)
    _, held = T.split_val(files, a)
    if not len(held):
        raise SystemExit("give the training run's --val-list or --val-frac")
    held = held[:a.val_max]
    caps = [T.template(T.with_trigger(a.trigger, texts[i])) for i in held]
    x0 = T.to_x0(images[held], device)
    other_caps = []
    if drift_data:
        other = argparse.Namespace(data=drift_data)
        T.open_data(other, splits=False)
        other_images, other_texts = T.read_folder(other.data)
        other_x0, other_caps = T.to_x0(other_images[:a.val_max], device), [T.template(t) for t in other_texts[:a.val_max]]
    text = T.Texts(caps + other_caps, device)
    ids, other_ids = text.ids(caps), text.ids(other_caps)

    def loss(model):
        return T.fixed_eval(model, text, x0, ids, device)

    def drift_loss(model):
        return T.fixed_eval(model, text, other_x0, other_ids, device)

    base = T.load_teacher(device)
    embeddings, base_loss = L.embeddings_of(base), loss(base)
    base_drift = drift_loss(base) if other_caps else None
    del base
    results = {"base": base_loss, "sprites": len(caps), "loras": {}}
    print(f"{len(caps)} held-out sprites; base model {base_loss:.5f}", flush=True)
    for path in a.lora:
        model = T.load_teacher(device)
        adapters, _ = L.load(model, path)
        model.to(device)
        full = loss(model)
        rec = {"loss": full}
        print(f"\n{path}: {full:.5f} ({full - base_loss:+.5f} against the base)", flush=True)
        if command == "passes":
            for label, by_stack in passes_off(model).items():
                set_strength(adapters, by_stack)
                lost = loss(model) - full
                rec[label] = {"lost": lost, "share": lost / (base_loss - full)}
                print(f"  off in {label:26s} {lost:+.5f}  {100 * lost / (base_loss - full):6.1f}% of the benefit", flush=True)
        else:
            if other_caps:
                rec["drift"] = drift_loss(model) / base_drift - 1
                print(f"  drift {100 * rec['drift']:.1f}%", flush=True)
            changed = any((getattr(model, n).weight - w).abs().max() > 0 for n, w in embeddings.items())
            if changed or any(m.gate is not None for m in adapters.values()):
                L.average_passes(model, adapters, embeddings)
                rec["passes averaged"] = loss(model)
                print(f"  passes averaged {rec['passes averaged']:.5f} ({rec['passes averaged'] - full:+.5f})", flush=True)
        results["loras"][str(path)] = rec
        del model
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1) + "\n")
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("passes", "compare"))
    p.add_argument("--drift-data", default="", help="compare: a folder (or hf:OWNER/NAME) of unrelated captioned sprites")
    own, rest = p.parse_known_args(argv)
    T.scan = lambda a: run(a, own.command, own.drift_data)   # train_lora.py parses the rest and picks the base model
    return T.main(["scan", *rest])


if __name__ == "__main__":
    main()
