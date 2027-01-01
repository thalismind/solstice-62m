"""List the captions of your own sprites, the worst fitting first.

    python research/finding-wrong-captions-by-loss/check.py my-sprites
    python research/finding-wrong-captions-by-loss/check.py my-sprites --lora runs/mine/lora.safetensors --trigger "my style"

The folder is one train_lora.py can train on: 32x32 PNGs with captions.jsonl, metadata.jsonl or a .txt file each. Give
--trigger if the LoRA has one: the captions are then compared with the trigger alone, and it is put in front of each, as in
training. Every list has a top, so a clean set gives one too: these are captions to look at, not mistakes.
"""
import argparse
import json
from pathlib import Path

import loss as L
import numpy as np

import generate as G
import solstice_hub


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--lora", help="score with this LoRA, once it is trained (default: the base model alone)")
    p.add_argument("--trigger", default="", help="the LoRA's trigger: the reference, and in front of every caption")
    p.add_argument("--show", type=float, default=0.1, help="the share of the list to print (default 0.1)")
    p.add_argument("--out", type=Path, help="write the whole list here, one line of JSON per sprite")
    p.add_argument("--checkpoint", default="pytorch/d62-1224/teacher.safetensors")
    p.add_argument("--text-encoder", default="prism-60m", help="use the one the LoRA was trained with")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    device = G.resolve_device(a.device)
    x0, captions, files = L.read_set(a.folder)
    front = a.trigger + ", " if a.trigger else ""
    encoder = G.TextEncoder(a.text_encoder, device)
    own = L.encode(encoder, [front + c for c in captions])
    reference = tuple(c.expand(len(files), *c.shape[1:]) for c in L.encode(encoder, [a.trigger]))
    backend = G.TorchBackend(solstice_hub.checkpoint(a.checkpoint), device, a.lora)
    score = L.fit(L.losses(backend, x0, files, own), L.losses(backend, x0, files, reference))
    order = np.argsort(-score)
    for i in order[:max(1, round(a.show * len(files)))]:
        print(f"{score[i]:.3f}  {files[i]}  {captions[i]}")
    if a.out:
        a.out.write_text("".join(json.dumps(dict(file=files[i], caption=captions[i], fit=round(float(score[i]), 4))) + "\n"
                                 for i in order))
    return score


if __name__ == "__main__":
    main()
