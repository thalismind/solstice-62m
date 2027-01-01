"""Prepare the 16 + 4 public example fixture from local Gold and reviewed Prism-60M checkouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer


def prepare(a):
    images, captions = [], []
    for split, n in [("train", 16), ("validation", 4)]:
        folder = a.gold / "data" / split
        rows = (folder / "metadata.jsonl").read_text().splitlines()[:n]
        if len(rows) != n:
            raise ValueError(f"Expected {n} rows for {split}")
        for row in map(json.loads, rows):
            path = folder / row["file_name"]
            if not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Unexpected image path")
            with Image.open(path) as im:
                images.append(np.array(im.convert("RGBA")))
            captions.append("pixel art, 32px, golden, " + row["text"])
    model = AutoModel.from_pretrained(
        str(a.prism.resolve()), trust_remote_code=True, local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        str(a.prism.resolve()), trust_remote_code=False, local_files_only=True
    )
    with torch.no_grad():
        b = tokenizer(captions, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        mask = b.attention_mask.bool()
        tokens = model(**b).tokens.half().float()
        pool = tokens.sum(1) / mask.sum(1)[:, None].clamp(min=1)
        torch.save(
            {"rgba": torch.from_numpy(np.stack(images)), "tokens": tokens, "pool": pool, "mask": mask}, a.out
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument(
        "--prism", type=Path, required=True, help="Local Prism checkout. This runs its custom model code."
    )
    p.add_argument("--out", default="inputs.pt")
    prepare(p.parse_args())
