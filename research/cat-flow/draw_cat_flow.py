"""Repeat the paired CAT-OT and piecewise-uniform Euler comparison on Regular."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cat_ot import matched_grid, solve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generate as G
import solstice_hub


class Regular(G.TorchBackend):
    """Same eager forward as TorchBackend.call, but each active row can have its own time."""

    def call(self, x, t, condition, guidance, sc=None):
        if not torch.is_tensor(t):  # ordinary Heun reference
            self.reference_calls.append((t, len(x)))
            return super().call(x, t, condition, guidance, sc)
        tokens, mask, pool = condition
        return self._forward(x, t, pool, tokens, mask, None, sc)


@torch.inference_mode()
def draw_pack(model, conditions, seed, scales):
    generator = torch.Generator(device=model.device).manual_seed(seed)
    noise = torch.randn((1, 4, 32, 32), generator=generator, device=model.device).repeat(8, 1, 1, 1)
    cond, u = conditions
    uncond = tuple(a.expand(8, *a.shape[1:]) for a in u)
    model.reference_calls = []
    ref = G._integrate(model, noise, torch.linspace(1, 0, 31).tolist(), "heun", cond, uncond, 4.0)
    assert len(model.reference_calls) == 103 and torch.isfinite(ref).all()
    outputs = {"heun": ref}
    report = {"heun": model.reference_calls}
    for scale in scales:
        cat, grid = f"cat{scale}", f"grid{scale}"
        outputs[cat], report[cat] = solve(model, conditions, noise, scale=scale)
        grids = [matched_grid(t) for t in report[cat]["times"]]
        outputs[grid], report[grid] = solve(model, conditions, noise, grids=grids)
        for i, g in enumerate(grids):
            if g is not None:
                assert report[cat]["counts"][i] == report[grid]["counts"][i]
    return outputs, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for raw draws and traces")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    plan = json.loads((HERE / "inputs.json").read_text())
    assert plan["lambdas"] == [4, 8] and plan["minimum"] == 0.01 and plan["guidance"] == 4
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(21)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    path = solstice_hub.checkpoint("pytorch/d62-1224/teacher.safetensors")
    G.check_regular_checkpoint(path)
    model = Regular(path, device)
    assert G.TEXT_ENCODERS["prism-60m"][1] == "6a290b0490f7b3dfd824d860019b177c57fa646a"
    enc = G.TextEncoder("prism-60m", device, "fp32")
    args.out.mkdir(parents=True)
    for b, pack in enumerate(plan["packs"]):
        print("Drawing batch", b, flush=True)
        outputs, report = draw_pack(model, enc.encode_many(pack["prompts"]), pack["seed"], plan["lambdas"])
        (args.out / f"{b}.json").write_text(json.dumps(report, allow_nan=False))
        np.savez(args.out / f"{b}.npz", **{k: v.cpu().numpy() for k, v in outputs.items()})
        for k, v in outputs.items():
            for i, im in enumerate(G.to_images(v)):
                if k.startswith("grid") and not report[k]["counts"][i][0]:
                    continue
                im.save(args.out / f"{b}-{i}-{k}.png")


if __name__ == "__main__":
    main()
