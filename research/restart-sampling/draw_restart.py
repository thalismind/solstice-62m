"""Compare two one-jump Restart schedules with Euler and Heun at 33 calls each."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generate as G
import solstice_hub
from restart import draw


class Regular(G.TorchBackend):
    """Record time, branch and empty self-conditioning for each model call."""

    def call(self, x, t, condition, guidance, sc=None):
        self.calls.append((t, condition is self.cond, sc is None))
        return super().call(x, t, condition, guidance, sc)


def noise(seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn((1, 4, 32, 32), generator=gen, device=device).repeat(8, 1, 1, 1)


@torch.inference_mode()
def draw_pack(model, conditions, seed, arms):
    model.cond, u = conditions
    uncond = tuple(a.expand(8, *a.shape[1:]) for a in u)
    initial = noise(seed, model.device)
    z = noise(seed + 1000003, model.device)
    report = {"hashes": [hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for t in (initial, z)]}
    outputs = {}
    for arm in arms:
        model.calls = []
        result = draw(model, (model.cond, uncond), initial, z, arm)
        assert torch.isfinite(result).all()
        assert len(model.calls) == 33 and sum(c for t, c, s in model.calls) == 19
        outputs[arm] = result
        report[arm] = model.calls
    return outputs, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for raw draws and traces")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    plan = json.loads((HERE / "inputs.json").read_text())
    arms = plan["arms"]
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(101)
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
        order = arms[b % 4 :] + arms[: b % 4]
        outputs, report = draw_pack(model, enc.encode_many(pack["prompts"]), pack["seed"], order)
        (args.out / f"{b}.json").write_text(json.dumps(report, allow_nan=False))
        np.savez(args.out / f"{b}.npz", **{k: v.cpu().numpy() for k, v in outputs.items()})
        for k, v in outputs.items():
            for i, im in enumerate(G.to_images(v)):
                im.save(args.out / f"{b}-{i}-{k}.png")


if __name__ == "__main__":
    main()
