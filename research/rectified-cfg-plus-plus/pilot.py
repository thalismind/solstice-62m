"""Frozen three-way matched pilot. Run once in a fresh working directory."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
import transformers
import generate as G
import solstice_hub
from rectified_cfg import rectified_cfg


@torch.inference_mode()
def main(checkpoint):
    plan = json.loads(Path(__file__).with_name("inputs.json").read_text())
    prompts = plan["prompts"]
    assert len(prompts) == 16 and plan["seeds"] == [171, 172, 173, 174]
    assert torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(171)
    device = torch.device("cuda")
    print(
        platform.python_version(),
        torch.__version__,
        torch.version.cuda,
        transformers.__version__,
        torch.cuda.get_device_name(0),
    )
    checkpoint = solstice_hub.checkpoint(checkpoint)
    G.check_regular_checkpoint(checkpoint)
    model = G.TorchBackend(checkpoint, device)
    assert model.self_cond and not model.guided and model.model.core_loops == 3
    assert model.sampler == "heun" and model.steps == 30
    assert G.TEXT_ENCODERS["prism-60m"][1] == "6a290b0490f7b3dfd824d860019b177c57fa646a"
    encoder = G.TextEncoder("prism-60m", device, "fp32")
    c, u = encoder.encode_many(prompts)
    u = tuple(a.expand(len(prompts), *a.shape[1:]) for a in u)
    original = model.call
    out = Path("results")
    out.mkdir()

    def counted(x, t, condition, guidance, sc):
        assert len(calls) < 47 and len(x) == 16 and 0 < t <= 1
        assert condition is c or condition is u
        if not calls:
            assert sc is None and torch.equal(x, noise)
            starts[name] = hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
        calls.append(["c" if condition is c else "u", t, len(x)])
        v = original(x, t, condition, guidance, sc)
        if len(calls) == 1 and name == "euler" and seed == 171:
            torch.cuda.synchronize()
            print("FIRST STEP", datetime.now(timezone.utc).isoformat())
        return v

    model.call = counted
    for seed in plan["seeds"]:
        noise = torch.randn(
            (1, 4, 32, 32), generator=torch.Generator(device=device).manual_seed(seed), device=device
        ).repeat(len(prompts), 1, 1, 1)
        arrays = {"noise": noise.cpu().numpy()}
        starts, traces = {}, {}
        for name, steps in [("euler", 27), ("rectified", 19), ("heun", 14)]:
            times = torch.linspace(1, 0, steps + 1).tolist()
            calls = []
            if name == "rectified":
                y = rectified_cfg(model, noise.clone(), times, c, u)
            else:
                y = G._integrate(model, noise.clone(), times, name, c, u, 4.0)
            assert torch.isfinite(y).all() and len(calls) == 47
            assert sum(branch == "u" for branch, _, _ in calls) == (14 if name == "rectified" else 20)
            traces[name] = dict(times=times, calls=calls, start=starts[name])
            arrays[name] = y.cpu().numpy()
            arrays[name + "_rgba"] = np.stack([np.asarray(im) for im in G.to_images(y)])
            print(seed, name, len(calls), starts[name])
        np.savez(out / f"{seed}.npz", **arrays)
        (out / f"{seed}.json").write_text(json.dumps(traces, allow_nan=False))
    print("DONE", datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pytorch/d62-1224/teacher.safetensors")
