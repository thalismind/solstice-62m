"""Draw the published BOSS grid without the original calibration archive."""

from pathlib import Path
import sys
import torch
import generate as G
from boss_pilot import read, replay, stop


@torch.inference_mode()
def draw(weights):
    stop()
    root = Path(__file__).parent
    plan, grid = read(root / "inputs.json"), read(root / "grid.json")["grid"]
    out = Path("boss-draws")
    out.mkdir()
    device = torch.device("cuda")
    backend = G.TorchBackend(weights, device)
    if not backend.guided or backend.steps != 40 or backend.self_cond:
        raise ValueError("expected Guidance 40")
    c, u = G.TextEncoder("prism-60m", device, "fp32").encode_many(plan["prompts"])
    u = tuple(z.expand(8, *z.shape[1:]) for z in u)
    for seed in plan["seeds"]:
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, 4, 32, 32), generator=gen, device=device).repeat(8, 1, 1, 1)
        for parity in (0, 1):
            stop()
            idx = torch.arange(parity, 16, 2, device=device)
            sub = tuple(z.index_select(0, idx) for z in c)
            y = replay(backend, x.clone(), sub, u, grid)
            for i, image in zip(range(parity, 16, 2), G.to_images(y), strict=True):
                image.save(out / f"{seed}-{i}.png")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
