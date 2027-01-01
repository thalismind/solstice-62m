"""Which side of a character does a 32x32 sprite show? A small network, trained on captioned sprites, for the test of the
reference-view net. It sees shapes and light, not which colours they have: training shuffles and shifts the colours.

    python research/controlnet/view_judge.py --data sprites.npz --out view-judge.safetensors

sprites.npz: rgba [N, 32, 32, 4] uint8, view [N] (the names in VIEWS), held [N] bool: sprites to measure it on.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VIEWS = ("front", "threeL", "threeR", "sideL", "sideR", "back3L", "back3R", "back")   # L, R: the way it faces
MIRROR = [0, 2, 1, 4, 3, 6, 5, 7]


class Judge(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        sizes, layers = (4, width, 2 * width, 4 * width, 4 * width), []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b),
                       nn.SiLU(), nn.MaxPool2d(2)]
        self.body = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.3), nn.Linear(sizes[-1] * 4, len(VIEWS)))

    def forward(self, x):
        """Scores, the same for a sprite and its mirror image (with left and right swapped)."""
        return self.body(x) + self.body(x.flip(-1))[:, MIRROR]

    @torch.no_grad()
    def look(self, rgba):
        """uint8 [N, 32, 32, 4] -> the view of each, by number."""
        device = next(self.parameters()).device
        return np.concatenate([self(pixels(rgba[i:i + 512], device)).argmax(1).cpu().numpy() for i in range(0, len(rgba), 512)])


def pixels(rgba, device):
    x = torch.from_numpy(np.ascontiguousarray(rgba)).to(device).float().permute(0, 3, 1, 2) / 255
    inside = (x[:, 3:] > 0.5).float()
    return torch.cat([x[:, :3] * inside, inside], 1) * 2 - 1


def vary(x, g):
    """Other colours, and up to 2 pixels to the side."""
    b, inside = len(x), x[:, 3:] > 0
    order = torch.stack([torch.randperm(3, generator=g) for _ in range(b)]).to(x.device)
    rgb = x[:, :3].gather(1, order[:, :, None, None].expand(-1, -1, 32, 32))
    rgb = (rgb * (0.7 + 0.6 * torch.rand(b, 3, 1, 1, generator=g).to(x)) + 0.4 * (torch.rand(b, 3, 1, 1, generator=g).to(x) - 0.5)).clamp(-1, 1)
    x = torch.cat([torch.where(inside, rgb, -1.0), x[:, 3:]], 1)
    dy, dx = torch.randint(-2, 3, (2,), generator=g).tolist()
    return F.pad(x, (2, 2, 2, 2), value=-1)[:, :, 2 + dy:34 + dy, 2 + dx:34 + dx]


def train(rgba, view, held, steps=3000, batch=128, seed=0, device="cpu"):
    torch.manual_seed(seed)
    g, judge = torch.Generator().manual_seed(seed), Judge().to(device)
    opt = torch.optim.AdamW(judge.parameters(), lr=1e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    number = torch.tensor([VIEWS.index(v) for v in view])
    rows = np.flatnonzero(~held)
    share = 1 / torch.bincount(number[rows], minlength=len(VIEWS)).clamp(min=1).float() ** 0.75   # rare views more often
    for step in range(steps):
        pick = torch.from_numpy(rows)[torch.multinomial(share[number[rows]], batch, replacement=True, generator=g)]
        loss = F.cross_entropy(judge(vary(pixels(rgba[pick.numpy()], device), g)), number[pick].to(device), label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if (step + 1) % 500 == 0:
            print(step + 1, round(loss.item(), 3), flush=True)
    return judge.eval()


def load(path, device="cpu"):
    from safetensors.torch import load_file
    judge = Judge()
    judge.load_state_dict(load_file(str(path)))
    return judge.to(device).eval()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    from safetensors.torch import save_file
    z = dict(np.load(a.data))
    judge = train(z["rgba"], z["view"], z["held"], a.steps, device=a.device)
    save_file({k: v.cpu().contiguous() for k, v in judge.state_dict().items()}, a.out)
    rows = np.flatnonzero(z["held"])
    if len(rows):
        seen, want = judge.look(z["rgba"][rows]), np.array([VIEWS.index(v) for v in z["view"][rows]])
        print("of the held-out sprites with each view (row), the share judged as (column):\n" + " " * 8 + " ".join(f"{v:>6s}" for v in VIEWS))
        for n, v in enumerate(VIEWS):
            if (want == n).any():
                print(f"{v:8s}" + " ".join(f"{(seen[want == n] == k).mean():6.2f}" for k in range(len(VIEWS))) + f"  of {(want == n).sum()}")
        print(f"right: {(seen == want).mean():.3f}")


if __name__ == "__main__":
    main()
