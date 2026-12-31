"""Train one small conv U-Net to predict every LoRA's residual, and score it on LoRAs and subjects it never saw.

    python research/semantic-residual-transfer/network.py runs/srt/captures --out runs/srt/nets

It reads the noisy sprite, the base model's prediction, what the words alone change (D), the noise level, and the text:
the subject, and how the trigger changes it. The LoRAs are split into 6 folds; each fold's network never sees that
fold's LoRAs, and test subjects are never trained on. Fold "all" trains on every LoRA and is scored on the test subjects
only: it shows what the network can do when it has seen the LoRA. A few other LoRAs are held back to pick the best
checkpoint and its strength at each noise level. Needs a CUDA GPU to be practical.
"""
import argparse
import json
import math
from pathlib import Path

import srt
import torch
import torch.nn as nn
import torch.nn.functional as F

LEVELS = len(srt.INDICES)


class Block(nn.Module):
    def __init__(self, a, b, cond):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, a), nn.Conv2d(a, b, 3, padding=1)
        self.cond = nn.Linear(cond, 2 * b)
        self.norm2, self.conv2 = nn.GroupNorm(8, b), nn.Conv2d(b, b, 3, padding=1)
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()
        self.drop = nn.Dropout2d(0.05)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond(e)[..., None, None].chunk(2, 1)
        return self.skip(x) + self.conv2(self.drop(F.silu(self.norm2(h) * (1 + scale) + shift)))


class ResidualNet(nn.Module):
    """32, 16 and 8 px levels with one attention layer at 8 px. The output starts at zero."""

    def __init__(self, width=64, cond=192, text_dim=2304):
        super().__init__()
        w = width
        self.time = nn.Sequential(nn.Linear(33, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.subject = nn.Sequential(nn.LayerNorm(text_dim), nn.Dropout(0.2), nn.Linear(text_dim, cond))
        self.trigger = nn.Sequential(nn.Dropout(0.2), nn.Linear(text_dim, cond))
        self.stem = nn.Conv2d(12, w, 3, padding=1)
        self.down1 = nn.ModuleList([Block(w, w, cond), Block(w, w, cond)])
        self.down2 = nn.ModuleList([Block(w, 2 * w, cond), Block(2 * w, 2 * w, cond)])
        self.middle = nn.ModuleList([Block(2 * w, 4 * w, cond), Block(4 * w, 4 * w, cond), Block(4 * w, 4 * w, cond)])
        self.attention, self.norm = nn.MultiheadAttention(4 * w, 4, batch_first=True), nn.LayerNorm(4 * w)
        self.up2 = nn.ModuleList([Block(6 * w, 2 * w, cond), Block(2 * w, 2 * w, cond)])
        self.up1 = nn.ModuleList([Block(3 * w, w, cond), Block(w, w, cond)])
        self.out = nn.Conv2d(w, 4, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, d, y0, t, subject, change):
        """d: the words' change, scaled to about unit size. change: the trigger's change to the pooled text."""
        f = t[:, None] * math.pi * 2 ** torch.arange(8, device=x.device) / 8
        size = d.square().mean((1, 2, 3)).sqrt().clamp_min(1e-4).log()[:, None]
        e = self.time(torch.cat([f.sin(), f.cos(), f.sin() * f.cos(), f.cos() ** 2, size], 1))
        e = e + self.subject(subject) + self.trigger(F.normalize(change, dim=1) * change.shape[1] ** 0.5)

        def through(blocks, h):
            for block in blocks:
                h = block(h, e)
            return h

        fine = through(self.down1, self.stem(torch.cat([x, d, y0], 1)))
        half = through(self.down2, F.avg_pool2d(fine, 2))
        h = through(self.middle, F.avg_pool2d(half, 2))
        q = self.norm(h.flatten(2).transpose(1, 2))
        h = h + self.attention(q, q, q, need_weights=False)[0].transpose(1, 2).reshape(h.shape)
        h = through(self.up2, torch.cat([F.interpolate(h, scale_factor=2), half], 1))
        h = through(self.up1, torch.cat([F.interpolate(h, scale_factor=2), fine], 1))
        return self.out(F.silu(h))


class Data:
    """Every (LoRA, noise level, noisy sprite) as one row, on the training device."""

    def __init__(self, captures, device):
        x, y0 = captures.states()
        self.x, self.y0 = x.half().to(device), y0.half().to(device)
        subject, change = captures.text()
        self.plain, self.change = subject.to(device), change.to(device)
        self.t = torch.tensor(srt.TIMES, device=device)
        n, d, r, index = x.shape[1], [], [], []
        rows = torch.arange(n)
        for c, name in enumerate(captures.names):
            for k in range(LEVELS):
                a, b = captures.pair(name, k)
                d.append(a.half().to(device))
                r.append(b.half().to(device))
                index.append(torch.stack([torch.full((n,), c), torch.full((n,), k), rows, captures.subject], 1))
        self.d, self.r, self.index = torch.cat(d), torch.cat(r), torch.cat(index).to(device)
        self.test = captures.test.to(device)[self.index[:, 2]]

    def batch(self, rows):
        lora, level, state, subject = self.index[rows].T
        return (self.x[level, state].float(), self.d[rows].float(), self.y0[level, state].float(), self.t[level],
                self.plain[subject], self.change[lora, subject]), self.r[rows].float(), level


def autocast(device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def correct(net, inputs, residual_size, d_size):
    """The network's correction, without its part along D. Sizes are per row."""
    x, d, *rest = inputs
    with autocast(x.device):
        h = net(x, d / d_size[:, None, None, None], *rest)
    return srt.perp(h.float() * residual_size[:, None, None, None], d)


@torch.no_grad()
def products(net, data, rows, residual_size, d_size):
    """Per row: |target|^2, <target, prediction>, |prediction|^2."""
    net.eval()
    out = []
    for z in rows.split(1024):
        inputs, r, level = data.batch(z)
        h, target = correct(net, inputs, residual_size[level], d_size[level]), srt.perp(r, inputs[1])
        out.append(torch.stack([(target * target).sum((1, 2, 3)), (target * h).sum((1, 2, 3)),
                                (h * h).sum((1, 2, 3))], 1).double())
    net.train()
    return torch.cat(out)


def split(captures, data, fold, folds):
    """(training rows, validation rows, scored rows, ids of the LoRAs left out)."""
    groups = sorted(set(captures.families))
    order = [groups[i] for i in torch.randperm(len(groups), generator=torch.Generator().manual_seed(1)).tolist()]
    place = torch.tensor([order.index(f) for f in captures.families], device=data.index.device)
    row_place = place[data.index[:, 0]]
    if fold == "all":
        check = data.index[:, 3] % 5 == 1   # no LoRA to spare: validate on some of the training subjects
        return (torch.where(~data.test & ~check)[0], torch.where(~data.test & check)[0], torch.where(data.test)[0], [])
    held = row_place % folds == int(fold)
    rest = [g for g in range(len(order)) if g % folds != int(fold)]
    shuffle = torch.randperm(len(rest), generator=torch.Generator().manual_seed(10 + int(fold))).tolist()
    chosen = torch.tensor([rest[i] for i in shuffle[:max(1, min(5, len(rest) // 4))]], device=place.device)
    check = torch.isin(row_place, chosen)
    names = [n for n, p in zip(captures.names, place.tolist()) if p % folds == int(fold)]
    return (torch.where(~data.test & ~held & ~check)[0], torch.where(~data.test & check)[0],
            torch.where(data.test & held)[0], names)


def train(captures, data, fold, a, device):
    torch.manual_seed(0)
    rows, check, scored, held = split(captures, data, fold, a.folds)
    if not len(rows) or not len(check) or not len(scored):
        raise SystemExit(f"fold {fold}: too few LoRAs or subjects")
    if len(check) > 16384:
        check = check[torch.randperm(len(check), device=device)[:16384]]

    def rms(level, values):
        z = rows[data.index[rows, 1] == level]
        return torch.cat([values(p).square().mean((1, 2, 3)) for p in z.split(4096)]).mean().sqrt()

    residual_size = torch.stack([rms(k, lambda p: srt.perp(data.r[p].float(), data.d[p].float())) for k in range(LEVELS)])
    d_size = torch.stack([rms(k, lambda p: data.d[p].float()) for k in range(LEVELS)])
    text_dim = data.plain.shape[1]
    net = ResidualNet(a.width, text_dim=text_dim).to(device)
    average = ResidualNet(a.width, text_dim=text_dim).to(device)
    average.load_state_dict(net.state_dict())
    print(f"fold {fold}: {sum(p.numel() for p in net.parameters()):,} parameters, left out: {', '.join(held) or 'none'}",
          flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.05)
    run = torch.compile(net) if device.type == "cuda" else net
    share = 1 / torch.bincount(data.index[rows, 0], minlength=len(captures.names)).double()[data.index[rows, 0]]
    chance = (share / share.sum()).cumsum(0)   # every LoRA equally often
    best = None
    for step in range(1, a.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = a.lr * min(1, step / 500) * (0.5 + 0.5 * math.cos(math.pi * (step - 1) / a.steps))
        draw = torch.searchsorted(chance, torch.rand(a.batch, device=device, dtype=torch.double))
        inputs, r, level = data.batch(rows[draw.clamp_max(len(rows) - 1)])
        mirror = (torch.rand(a.batch, device=device) < 0.5)[:, None, None, None]
        x, d, y0, r = (torch.where(mirror, z.flip(3), z) for z in (*inputs[:3], r))
        with autocast(device):
            h = run(x, d / d_size[level][:, None, None, None], y0, *inputs[3:])
        target = srt.perp(r, d) / residual_size[level][:, None, None, None]
        loss = (srt.perp(h.float(), d) - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            keep = min(0.999, step / (step + 9))
            torch._foreach_lerp_(list(average.parameters()), list(net.parameters()), 1 - keep)
        if step % 500 == 0 or step == a.steps:
            p, level = products(average, data, check, residual_size, d_size), data.index[check, 1]
            total = torch.stack([p[level == k].sum(0) for k in range(LEVELS)])
            gain = (total[:, 1] / total[:, 2].clamp_min(1e-20)).clamp(0, 1.5)
            score = ((2 * gain * total[:, 1] - gain ** 2 * total[:, 2]) / total[:, 0]).mean().item()
            print(f"  step {step}: loss {loss.item():.3f}, validation R2 {score:+.3f}", flush=True)
            if best is None or score > best["score"]:
                best = dict(score=score, step=step, gain=gain.cpu(),
                            state={k: v.detach().cpu().clone() for k, v in average.state_dict().items()})
    average.load_state_dict(best["state"])
    p, lora, level = products(average, data, scored, residual_size, d_size), *data.index[scored, :2].T
    gain = best["gain"].to(device)[level]
    error = p[:, 0] - 2 * gain * p[:, 1] + gain ** 2 * p[:, 2]
    scores = {captures.names[c]: (1 - error[lora == c].sum() / p[lora == c, 0].sum()).item() for c in lora.unique().tolist()}
    torch.save(dict(state=best["state"], gain=best["gain"].float(), residual_size=residual_size.cpu(), d_size=d_size.cpu(),
                    width=a.width, text_dim=text_dim, held=held, scores=scores), a.out / f"net-{fold}.pt")
    return scores


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("captures", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fold", nargs="+", help='folds to train, e.g. 0 1 or all (default: every fold, then "all")')
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    device = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    captures = srt.Captures(a.captures)
    data = Data(captures, device)
    unseen, seen = {}, {}
    for fold in a.fold or [*map(str, range(a.folds)), "all"]:
        (seen if fold == "all" else unseen).update(train(captures, data, fold, a, device))
    print()
    for label, scores in (("network, LoRA never seen", unseen), ("network, LoRA seen in training", seen)):
        if scores:
            srt.summarise(label, scores, captures)
    (a.out / "scores.json").write_text(json.dumps(dict(unseen=unseen, seen=seen), indent=1) + "\n")
    return unseen, seen


if __name__ == "__main__":
    main()
