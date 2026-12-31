"""Train an ordinary or a looped LoRA with the same data, noise and learning rate, to compare them.

    python research/looped-loras/train.py --variant plain --data hf:ThalisAI/solstice-van-gogh-lora-dataset \
        --blocks all+pix --lr 2e-4 --steps 5000 --eval-every 250 --out runs/van-gogh-plain
    python research/looped-loras/train.py --variant gates --loop-lr 5 ... --out runs/van-gogh-gates5
    python research/looped-loras/train.py --variant embeddings --loop-lr 1 ... --out runs/van-gogh-emb1

Every other option is train_lora.py's own (python train_lora.py train --help). The training step is that script's plain
text-to-image step: with --variant plain and the same seed, both write the same LoRA. Sliders, paired data, whole
tile sets, --init-lora, --init-b and --compile are not supported here.
"""
import argparse
import json
from pathlib import Path

import looped as L
import torch

T, G = L.T, L.T.G
UNSUPPORTED = ("neg_dir", "set_batch", "consistency", "init_lora", "init_b", "patience", "extra_val", "save")


def train(a, variant, loop_lr):
    used = [f"--{k.replace('_', '-')}" for k in UNSUPPORTED if getattr(a, k)]
    if a.compile != "off":
        used.append("--compile")
    if used:
        raise SystemExit(f"not supported with looped LoRAs: {', '.join(used)}")
    device = G.resolve_device(a.device)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- data: the LoRA's sprites, then the prior sprites (ordinary sprites without the trigger)
    T.open_data(a)
    if T.is_pair_folder(a.data):
        raise SystemExit("paired data is not supported here")
    images, texts, files, may_flip = T.read_data(a)
    keep, held = T.split_val(files, a)
    held_x0 = T.to_x0(images[held][:a.val_max], device)
    held_caps = [T.template(T.with_trigger(a.trigger, texts[i])) for i in held][:a.val_max]
    images, texts, may_flip = images[keep], [texts[i] for i in keep], [may_flip[i] for i in keep]
    n_set = len(texts)
    caps = [T.template(T.with_trigger(a.trigger, t)) for t in texts]
    mirrored = [T.template(T.with_trigger(a.trigger, T.mirror_text(t))) for t in texts]
    flip_ok = [bool(a.flip and f and not T._NO_FLIP.search(t)) for t, f in zip(texts, may_flip)]
    if a.prior_frac > 0:
        p_images, p_texts, p_flip = T.read_prior(a, out, device, texts)
        images = T.np.concatenate([images, p_images])
        caps += [T.template(t) for t in p_texts]
        mirrored += [T.template(T.mirror_text(t)) for t in p_texts]
        flip_ok += [bool(a.flip and f and not T._NO_FLIP.search(t)) for t, f in zip(p_texts, p_flip)]
    text = T.Texts(caps + mirrored + held_caps, device, [name for name, _ in T.ENCODERS])
    ids, ids_mirrored, held_ids = text.ids(caps), text.ids(mirrored), text.ids(held_caps)
    x0_all, flip_ok = T.to_x0(images, device), torch.tensor(flip_ok)

    # --- model and adapters
    model = T.load_teacher(device)
    alpha = T.lora_alpha(a)
    adapters = L.attach(model, a.rank, alpha, a.blocks, a.layers, gates=variant == "gates")
    model.to(device)
    ab = [p for m in adapters.values() for p in (m.A, m.B)]
    base_embeddings, extra = L.embeddings_of(model), []
    if variant == "gates":
        extra = [m.gate for m in adapters.values() if m.gate is not None]
    elif variant == "embeddings":
        extra = [getattr(model, name).weight for name in base_embeddings]
    groups = [dict(params=ab, times=1.0, weight_decay=a.wd)]
    if extra:
        # the embeddings already hold the base model's values: weight decay would pull them toward zero
        groups.append(dict(params=extra, times=loop_lr, weight_decay=0.0 if variant == "embeddings" else a.wd))
    params = ab + extra
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.99))
    print(f"{variant}: {len(adapters)} adapted layers, {sum(p.numel() for p in ab):,} LoRA parameters"
          + (f", {sum(p.numel() for p in extra):,} per-pass values at {loop_lr:g}x the learning rate" if extra else ""),
          flush=True)
    meta = dict(base=T.BASE, rank=a.rank, alpha=alpha, blocks=a.blocks, layers=a.layers, trigger=a.trigger,
                text_encoder=T.format_encoders(T.ENCODERS), variant=variant, loop_lr=loop_lr, lr=a.lr, seed=a.seed,
                train_sprites=n_set)

    def save(name, step):
        change = {n: getattr(model, n).weight - w for n, w in base_embeddings.items()} if variant == "embeddings" else None
        L.save(out / name, adapters, {**meta, "train_steps": step}, change)

    def evaluate(step, log):
        rec = {"step": step, "val": round(T.fixed_eval(model, text, held_x0, held_ids, device), 6)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        if step:
            save(f"lora_{step:06d}.safetensors", step)

    # --- the loop: rectified flow with self-conditioning on half the batch, as train_lora.py trains
    draw = torch.Generator().manual_seed(a.seed)
    draw_encoder = torch.Generator().manual_seed(a.seed + T.ENC_SEED_OFFSET)
    autocast = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and T.PRECISION == "bf16")
    every = a.eval_every if len(held) else 0
    n_prior = int(round(a.batch * a.prior_frac)) if a.prior_frac > 0 else 0
    with open(out / "log.jsonl", "w") as log:
        if len(held):
            evaluate(0, log)
        for step in range(1, a.steps + 1):
            for group in opt.param_groups:
                group["lr"] = a.lr * T.lr_factor(step, 0, a) * group["times"]
            pick = torch.randint(n_set, (a.batch,), generator=draw)
            if n_prior:
                pick[:n_prior] = n_set + torch.randint(len(images) - n_set, (n_prior,), generator=draw)
            flip = flip_ok[pick] & (torch.rand(a.batch, generator=draw) < 0.5)
            row = torch.where(flip, ids_mirrored[pick], ids[pick])
            row = torch.where(torch.rand(a.batch, generator=draw) < a.p_empty, torch.zeros_like(row), row)
            x0 = x0_all[pick.to(device)]
            x0 = torch.where(flip.to(device)[:, None, None, None], x0.flip(-1), x0)
            encoder = T.draw_encoders(T.ENCODERS, a.batch, draw_encoder) if len(T.ENCODERS) > 1 else None
            tokens, mask, pool = text.get(row, encoder)
            t = T.shift_t(torch.sigmoid(torch.randn(a.batch, device=device)), a.flow_shift).clamp(1e-4, 1 - 1e-4)
            noise = torch.randn_like(x0)
            tt = t[:, None, None, None]
            xt, target = (1 - tt) * x0 + tt * noise, noise - x0
            with torch.no_grad(), torch.autocast(**autocast):
                first = model(xt, t, pool, tokens, mask, sc=torch.zeros_like(xt))
            guess = (xt - tt * first.float()).clamp(-1, 1)
            use = torch.rand(a.batch, device=device) < 0.5
            with torch.autocast(**autocast):
                v = model(xt, t, pool, tokens, mask, sc=torch.where(use[:, None, None, None], guess, torch.zeros_like(guess)))
            loss = (T.loss_weights(x0) * (v.float() - target) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % 50 == 0:
                print(f"step {step} loss {loss.item():.4f}", flush=True)
            if every and step % every == 0:
                evaluate(step, log)
    save("lora.safetensors", a.steps)
    print(f"saved {out / 'lora.safetensors'}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=("plain", "gates", "embeddings"), required=True)
    p.add_argument("--loop-lr", type=float, default=1.0,
                   help="learning rate of the gates or embeddings, as a multiple of --lr (default 1)")
    own, rest = p.parse_known_args(argv)
    if own.loop_lr <= 0:
        p.error("--loop-lr must be positive")
    T.train = lambda a: train(a, own.variant, own.loop_lr)   # train_lora.py parses the rest and picks the base model
    T.main(["train", *rest])


if __name__ == "__main__":
    main()
