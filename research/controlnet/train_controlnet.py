"""Train a ControlNet branch for one kind of map on a folder or pack of captioned sprites. The maps come from the sprites
themselves: edge, scribble and rough are computed on the way, depth, segmentation and pose are read from a file (estimate.py).

    python research/controlnet/train_controlnet.py --kind edge --data my-sprites --val-frac 0.05 --eval-every 1000 --out runs/edge
    python research/controlnet/train_controlnet.py --kind depth --maps depth.npz --data my-sprites ... --out runs/depth
    python research/controlnet/train_controlnet.py --kind inpaint --maps segmentation.npz --data my-sprites ... --out runs/inpaint
    python research/controlnet/train_controlnet.py --kind view --maps groups.json --held-ids held.txt --data my-sprites ... --out runs/view
    python research/controlnet/train_controlnet.py --kind rough --maps segmentation.npz --data my-sprites ... --out runs/rough
    python research/controlnet/train_controlnet.py --kind union --maps depth.npz segmentation.npz pose.npz --data my-sprites ... --out runs/union

union: one net for all kinds in maps.py's UNION, one or more at a time. Every kind comes first equally often, with a sprite that has
its map; a second and third kind of the same sprite join it on --shares of the rows. Only 0.1 of the captions of rows with an
inpaint or rough map are left empty. "val" is the mean over the kinds, each alone ("val_KIND"); "val_all" has all maps of a sprite.

The options are train_lora.py's own (python train_lora.py train --help), and so are the data reading, captions, mirroring,
text encoders, loss, learning rate schedule and validation. The base model is frozen. Different defaults: batch 32, half
of the captions left empty (--p-empty 0.5, as in the paper; 0.1 for inpaint and rough, which would otherwise learn to guess
from what they are given instead of reading the prompt, and for view, which needs to read which side is asked for), Prism 60M, no prior sprites. LoRA options such as --rank do
nothing here, and the options in UNSUPPORTED stop the run.

Ctrl-C or a TERM signal pauses the run: it finishes the step, writes state.pt next to the log and ends. The same command with
--resume goes on from there, with the same random draws as an uninterrupted run. state.pt is also written at every evaluation.
"""
import argparse
import json
import signal
import time
from pathlib import Path

import controlnet as C
import maps as M
import torch

import train_lora as T   # controlnet.py puts the repository on the path

G = T.G
DEFAULTS = ["--batch", "32", "--p-empty", "0.5", "--text-encoder", "prism-60m", "--prior-frac", "0", "--warmup", "500"]
FEW_EMPTY = (*M.PARTS, *M.VIEWS)
UNSUPPORTED = ("neg_dir", "set_batch", "consistency", "init_lora", "init_b", "patience", "extra_val", "score_images",
               "adaptive_repeats", "caption_mix", "epoch_shuffle", "extend_to", "prior_frac")


def train(a, kind, maps_file="", held_ids="", draw=16, resume=False, only_view=0.5, shares=(0.5, 0.35, 0.15)):
    union = kind == "union"   # maps_file is a list then
    used = [f"--{k.replace('_', '-')}" for k in UNSUPPORTED if getattr(a, k)]
    if used:
        raise SystemExit(f"not supported here: {', '.join(used)}")
    device = G.resolve_device(a.device)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    T.open_data(a)
    if T.is_pair_folder(a.data):
        raise SystemExit("paired data is not supported here")
    images, texts, files, may_flip = T.read_data(a)
    texts_all = texts
    if held_ids:
        a.val_names = {line.strip() for line in open(held_ids) if line.strip()}
    keep, held = T.split_val(files, a)
    open_maps = lambda: M.Several(maps_file, files) if union else M.Maps(kind, maps_file, files)
    source = open_maps()
    if union:
        print("sprites with a map: " + ", ".join(f"{k} {n}" for k, n in zip(source.kinds, source.has.sum(0).tolist())), flush=True)
    if source.missing:
        print(f"{len(source.missing)} of {len(files)} sprites have no {kind} map and are left out", flush=True)
        keep, held = (T.np.setdiff1d(rows, source.missing) for rows in (keep, held))
    if source.pairs is not None and {source.pairs.of[i][0] for i in keep} & {source.pairs.of[i][0] for i in held}:
        raise SystemExit("hold out whole groups: --held-ids names sprites whose other views are in the training")
    held = held[:a.val_max]
    held_source, source = open_maps().keep(held), source.keep(keep)
    if len(held_source.missing) and held_source.pairs is not None:   # --val-max cut a group in two
        whole = T.np.setdiff1d(T.np.arange(len(held)), held_source.pairs.missing)
        held = held[whole]
        held_source.keep(whole)
        held_source.missing = []
    held_x0, held_caps = T.to_x0(images[held], device), [T.template(texts[i]) for i in held]
    images, texts, may_flip = images[keep], [texts[i] for i in keep], [may_flip[i] for i in keep]
    caps = [T.template(T.with_trigger(a.trigger, t)) for t in texts]
    mirrored = [T.template(T.with_trigger(a.trigger, T.mirror_text(t))) for t in texts]
    flip_ok = torch.tensor([bool(a.flip and f and not T._NO_FLIP.search(t)) for t, f in zip(texts, may_flip)])
    short = []
    if source.pairs is not None:   # captions of the view's words alone: then only the other sprite can tell who it is
        held_caps = [T.template(M.view_words(texts_all[i])) if n % 2 else c for n, (i, c) in enumerate(zip(held, held_caps))]
        short = [T.template(f(M.view_words(t))) for f in (str, T.mirror_text) for t in texts]
    text = T.Texts(caps + mirrored + held_caps + short, device, [name for name, _ in T.ENCODERS])
    ids, ids_mirrored, held_ids_ = text.ids(caps), text.ids(mirrored), text.ids(held_caps)
    ids_short = text.ids(short).view(2, -1) if short else None
    x0_all = T.to_x0(images, device)
    source.sprites, held_source.sprites = x0_all, held_x0

    model = T.load_teacher(device)
    control = C.attach(model, {k: M.CHANNELS.get(k, 3) for k in source.kinds} if union else M.CHANNELS.get(kind, 3), reference=kind == "view")
    # as in train_lora.py: only the training step is compiled, hooks and branch included
    run_model = model if a.compile == "off" else torch.compile(model, mode=None if a.compile == "default" else a.compile)
    params = list(control.branch.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.99))
    print(f"{len(texts)} sprites, {len(held)} held out; {sum(p.numel() for p in params) / 1e6:.2f}M trainable parameters, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M frozen", flush=True)
    meta = dict(kind=kind, base=T.BASE, text_encoder=T.format_encoders(T.ENCODERS), lr=a.lr, batch=a.batch, seed=a.seed,
                caption_dropout=a.p_empty, flow_shift=a.flow_shift, **T.schedule_meta(a))

    if union:
        meta["shares"] = ",".join(f"{s:g}" for s in shares)
        held_maps = held_source.get(held_x0, torch.arange(len(held)), held_source.has) if len(held) else None
    else:
        held_maps = held_source.get(held_x0, torch.arange(len(held))) if len(held) else None

    def union_loss(kinds):
        """The held-out loss with these kinds of map, over the sprites that have one; with all kinds, each has what it has."""
        use = torch.tensor([k in kinds for k in held_source.kinds])
        rows, total = (held_source.has & use).any(1).nonzero()[:, 0], 0.0
        for part in rows.split(64):
            control.map, control.present = {k: held_maps[k][part.to(device)] for k in kinds}, held_source.has[part] & use
            total += T.fixed_eval(model, text, held_x0[part.to(device)], held_ids_[part.to(held_ids_.device)], device) * len(part)
        control.map = control.present = None
        return round(total / max(len(rows), 1), 6)

    def held_loss(with_map):
        """train_lora.py's fixed evaluation, in the same batches of 64 it uses, each with its own sprites' maps."""
        total = 0.0
        for i in range(0, len(held), 64):
            part = held_x0[i:i + 64]
            control.map = held_maps[i:i + 64] if with_map else None
            total += T.fixed_eval(model, text, part, held_ids_[i:i + 64], device) * len(part)
        return total / len(held)

    def evaluate(step, log):
        if union:
            each = {f"val_{k}": union_loss([k]) for k in held_source.kinds}
            rec = {"step": step, "val": round(sum(each.values()) / len(each), 6), **each, "val_all": union_loss(held_source.kinds)}
        else:
            rec = {"step": step, "val": round(held_loss(True), 6)}
        if step == 0:
            rec["base"] = round(held_loss(False), 6)
        if draw:   # Regular draws held-out captions, with and without their sprites' maps
            n = min(draw, len(held))
            if union:   # one kind each, in turn
                place = [next(k for k in range(i, i + len(held_source.kinds)) if held_source.has[i, k % len(held_source.kinds)]) % len(held_source.kinds) for i in range(n)]
                maps, present = {k: m[:n] for k, m in held_maps.items()}, torch.nn.functional.one_hot(torch.tensor(place), len(held_source.kinds)).bool()
                rows = [held_x0[:n], torch.cat([M.picture(k, maps[k][i:i + 1]) for i, k in enumerate(held_source.kinds[p] for p in place)])]
            else:
                maps, rows = held_maps[:n], [held_x0[:n], M.picture(kind, held_maps[:n], held_x0[:n])]
            for use in (False, True):
                control.map = maps if use else None
                if union:
                    control.present = present if use else None
                rows.append(T.sample_batch(model, text, held_ids_[:n], list(range(n)), device))
            rec["overlap_plain"], rec["overlap"] = (round(C.overlap(r, M.shape(held_x0[:n])).mean().item(), 4) for r in rows[2:])
            C.sheet(rows).save(out / f"held_{step:06d}.png")
        control.map = None
        if union:
            control.present = None
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        if step:
            C.save(control, out / f"control_{step:06d}.safetensors", {**meta, "train_steps": step})

    pick_gen = torch.Generator().manual_seed(a.seed)
    map_gen = torch.Generator().manual_seed(a.seed + 1)
    encoder_gen = torch.Generator().manual_seed(a.seed + T.ENC_SEED_OFFSET)
    autocast = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and T.PRECISION == "bf16")
    losses, start, first_step = [], None, 1
    generators = dict(pick=pick_gen, map=map_gen, encoder=encoder_gen)

    def save_state(step):
        state = dict(step=step, steps=a.steps, kind=kind, branch=control.branch.state_dict(), optimizer=opt.state_dict(),
                     generators={k: g.get_state() for k, g in generators.items()}, rng=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        torch.save(state, out / "state.part")
        (out / "state.part").replace(out / "state.pt")   # never half a file

    if resume:
        state = torch.load(out / "state.pt", map_location="cpu", weights_only=True)
        if (state["steps"], state["kind"]) != (a.steps, kind):
            raise SystemExit(f"{out / 'state.pt'} is from a {state['kind']} run of {state['steps']} steps")
        control.branch.load_state_dict(state["branch"])
        opt.load_state_dict(state["optimizer"])
        for k, g in generators.items():
            g.set_state(state["generators"][k])
        torch.set_rng_state(state["rng"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"], device)
        first_step = state["step"] + 1
        print(f"resumed after step {state['step']}", flush=True)
    asked_to_pause = []
    handlers = {s: signal.signal(s, lambda *_: asked_to_pause.append(1)) for s in (signal.SIGTERM, signal.SIGINT)}
    with open(out / "log.jsonl", "a" if resume else "w") as log:
        if len(held) and not resume:
            evaluate(0, log)
        for step in range(first_step, a.steps + 1):
            for group in opt.param_groups:
                group["lr"] = a.lr * T.lr_factor(step, 0, a)
            if union:
                pick, present = source.pick(a.batch, pick_gen, shares)
            else:
                pick = torch.randint(len(texts), (a.batch,), generator=pick_gen) if source.pairs is None else source.pairs.pick(a.batch, pick_gen)
            flip = flip_ok[pick] & (torch.rand(a.batch, generator=pick_gen) < 0.5)
            row = torch.where(flip, ids_mirrored[pick], ids[pick])
            if ids_short is not None:
                row = torch.where(torch.rand(a.batch, generator=pick_gen) < only_view, ids_short[flip.long(), pick], row)
            p_empty = a.p_empty
            if union:
                few = torch.tensor([k in FEW_EMPTY for k in source.kinds])
                p_empty = torch.where((present & few).any(1), min(a.p_empty, 0.1), a.p_empty)
            row = torch.where(torch.rand(a.batch, generator=pick_gen) < p_empty, torch.zeros_like(row), row)
            x0 = x0_all[pick.to(device)]
            x0 = torch.where(flip.to(device)[:, None, None, None], x0.flip(-1), x0)
            encoder = T.draw_encoders(T.ENCODERS, a.batch, encoder_gen) if len(T.ENCODERS) > 1 else None
            tokens, mask, pool = text.get(row, encoder)
            # the base model's own objective: rectified flow, its own estimate fed back on half of the batch
            t = T.shift_t(torch.sigmoid(torch.randn(a.batch, device=device)), a.flow_shift).clamp(1e-4, 1 - 1e-4)
            noise, tt = torch.randn_like(x0), t[:, None, None, None]
            xt = (1 - tt) * x0 + tt * noise
            if union:
                control.map, control.present = source.get(x0, pick, present, flip, map_gen), present.to(device)
            else:
                control.map = source.get(x0, pick, flip, map_gen)
            with torch.autocast(**autocast):
                with torch.no_grad():
                    first = run_model(xt, t, pool, tokens, mask, sc=torch.zeros_like(xt))
                again = torch.rand(a.batch, device=device) < 0.5
                guess = torch.where(again[:, None, None, None], (xt - tt * first.float()).clamp(-1, 1), 0.0)
                v = run_model(xt, t, pool, tokens, mask, sc=guess)
            loss = (T.loss_weights(x0) * (v.float() - (noise - x0)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            control.map = None
            losses.append(loss.detach())
            if asked_to_pause and step < a.steps:
                save_state(step)
                print(f"paused after step {step}; go on with --resume", flush=True)
                break
            if step % 10 == 0 and start is None:   # the first steps are slower
                losses[-1].item()
                start = (step, time.time())
            if step % 50 == 0 or step == a.steps:
                rec = {"step": step, "loss": round(torch.stack(losses).mean().item(), 5)}
                losses.clear()
                if start and step > start[0]:
                    rec["s_per_step"] = round((time.time() - start[1]) / (step - start[0]), 4)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
            if len(held) and a.eval_every and step % a.eval_every == 0:
                evaluate(step, log)
                save_state(step)
                start = None   # s_per_step leaves the evaluations out
            elif step in a.save:
                C.save(control, out / f"control_{step:06d}.safetensors", {**meta, "train_steps": step})
        else:
            C.save(control, out / "control.safetensors", {**meta, "train_steps": a.steps})
            print(f"saved {out / 'control.safetensors'}", flush=True)
    for s, handler in handlers.items():
        signal.signal(s, handler)
    if device.type == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=(*M.KINDS, "union"), required=True)
    p.add_argument("--maps", nargs="+", default=[""], help=f"the file estimate.py wrote, for {', '.join(M.STORED)}; for {' and '.join(M.PARTS)}, a segmentation file (optional); for view, which sprites belong together, {{name: [group, view]}} as JSON; for union, one file for each of {', '.join(M.STORED)}")
    p.add_argument("--shares", type=float, nargs="+", default=[0.5, 0.35, 0.15], help="union: how often a row has one map, two, three (default 0.5 0.35 0.15)")
    p.add_argument("--held-ids", default="", help="file of names or pack ids to hold out, one per line, instead of --val-frac")
    p.add_argument("--draw", type=int, default=16, help="held-out sprites drawn at each evaluation (default 16; 0: none)")
    p.add_argument("--only-view", type=float, default=0.5, help="view: share of the captions cut down to the view's words (default 0.5)")
    p.add_argument("--resume", action="store_true", help="go on from --out's state.pt")
    own, rest = p.parse_known_args(argv)
    if own.kind != "union" and len(own.maps) > 1:
        p.error(f"--kind {own.kind} reads one --maps file")
    original = T.train
    T.train = lambda a: train(a, own.kind, own.maps if own.kind == "union" else own.maps[0], own.held_ids, own.draw, own.resume, own.only_view, own.shares)   # train_lora.py parses the rest and picks the base model
    try:
        T.main(["train", *DEFAULTS, *(["--p-empty", "0.1"] if own.kind in FEW_EMPTY else []), *rest])
    finally:
        T.train = original


if __name__ == "__main__":
    main()
