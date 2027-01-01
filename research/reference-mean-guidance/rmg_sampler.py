"""Reference-Mean Guidance for the public Solstice backend. No changes to generate.py needed."""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

from reference_mean import ReferenceMeanGuidance

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402

# Only the uniform-grid solvers implemented below.
SAMPLERS = ("euler", "heun", "fireflow")


def make_rmg(images, strength, temperature=64., cutoff=.15):
    """Prepare a shared Reference-Mean Guidance bank from a sequence of paths or PIL images."""

    def grid(image):
        if isinstance(image, Image.Image):
            return G.init_from_image(image)
        with Image.open(image) as source:
            return G.init_from_image(source)

    if not images:
        raise ValueError("RMG needs at least one image")
    return ReferenceMeanGuidance(torch.cat([grid(image) for image in images]), strength, temperature, cutoff)


@torch.inference_mode()
def sample(backend, condition, uncondition, steps, guidance, seed, sampler="euler", batch=1, palette=None,
           init=None, strength=1.0, reference=None, reference_until=1.0, seeds=None, source_condition=None, rmg=None):
    """Solstice sample() with RMG on the return leg only. See generate.py for the other options."""
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {', '.join(SAMPLERS)}")
    if steps < 1:
        raise ValueError("steps must be positive")
    if seeds is not None and len(seeds) != batch:
        raise ValueError("seeds needs one seed per row")

    def rows(c):
        if c.shape[0] == batch:
            return c
        if c.shape[0] != 1:
            raise ValueError(f"a condition has {c.shape[0]} rows for a batch of {batch}")
        return c.expand(batch, *c.shape[1:])

    condition = tuple(rows(c) for c in condition)
    uncondition = tuple(rows(c) for c in uncondition)
    if source_condition is not None and init is None:
        raise ValueError("source_condition needs an init image")
    if init is not None and (strength < 1.0 or source_condition is not None):
        if not 0.0 < strength <= 1.0:
            raise ValueError("strength must be in (0, 1]")
        init = init.to(backend.device, torch.get_default_dtype()).expand(batch, -1, -1, -1)
        steps = max(1, round(steps * strength))
        schedule = torch.linspace(strength, 0, steps + 1).tolist()
    else:
        schedule = torch.linspace(1, 0, steps + 1).tolist()
    if reference is not None:
        if not getattr(backend, "sc_input", backend.self_cond):
            raise ValueError("a reference picture needs a model with a self-conditioning input (a .safetensors "
                             "Regular or Turbo model, or the Regular ONNX export)")
        reference = reference.to(backend.device, torch.get_default_dtype()).expand(batch, -1, -1, -1)
    if source_condition is not None:
        source_condition = tuple(rows(c) for c in source_condition)
        x = _integrate(backend, init, schedule[::-1], sampler, source_condition, uncondition, 1.0)
    else:
        noise = []
        for i in range(batch):
            generator = torch.Generator(device=backend.device).manual_seed(seed + i if seeds is None else seeds[i])
            noise.append(torch.randn((1, 4, 32, 32), generator=generator, device=backend.device))
        x = torch.cat(noise)
        if init is not None and strength < 1.0:
            x = (1 - strength) * init + strength * x
    if rmg is not None:
        rmg = rmg.to(x.device) if rmg.active(schedule[0]) else None
    if (getattr(backend, "engine", None) is not None and backend.guided and sampler == "euler" and palette is None
            and reference is None and rmg is None):
        # Flare: the whole Euler loop of a guidance-distilled model in one CUDA graph replay (text to image and image
        # to image alike: the schedule is passed as is)
        tokens, mask, pool = condition
        return backend.engine.sample(x, tokens, mask, pool, guidance, times=schedule)
    x = _integrate(backend, x, schedule, sampler, condition, uncondition, guidance, palette, reference, reference_until,
                   rmg)
    return x if palette is None else palette.finish(x)


def _integrate(backend, x, schedule, sampler, condition, uncondition, guidance, palette=None, reference=None,
               reference_until=1.0, rmg=None):
    """One leg, in either direction. No velocity or self-conditioning history crosses the turnaround."""
    state = {"sc": None}  # self-conditioning input: the previous evaluation's x0 estimate

    def velocity(x, t):
        sc = reference if reference is not None and t >= reference_until - 1e-6 else state["sc"]
        conditional = backend.call(x, t, condition, guidance, sc)
        if backend.guided or guidance == 1.0 or t > 0.75 + 1e-5:
            v = conditional
        else:
            unconditional = backend.call(x, t, uncondition, guidance, sc)
            v = unconditional + guidance * (conditional - unconditional)
        if rmg is not None:
            v = rmg(x, t, v)
        if palette is not None and t > 0:   # the edited x0 estimate gives the velocity (and the next sc input)
            v = (x - palette(x - t * v, t)) / t
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    # Deng et al., FireFlow (arXiv:2412.07517): after the first step the previous midpoint velocity
    # predicts the next midpoint. Only the newly evaluated midpoint advances the full step.
    midpoint = None
    for i, (t0, t1) in enumerate(zip(schedule, schedule[1:])):
        dt = t1 - t0
        if sampler == "fireflow":
            predictor = velocity(x, t0) if midpoint is None else midpoint
            midpoint = velocity(x + (dt / 2) * predictor, t0 + dt / 2)
            v = midpoint
        else:
            v = velocity(x, t0)
            if sampler == "heun" and i < len(schedule) - 2:
                v = 0.5 * (v + velocity(x + dt * v, t1))
        x = x + dt * v
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--prompts-file", type=Path, help="one prompt per line; --output is a folder")
    parser.add_argument("--pack", type=int, default=32, help="prompts per pass")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--sampler", choices=SAMPLERS)
    parser.add_argument("--guidance", type=float, default=4.)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rmg-image", type=Path, action="append", required=True, help="repeat for each clean sprite")
    parser.add_argument("--rmg-strength", type=float, required=True, help="peak endpoint correction (0 disables)")
    parser.add_argument("--rmg-temperature", type=float, default=64.)
    parser.add_argument("--rmg-cutoff", type=float, default=.15)
    parser.add_argument("--tileset", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tileset:
        parser.error("--tileset does not support --rmg-image")
    if args.pack < 1 or (args.steps is not None and args.steps < 1):
        parser.error("--pack and --steps must be positive")
    try:
        guide = make_rmg(args.rmg_image, args.rmg_strength, args.rmg_temperature, args.rmg_cutoff)
        prompts = G.read_prompts(args.prompts_file) if args.prompts_file else [args.prompt]
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if not prompts:
        parser.error("empty prompts file")
    out = args.output or Path("sprites" if args.prompts_file else "sprite.png")
    if args.prompts_file:
        out.mkdir(parents=True, exist_ok=True)
    device = G.resolve_device(args.device)
    backend = G.make_backend(args.checkpoint, device)
    steps, sampler = args.steps or backend.steps, args.sampler or backend.sampler
    encoder = G.TextEncoder(G.DEFAULT_TEXT_ENCODER, device)
    extra = [("RMG images", ", ".join(p.name for p in args.rmg_image)), ("RMG strength", guide.strength),
             ("RMG temperature", guide.temperature), ("RMG cutoff", guide.cutoff)]
    for start in range(0, len(prompts), args.pack):
        rows = prompts[start:start + args.pack]
        c, u = encoder.encode_many(rows) if args.prompts_file else encoder.encode(rows[0])
        x = sample(backend, c, u, steps, args.guidance, args.seed, sampler, batch=len(rows),
                   seeds=[args.seed] * len(rows), rmg=guide)
        for i, (prompt, image) in enumerate(zip(rows, G.to_images(x)), start + 1):
            path = out / f"{i}-{args.seed}.png" if args.prompts_file else out
            params = G.a1111_parameters(prompt, steps=steps, sampler=sampler, guidance=args.guidance, seed=args.seed,
                                        checkpoint=args.checkpoint, text_encoder=G.DEFAULT_TEXT_ENCODER, extra=extra)
            G.save_image(image, path, params)
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
