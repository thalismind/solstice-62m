"""Checks that the training optimizations suit the captions and sprites of one run. Used by train_lora.py."""

import torch

# The same limits as bench_lora_fast.py, on one batch.
LOSS, GRAD, COSINE = 0.01, 0.05, 0.999


def check_trim(full, trimmed, ids):
    """Every caption that training can draw must keep all its tokens in the trimmed text, with every text encoder."""
    ids = torch.unique(ids)
    width = trimmed.sets[0][0].shape[1]
    for (tok0, mask0, _), (tok, mask, _) in zip(full.sets, trimmed.sets, strict=True):
        if tok.shape[1] != width or mask.shape[1] != width or len(tok) != len(tok0):
            raise SystemExit("--trim-prompt: trimmed tokens, mask and captions do not line up")
        need = mask0[ids]
        cut = ids[(mask[ids].sum(1) != need.sum(1)) | need[:, width:].any(1)]
        if len(cut):
            raise SystemExit(f"--trim-prompt: {len(cut)} captions do not fit in {width} tokens, e.g. "
                             f"{full.strings[int(cut[0])]!r}. Turn off --trim-prompt")
        # (a part at a time: large sets do not fit in memory twice)
        if not all(torch.equal(tok[i], tok0[i][:, :width]) and torch.equal(mask[i], mask0[i][:, :width])
                   for i in ids.split(256)):
            raise SystemExit("--trim-prompt changed the caption embeddings. Turn off --trim-prompt")


def check_rows(text, sid, count):
    """Rows for the comparison batch: the longest captions of the run, spread over distinct sprites."""
    length = torch.stack([mask[sid].sum(1) for _, mask, _ in text.sets]).amax(0)
    order = length.argsort(descending=True, stable=True)
    return order.repeat(-(-count // len(order)))[:count]


def _differences(got, ref):
    (loss, grad), (loss0, grad0) = got, ref
    if not (torch.isfinite(loss) and torch.isfinite(grad).all()):
        return "the loss or gradient is not finite"
    d_loss = float((loss - loss0).abs() / loss0.abs().clamp(min=1e-12))
    size = grad0.norm().clamp(min=1e-30)
    d_grad = float((grad - grad0).norm() / size)
    cosine = float(torch.dot(grad, grad0) / (size * grad.norm().clamp(min=1e-30))) if d_grad else 1.0
    text = f"loss difference {d_loss:.3%}, gradient difference {d_grad:.2%}, gradient cosine {cosine:.5f}"
    return text, d_loss <= LOSS and d_grad <= GRAD and cosine >= COSINE


def compare_batch(run, features):
    """run(names) -> (loss, flat gradient) of one fixed batch with only those optimizations on.
    Stop unless all of them together agree with plain training, and name the ones that do not."""
    ref = run(())
    if not (torch.isfinite(ref[0]) and torch.isfinite(ref[1]).all()):
        raise SystemExit("the loss or gradient is not finite on a batch of this data, even with every optimization "
                         "off: check the data, --init-lora and --precision")

    def test(names):
        out = _differences(run(names), ref)
        return (out, False) if isinstance(out, str) else out

    text, ok = test(features)
    if ok:
        return text
    bad = [(name, *test((name,))) for name in features] if len(features) > 1 else [(features[0], text, False)]
    bad = [f"  {name}: {why}" for name, why, good in bad if not good]
    raise SystemExit("optimized training does not match plain training on this data (" + text + ")\n"
                     + ("\n".join(["turn off:"] + bad) if bad else "each one passes alone: turn some of them off")
                     + "\n(--no-check-optimizations skips this check)")
