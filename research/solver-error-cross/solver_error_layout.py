"""CPU-only layout control. The observations are invented, not an encoder run."""
import hashlib
import json

import torch


def logical(t):
    return t.numpy().tobytes(order='C')


def check(states, pool, mask, *, replay):
    for t, shape, dtype in [(states, (2, 64, 2304), torch.float32), (pool, (2, 2304), torch.float32),
                            (mask, (2, 64), torch.bool)]:
        if (type(t) is not torch.Tensor or t.device.type != 'cpu' or t.layout != torch.strided or t.requires_grad
                or t.dtype != dtype or tuple(t.shape) != shape or not torch.isfinite(t).all()):
            raise ValueError('invalid observation')
    if not replay and not states.is_contiguous():
        raise ValueError('source layout')
    if not torch.equal((states != 0).any(2), mask):
        raise ValueError('mask mismatch')
    # Canonicalize only the replay reduction operand. Do not replace the observed pool.
    h = states.contiguous() if replay else states
    expected = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1).float()
    if logical(pool) != logical(expected):
        raise ValueError('pool mismatch')


def observations():
    mask = torch.zeros(2, 64, dtype=torch.bool, device='cpu')
    mask[0, :37] = True
    h = torch.full((2, 64, 2304), -3., dtype=torch.float32, device='cpu')
    h[0, :37, 17] = 2**-22
    h[0, 0, 17], h[0, 36, 17] = 4., -4.
    h[0, :37, 29] = h[0, :37, 17].flip(0)
    h *= mask.unsqueeze(-1)
    pool = h.sum(dim=1) / torch.tensor([[37.], [1.]], device='cpu', dtype=torch.float32)
    return h, pool, mask


def transports(h):
    yield 'C', h
    yield 'sequence_dense', h.permute(2, 0, 1).contiguous().permute(1, 2, 0)
    padded = h.new_full((2, 64, 3*h.shape[2]), float('nan'))
    padded[..., 2::3] = h
    yield 'offset', padded[..., 2::3]


def layout_report():
    h, pool, mask = observations()
    check(h, pool, mask, replay=False)
    rows = {}
    for name, view in transports(h):
        check(view, pool, mask, replay=True)
        native = view.sum(1) / mask.sum(1, keepdim=True).clamp_min(1).float()
        rows[name] = dict(strides=list(view.stride()), logical_sha256=hashlib.sha256(logical(view)).hexdigest(),
                          native_means=native[0, [17, 29]].tolist(), native_matches=logical(native) == logical(pool))
    return dict(torch=str(torch.__version__), observed=pool[0, [17, 29]].tolist(), layouts=rows)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps(layout_report(), indent=2))
