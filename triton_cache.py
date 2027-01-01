"""Shorter torch.compile startup for models that call the same Triton kernels many times.

PyTorch regenerates a kernel's Triton IR at every call site, several times per graph, only to learn which arguments
it reads and writes. The answer names arguments, so it is the same for each call with equal dtypes and settings.
"""

import copy

import torch

KERNELS = ("fused_adapter", "lora_triton")   # only kernels defined in this repo


def access_key(kernel, kwargs):
    """Everything generate_ttir reads for this call, or None when the call is not a plain one."""
    from torch._inductor.ir import TensorBox
    from torch._subclasses.fake_tensor import is_fake_tensor

    if getattr(getattr(kernel, "fn", None), "__module__", None) not in KERNELS:
        return None
    key = [id(kernel)]   # kernels are module globals, so their ids stay unique
    for name, value in kwargs.items():
        if isinstance(value, TensorBox) or is_fake_tensor(value):
            key.append((name, "tensor", value.dtype))
        elif value is None or type(value) in (bool, int, float, str, torch.dtype):
            key.append((name, type(value), value))
        else:   # real tensors, symbolic sizes, descriptors
            return None
    return tuple(key)


def install():
    """Remember the analysis within this process. Returns False, changing nothing, if PyTorch has no such function."""
    try:
        from torch._higher_order_ops import triton_kernel_wrap as wrap
        plain = wrap.identify_accessed_tensors
    except (ImportError, AttributeError):
        return False
    if hasattr(plain, "known"):
        return True
    known = {}

    def identify_accessed_tensors(kernel, kwargs, tma_descriptor_metadata):
        key = None if tma_descriptor_metadata else access_key(kernel, kwargs)
        if key is None:
            return plain(kernel, kwargs, tma_descriptor_metadata)
        if key not in known:
            known[key] = plain(kernel, dict(kwargs), tma_descriptor_metadata)
        return copy.deepcopy(known[key])

    identify_accessed_tensors.known, identify_accessed_tensors.plain = known, plain
    wrap.identify_accessed_tensors = identify_accessed_tensors
    return True
