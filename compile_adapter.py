"""Offline cubin coverage for the adapter paths, including the two BF16 input dtypes."""

import json

import triton
from triton.backends.compiler import GPUTarget

from compile_lora_kernels import build
from fused_adapter import _project, _weights


def main():
    for arch in [86, 120]:
        target = GPUTarget("cuda", arch, 32)
        count = 0
        for k, n, r in [
            (384, 384, 8),
            (384, 384, 16),
            (384, 384, 32),
            (384, 1152, 16),
            (384, 2304, 16),
            (384, 2048, 16),
            (1152, 384, 16),
            (1024, 384, 16),
            (128, 128, 16),
        ]:
            for dt in ["*fp32", "*bf16"]:
                bf = dt == "*bf16"
                rp = max(r, 16)
                for reverse, save, dx in [
                    (False, False, True),
                    (False, True, True),
                    (True, True, False),
                    (True, True, True),
                ]:
                    for out in [dt, "*fp32"] if bf and reverse and dx else [dt]:
                        dims = [n, k] if reverse else [k, n]
                        build(
                            _project,
                            target,
                            [dt, "*fp32", "*fp32", dt, out, dt, "i32", "fp32"],
                            dims + [r, rp, 16, 64, 64, reverse, save, dx, 1, bf, False],
                        )
                        count += 1
                build(
                    _weights,
                    target,
                    [dt] * 4 + ["*fp32", "*fp32", "i32", "fp32"],
                    [k, n, r, rp, 64, 32, bf, False],
                )
                count += 1
            print(
                json.dumps(dict(sm=arch, shape=[k, n, r], compiled=count, triton=triton.__version__)),
                flush=True,
            )


if __name__ == "__main__":
    main()
