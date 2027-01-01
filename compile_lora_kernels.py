"""Compile kernels to NVIDIA cubins without a GPU. For testing with Triton 3.9."""

import json

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import lora_triton as l


def build(fn, target, types, constants):
    signature = dict(zip(fn.arg_names, types + ["constexpr"] * len(constants), strict=True))
    spec = dict(zip(fn.arg_names[len(types) :], constants, strict=True))
    result = triton.compile(
        ASTSource(fn, signature=signature, constexprs=spec),
        target=target,
        options={"enable_fp_fusion": False, "num_warps": 4},
    )
    assert result.asm["cubin"]
    return len(result.asm["cubin"])


def main():
    for arch in [86, 120]:
        target = GPUTarget("cuda", arch, 32)
        counts = []
        for dtype in ("*fp32", "*bf16"):
            for back in (False, True):
                for d in [128, 384]:
                    for c in ["*fp32", "*bf16"] if dtype == "*fp32" else ["*bf16"]:
                        counts.append(
                            build(
                                l._norm,
                                target,
                                [dtype, c, c, dtype, dtype] + ["i32"] * 7,
                                [1e-6, d, triton.next_power_of_2(d), back],
                            )
                        )
                for hid in [384, 1024, 1152]:
                    counts.append(build(l._gate, target, [dtype] * 3 + ["i32"], [hid, 512, back]))
                for n, h, d in [(64, 6, 64), (256, 6, 64), (1024, 4, 32)]:
                    counts.append(
                        build(
                            l._qk,
                            target,
                            [dtype] + ["*fp32"] * 6 + [dtype, dtype, "i32"],
                            [n, h, d, 1e-6, 8, back],
                        )
                    )
        print(
            json.dumps(dict(triton=triton.__version__, sm=arch, compiled=len(counts), bytes=sum(counts))),
            flush=True,
        )


if __name__ == "__main__":
    main()
