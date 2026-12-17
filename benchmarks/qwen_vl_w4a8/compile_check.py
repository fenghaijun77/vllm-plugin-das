import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from vllm_hcu.patch.qwen_vl_w4a8 import residual, text_ops, vision

for fn, sig, const, warps in [
    (vision._quant1152, ["*bf16", "*i8", "*fp32"], {}, 1),
    (vision._bias_gelu_quant, ["*bf16"] * 3 + ["*i8", "*fp32"], {}, 2),
    (vision._bias_rope, ["*bf16"] * 5 + ["i32", "constexpr"], {"HEADS": 8}, 4),
]:
    src = ASTSource(
        fn,
        signature=dict(zip(fn.arg_names, sig)),
        constexprs=const,
        attrs={
            (i,): [["tt.divisibility", 16]]
            for i, s in enumerate(sig)
            if s.startswith("*")
        },
    )
    result = triton.compile(
        src,
        target=GPUTarget("hip", "gfx936", 64),
        options={"num_warps": warps, "num_stages": 1, "enable_fp_fusion": bool(const)},
    )
    print(fn.__name__, result.metadata, len(result.asm["hsaco"]))

src = ASTSource(
    text_ops._glu_int8,
    signature={"X": "*bf16", "T": "*bf16", "Q": "*i8", "S": "*fp32", "R": "constexpr"},
    constexprs={"R": 4},
)
result = triton.compile(
    src,
    target=GPUTarget("hip", "gfx936", 64),
    options={"num_warps": 4, "num_stages": 1},
)
print("glu", result.metadata, len(result.asm["hsaco"]))

src = ASTSource(
    residual._add_residual,
    signature={
        "X": "*bf16",
        "Bias": "*bf16",
        "Residual": "*bf16",
        "Out": "*bf16",
        "M": "i32",
        "BLOCK": "constexpr",
    },
    constexprs={"BLOCK": 2048},
)
result = triton.compile(
    src,
    target=GPUTarget("hip", "gfx936", 64),
    options={"num_warps": 4, "num_stages": 1},
)
print("residual", result.metadata, len(result.asm["hsaco"]))
