# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tune GDN convolution launches and fuse large-chunk SiLU and INT8 quantization."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _glu_int8(X, T, Q, S, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, 512)
    p = i[:, None] * 1024 + j[None, :]
    gate = tl.load(X + p).to(tl.uint16, bitcast=True).to(tl.int32)
    up = tl.load(X + p + 512).to(tl.float32)
    a = tl.load(T + gate).to(tl.float32)
    y = (a * up).to(tl.bfloat16).to(tl.float32)
    m = tl.maximum(tl.max(tl.abs(y), 1), 1.0e-10)
    tl.store(
        Q + i[:, None] * 512 + j[None, :],
        libdevice.nearbyint(y * (127.0 / m)[:, None]).to(tl.int8),
    )
    tl.store(S + i, m / 127.0)


@lru_cache(None)
def silu_table(device):
    from aiter import moe_c_silu_and_mul

    x = torch.ones((65536, 1024), device=device, dtype=torch.bfloat16)
    x[:, :512] = (
        torch.arange(65536, device=device, dtype=torch.int32)
        .to(torch.uint16)
        .view(torch.bfloat16)[:, None]
    )
    y = x.new_empty((65536, 512))
    moe_c_silu_and_mul(y, x)
    return y[:, 0].contiguous()


def glu(x, rows=4):
    assert x.is_contiguous() and x.shape[1] == 1024 and x.shape[0] % rows == 0
    q = torch.empty((x.size(0), 512), device=x.device, dtype=torch.int8)
    s = torch.empty((x.size(0), 1), device=x.device, dtype=torch.float32)
    _glu_int8[(x.size(0) // rows,)](
        x, silu_table(x.device), q, s, rows, num_warps=rows, num_stages=1
    )
    return q, s


class Conv:
    """Keep BLOCK_M, sequence metadata and all cache writes in the upstream kernel."""

    def __init__(self, original, config, check=False):
        self.original = original
        self.config = config
        self.check = check
        self.seen = set()

    def __getitem__(self, grid):
        launch = self.original[grid]

        def run(*args, **kw):
            x, state, out = args[0], args[3], args[13]
            if not (
                x.size(0) == 8192
                and x.size(1) >= 1024
                and x.stride(0) == 1
                and kw.get("BLOCK_M") == 8
                and kw.get("KERNEL_WIDTH") == 4
                and state is not None
                and not torch.cuda.is_current_stream_capturing()
            ):
                return launch(*args, **kw)
            tuned = dict(
                kw, BLOCK_N=self.config[0], num_warps=self.config[1], num_stages=1
            )
            if x.size(1) not in self.seen:
                self.seen.add(x.size(1))
                print(
                    "[conv]",
                    x.shape,
                    x.dtype,
                    x.stride(),
                    state.shape,
                    state.stride(),
                    kw,
                    flush=True,
                )
                if self.check:
                    ref = list(args)
                    # The state is a strided view into the shared KV arena. The
                    # kernel receives the original strides as separate arguments.
                    # Run both passes on the same view, restoring its initial values.
                    initial = state.clone()
                    ref[13] = torch.empty_strided(
                        out.shape, out.stride(), dtype=out.dtype, device=out.device
                    ).copy_(out)
                    launch(*ref, **kw)
                    expected = state.clone()
                    state.copy_(initial)
                    result = launch(*args, **tuned)
                    assert torch.equal(out.view(torch.int16), ref[13].view(torch.int16))
                    assert torch.equal(
                        state.view(torch.int16), expected.view(torch.int16)
                    )
                    print("[verified] conv+state", x.size(1), flush=True)
                    return result
            return launch(*args, **tuned)

        return run


def install(options):
    import os

    if "conv" in options:
        from vllm.model_executor.layers.mamba.ops import causal_conv1d as cc

        cfg = tuple(
            map(int, os.environ.get("VLLM_HCU_QWEN_VL_CONV_CFG", "512,1").split(","))
        )
        if cfg not in ((256, 1), (512, 2), (512, 1), (256, 2), (1024, 4)):
            raise ValueError("Unsupported VLLM_HCU_QWEN_VL_CONV_CFG")
        cc._causal_conv1d_fwd_kernel = Conv(
            cc._causal_conv1d_fwd_kernel, cfg, "check" in options
        )
    if "glu" in options:
        install_glu("check" in options)


def install_glu(check):
    """Patch just two call sites in this specific AITER build, in this process only."""
    import hashlib
    import importlib
    import inspect
    from pathlib import Path

    mod = importlib.import_module("aiter.fused_moe_c")
    digest = hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
    if digest != "27f30444af14920dbd4bb42efc428d4445bb5d303d29b036dd4930c978c64458":
        raise RuntimeError("Unsupported AITER source revision")
    code = inspect.getsource(mod.fused_experts_impl_marlin)
    old = """            moe_c_silu_and_mul(
                intermediate_cache2, intermediate_cache1.view(-1, N))"""
    new = """            if (use_int8_w4a8 and block_shape is None and curr_a2_scale is None
                    and top_k_num == 8 and N == 1024 and tokens_in_chunk*8*512 >= 25000000
                    and intermediate_cache1.dtype == torch.bfloat16 and intermediate_cache1.is_contiguous()
                    and not torch.cuda.is_current_stream_capturing() and _vivo_default_quant):
                down_input, curr_a2_scale = _vivo_glu(intermediate_cache1.view(-1, N), intermediate_cache2)
            else:
                moe_c_silu_and_mul(intermediate_cache2, intermediate_cache1.view(-1, N))"""
    anchor = '        if (activation == "silu" and is_gated'
    down = "invoke_fused_moe_kernel_marlin(intermediate_cache2,"
    if not all(code.count(s) == 1 for s in (old, anchor, down)):
        raise RuntimeError("Unexpected AITER code shape")
    # Reset for each chunk. Never rebind the BF16 scratch view across chunks.
    code = code.replace(anchor, "        down_input = intermediate_cache2\n" + anchor)
    code = code.replace(old, new).replace(
        down, "invoke_fused_moe_kernel_marlin(down_input,"
    )
    seen = set()

    def checked(x, scratch):
        q, s = glu(x)
        if x.size(0) not in seen:
            if check:
                mod.moe_c_silu_and_mul(scratch, x)
                a, b = mod.per_token_quant_int8(scratch)
                assert torch.equal(q, a) and torch.equal(s, b)
                print("[verified] w4a8", x.size(0), flush=True)
            else:
                print("[w4a8]", x.size(0), flush=True)
            seen.add(x.size(0))
        return q, s

    import os

    default_quant = (
        os.getenv("AITER_PTQ_I8_BACKEND", "auto") == "auto"
        and os.getenv("AITER_PTQ_I8_HIP_MAX_ELEMS", "25000000") == "25000000"
    )
    scope = dict(vars(mod), _vivo_glu=checked, _vivo_default_quant=default_quant)
    # Only the hash-pinned, installed AITER function and literal replacements above.
    exec(compile(code, "<vivo-w4a8>", "exec"), scope)  # noqa: S102
    mod.fused_experts_impl_marlin = scope["fused_experts_impl_marlin"]
