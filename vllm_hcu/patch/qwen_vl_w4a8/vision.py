# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""TP1 Qwen vision kernels. Each cast reproduces a BF16 materialization."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@lru_cache(None)
def table(device):
    bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.uint16)
    return torch.nn.functional.gelu(bits.view(torch.bfloat16), approximate="none")


@triton.jit
def _bias(x, b):
    return (x.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _lookup(x, b, lut):
    idx = _bias(x, b).to(tl.uint16, bitcast=True).to(tl.int32)
    return tl.load(lut + idx).to(tl.float32)


@triton.jit
def _bias_gelu_quant(X, Bias, LUT, Q, S):
    row = tl.program_id(0)
    i = tl.arange(0, 4096)
    j = 4096 + tl.arange(0, 256)
    p = row * 4304
    a = _lookup(tl.load(X + p + i), tl.load(Bias + i), LUT)
    b = _lookup(
        tl.load(X + p + j, j < 4304, 0.0), tl.load(Bias + j, j < 4304, 0.0), LUT
    )
    m = tl.maximum(tl.maximum(tl.max(tl.abs(a), 0), tl.max(tl.abs(b), 0)), 1.0e-10)
    factor = 127.0 / m
    tl.store(Q + p + i, libdevice.nearbyint(a * factor).to(tl.int8))
    tl.store(Q + p + j, libdevice.nearbyint(b * factor).to(tl.int8), j < 4304)
    tl.store(S + row, m / 127.0)


def gelu_quant(x, bias, warps=4):
    assert x.is_contiguous() and bias.is_contiguous() and x.shape[-1] == 4304
    q = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    _bias_gelu_quant[(x.numel() // 4304,)](
        x,
        bias,
        table(x.device),
        q,
        scale,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return q, scale


@triton.jit
def _quant1152(X, Q, S):
    row = tl.program_id(0)
    i = row * 1152 + tl.arange(0, 1024)
    j = row * 1152 + 1024 + tl.arange(0, 128)
    a = tl.load(X + i).to(tl.float32)
    b = tl.load(X + j).to(tl.float32)
    m = tl.maximum(tl.maximum(tl.max(tl.abs(a), 0), tl.max(tl.abs(b), 0)), 1e-10)
    factor = 127.0 / m
    tl.store(Q + i, libdevice.nearbyint(a * factor).to(tl.int8))
    tl.store(Q + j, libdevice.nearbyint(b * factor).to(tl.int8))
    tl.store(S + row, m / 127.0)


def quant1152(x):
    """Quantize contiguous BF16 rows with no masked lanes in either tile."""
    assert x.is_contiguous() and x.shape[-1] == 1152 and x.dtype == torch.bfloat16
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    _quant1152[(x.numel() // 1152,)](x, q, s, num_warps=1, num_stages=1)
    return q, s


@triton.jit
def _bias_rope(X, Bias, C, S, Y, M, HEADS: tl.constexpr):
    row = tl.program_id(0)
    h = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    j = tl.arange(0, 64)
    ok = j[None, :] < 36
    c = tl.load(C + row * 36 + j, j < 36, 0.0).to(tl.float32)[None, :]
    s = tl.load(S + row * 36 + j, j < 36, 0.0).to(tl.float32)[None, :]
    for plane in tl.static_range(2):
        i = plane * 1152 + h[:, None] * 72 + j[None, :]
        u = _bias(tl.load(X + row * 3456 + i, ok, 0.0), tl.load(Bias + i, ok, 0.0)).to(
            tl.float32
        )
        v = _bias(
            tl.load(X + row * 3456 + i + 36, ok, 0.0), tl.load(Bias + i + 36, ok, 0.0)
        ).to(tl.float32)
        y = Y + ((plane * M + row) * 16 + h[:, None]) * 72 + j[None, :]
        tl.store(y, u * c - v * s, ok)
        tl.store(y + 36, u * s + v * c, ok)
    # V is never rotated. Pack it into its own dense plane.
    k = tl.program_id(1) * HEADS * 72 + tl.arange(0, 128 * HEADS)
    valid = k < (tl.program_id(1) + 1) * HEADS * 72
    z = _bias(
        tl.load(X + row * 3456 + 2304 + k, valid, 0.0),
        tl.load(Bias + 2304 + k, valid, 0.0),
    )
    tl.store(Y + (2 * M + row) * 1152 + k, z, valid)


def rope(x, bias, cos, sin, heads=4):
    m = x.shape[0]
    assert x.numel() == m * 3456 and x.is_contiguous() and bias.is_contiguous()
    y = x.new_empty((3, 1, m, 16, 72))
    _bias_rope[(m, 16 // heads)](
        x,
        bias,
        cos.contiguous(),
        sin.contiguous(),
        y,
        m,
        heads,
        num_warps=max(1, heads // 2),
        num_stages=1,
    )
    return y.unbind(0)


def install(options):
    from lightop.quant import per_token_quant_int8
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.models.qwen3_vl import (
        Qwen2_5_VisionAttention,
        Qwen3_VisionMLP,
    )

    from vllm_hcu.platforms import envs

    check = "check" in options
    seen = set()

    def valid(x, layer, n):
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 3
            and x.shape[1:] == (1, 1152)
            and 1 <= x.shape[0] <= 262144
            and layer.tp_size == 1
            and not layer.skip_bias_add
            and layer.weight.dtype == torch.int8
            and layer.bias is not None
            and layer.bias.is_contiguous()
            and layer.bias.dtype == torch.bfloat16
            and layer.bias.shape == (n,)
            and getattr(
                getattr(layer, "scheme", None), "supports_quanted_inputs", lambda: False
            )()
            and envs.VLLM_HCU_USE_CUSTOM_OPS
            and (
                envs.VLLM_HCU_USE_FUSED_SILU_MUL_QUANT
                or envs.VLLM_HCU_USE_FUSED_RMS_QUANT
            )
            and not torch.cuda.is_current_stream_capturing()
        )

    def first(op, m):
        key = (op, m)
        if key in seen:
            return False
        seen.add(key)
        print("[vision]", op, m, flush=True)
        return check

    from .residual import add

    def project(layer, x):
        if "quant1152" not in options or not x.is_contiguous():
            return layer.quant_method.apply(layer, x, bias=None)
        qs = quant1152(x)
        if first("quant1152", x.size(0)):
            ref = per_token_quant_int8(x)
            assert all(torch.equal(a, b) for a, b in zip(qs, ref, strict=True))
            print("[verified] quant1152", x.size(0), flush=True)
        return layer.quant_method.apply(layer, x, bias=None, x_and_scale_quanted=qs)

    def finish(raw, layer, skip):
        if skip is None:
            return raw
        return add(raw, layer.bias, skip)

    if "gelu" in options:
        mlp_orig = Qwen3_VisionMLP.forward

        def mlp(self, x, skip=None):
            a, b = self.linear_fc1, self.linear_fc2
            if not (
                type(a) is ColumnParallelLinear
                and type(b) is RowParallelLinear
                and not a.return_bias
                and not b.return_bias
                and isinstance(self.act_fn, torch.nn.GELU)
                and self.act_fn.approximate == "none"
                and valid(x, a, 4304)
                and valid(x, b, 1152)
            ):
                y = mlp_orig(self, x)
                return y if skip is None else skip + y
            raw = project(a, x)
            qs = gelu_quant(raw, a.bias, warps=2)
            out = b.quant_method.apply(
                b, raw, bias=b.bias if skip is None else None, x_and_scale_quanted=qs
            )
            out = finish(out, b, skip)
            if first("gelu", x.size(0)):
                ref = per_token_quant_int8(self.act_fn(raw + a.bias))
                assert all(torch.equal(u, v) for u, v in zip(qs, ref))
                expected = mlp_orig(self, x)
                assert torch.equal(out, expected if skip is None else skip + expected)
                print("[verified] MLP", x.size(0), flush=True)
            return out

        Qwen3_VisionMLP.forward = mlp

    if "rope" in options:
        attn_orig = Qwen2_5_VisionAttention.forward

        def attention(
            self,
            x,
            cu_seqlens,
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
            max_seqlen,
            sequence_lengths,
            skip=None,
        ):
            cos, sin = rotary_pos_emb_cos, rotary_pos_emb_sin
            a, rot = self.qkv, self.apply_rotary_emb
            args = (self, x, cu_seqlens, cos, sin, max_seqlen, sequence_lengths)
            if not (
                type(a) is QKVParallelLinear
                and a.return_bias
                and valid(x, a, 3456)
                and self.num_attention_heads_per_partition == 16
                and rot.is_neox_style
                and not rot.enable_fp32_compute
                and rot.apply_rotary_emb_flash_attn is not None
                and cos is not None
                and sin is not None
                and cos.dtype == sin.dtype == x.dtype
                and cos.shape == sin.shape == (x.size(0), 36)
            ):
                orig = attn_orig(*args)
                return orig if skip is None else skip + orig
            raw = project(a, x)
            q, k, v = rope(raw, a.bias, cos, sin, heads=8)
            y = self.attn(
                query=q,
                key=k,
                value=v,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
            proj = self.proj
            act = y.reshape(x.shape).contiguous()
            if (
                skip is not None
                and type(proj) is RowParallelLinear
                and valid(x, proj, 1152)
            ):
                out = finish(project(proj, act), proj, skip)
            else:
                out, _ = proj(act)
                if skip is not None:
                    out = skip + out
            if first("rope", x.size(0)):
                z = (raw + a.bias).view(-1, 3, 16, 72)
                ref = rot(z[:, :2].transpose(0, 1).contiguous(), cos, sin)
                assert torch.equal(ref, torch.cat((q, k))) and torch.equal(
                    z[:, 2], v[0]
                )
                expected = attn_orig(*args)
                assert torch.equal(out, expected if skip is None else skip + expected)
                print("[verified] attention", x.size(0), flush=True)
            return out

        Qwen2_5_VisionAttention.forward = attention

    if "residual" in options:
        from vllm.model_executor.models.qwen3_vl import Qwen3_VisionBlock

        assert {"gelu", "rope"} <= options
        block_orig = Qwen3_VisionBlock.forward

        def block(
            self,
            x,
            cu_seqlens,
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
            max_seqlen,
            sequence_lengths,
        ):
            args = (
                cu_seqlens,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                max_seqlen,
                sequence_lengths,
            )
            if (
                type(self.attn) is not Qwen2_5_VisionAttention
                or type(self.mlp) is not Qwen3_VisionMLP
                or not x.is_contiguous()
                or x.dtype != torch.bfloat16
                or x.shape[1:] != (1, 1152)
                or torch.cuda.is_current_stream_capturing()
            ):
                return block_orig(self, x, *args)
            u = attention(self.attn, self.norm1(x), *args, skip=x)
            y = mlp(self.mlp, self.norm2(u), skip=u)
            if first("block", x.size(0)):
                v = x + attn_orig(self.attn, self.norm1(x), *args)
                expected = v + mlp_orig(self.mlp, self.norm2(v))
                assert torch.equal(y, expected)
                print("[verified] block", x.size(0), flush=True)
            return y

        Qwen3_VisionBlock.forward = block
