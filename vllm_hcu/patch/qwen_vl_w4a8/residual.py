# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Fuse only the bias and residual additions, keeping both BF16 roundings."""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_residual(X, Bias, Residual, Out, M, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < M
    x = tl.load(X + i, valid, 0.0).to(tl.float32)
    b = tl.load(Bias + i % 1152).to(tl.float32)
    r = tl.load(Residual + i, valid, 0.0).to(tl.float32)
    y = (x + b).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + i, r + y, valid)


def add(x, bias, residual):
    assert x.shape == residual.shape and x.is_contiguous() and residual.is_contiguous()
    y = torch.empty_like(x)
    _add_residual[(triton.cdiv(x.numel(), 2048),)](
        x, bias, residual, y, x.numel(), 2048, num_warps=4, num_stages=1
    )
    return y
