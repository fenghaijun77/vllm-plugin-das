# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Optional Qwen VL W4A8 TP1 patches for the HCU general plugin."""

import os

OPTIONS = {
    "shm",
    "stage",
    "mask",
    "lengths",
    "parallel",
    "conv",
    "glu",
    "gelu",
    "rope",
    "residual",
    "check",
    "quant1152",
}


def parse_options(value: str) -> set[str]:
    enabled = {item.strip() for item in value.split(",") if item.strip()}
    if unknown := enabled - OPTIONS:
        raise ValueError(f"Unknown VLLM_HCU_QWEN_VL_W4A8: {sorted(unknown)}")
    for flag, required in {
        "parallel": {"shm"},
        "lengths": {"mask"},
        "residual": {"gelu", "rope"},
        "quant1152": {"gelu", "rope"},
    }.items():
        if flag in enabled and not required <= enabled:
            raise ValueError(f"{flag} requires {sorted(required)}")
    if "check" in enabled and not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    return enabled


def install(options: set[str]) -> None:
    if options & {"stage", "shm", "mask"}:
        from . import mm

        mm.install(options)
    if "parallel" in options:
        from . import parallel_mm

        parallel_mm.install()
    if options & {"gelu", "rope"}:
        from . import vision

        vision.install(options)
    if options & {"conv", "glu"}:
        from . import text_ops

        text_ops.install(options)
    print("[qwen_vl_w4a8]", os.getpid(), sorted(options), flush=True)


def register(value: str) -> None:
    from vllm_hcu.patch.runtime_state import run_patch

    options = parse_options(value)
    if options:
        run_patch(
            "plugin.general.qwen_vl_w4a8",
            (
                "vllm.multimodal",
                "vllm.model_executor.models.qwen3_vl",
                "vllm.model_executor.layers.mamba.ops.causal_conv1d",
                "aiter.fused_moe_c",
            ),
            lambda: install(options),
        )
