# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""General plugin registration must be opt-in and process-local."""

from functools import partial

import pytest

import vllm_hcu
from vllm_hcu.patch import qwen_vl_w4a8 as qwen
from vllm_hcu.patch import runtime_state as state


@pytest.fixture
def plugin(monkeypatch):
    registry = state.PatchRegistry()
    monkeypatch.setattr(state, "run_patch", partial(state.run_patch, registry=registry))
    monkeypatch.setattr(vllm_hcu, "ensure_vllm_compatible", lambda: None)
    monkeypatch.setattr(vllm_hcu, "_prepare_general_plugin", lambda: None)
    monkeypatch.setattr(vllm_hcu, "importlib", FakeImports)
    monkeypatch.delenv("VLLM_HCU_QWEN_VL_W4A8", raising=False)
    return vllm_hcu.hcu_platform_register_ops


class FakeImports:
    @staticmethod
    def import_module(module):
        assert module == "vllm_hcu.ops"


def test_general_plugin(plugin, monkeypatch):
    calls = []
    monkeypatch.setattr(qwen, "install", calls.append)
    plugin()
    assert not calls
    monkeypatch.setenv("VLLM_HCU_QWEN_VL_W4A8", "shm, parallel, shm")
    plugin()
    plugin()
    assert calls == [{"parallel", "shm"}]


def test_partial_failure_is_latched(plugin, monkeypatch):
    def fail(options):
        raise RuntimeError("install failed")

    monkeypatch.setenv("VLLM_HCU_QWEN_VL_W4A8", "mask")
    monkeypatch.setattr(qwen, "install", fail)
    with pytest.raises(RuntimeError, match="install failed"):
        plugin()
    with pytest.raises(state.LatchedPatchError):
        plugin()


@pytest.mark.parametrize(
    "value",
    [
        "parallel",
        "lengths",
        "residual,rope",
        "quant1152,gelu",
        "quant1152,rope",
        "other",
    ],
)
def test_invalid_options(plugin, monkeypatch, value):
    monkeypatch.setenv("VLLM_HCU_QWEN_VL_W4A8", value)
    with pytest.raises(ValueError):
        plugin()
