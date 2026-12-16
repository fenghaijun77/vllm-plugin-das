# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""FlashAttention distribution checks without importing native attention code."""

import importlib.metadata as importlib_metadata
from functools import cache

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version


# This range describes the Python/native API line exercised by the plugin. It
# does not attest that a particular vendor artifact contains the native
# long-prefill gather workspace fix; deployment images must validate that
# binary capability separately.
_FLASH_ATTN_COMPATIBLE_VERSIONS = SpecifierSet(
    ">=2.8.4,<2.9", prereleases=False
)

# Paged-attention capability history for the deployed flash_attn builds:
# * pre-261127 (e.g. 2611140208): native PA consumes the interleaved stride-2
#   pages directly and has no large virtual-page check; keep the legacy path.
# * 261127+: contiguous PA ABI, and the validated build rejects virtual page
#   spans over int32; use the stride-aware fallback for oversized caches.
# * flash-attention-das source builds (`das.opt*`): the vendor copies
#   non-contiguous caches internally, while the oversized TORCH_CHECK is
#   compiled out. Present the zero-copy contiguous virtual pages and keep
#   native PA instead of paying for a full-cache copy or Triton fallback.
_FLASH_ATTN_CONTIGUOUS_PAGED_ATTENTION_BUILD = 2611270000


@cache
def _flash_attn_paged_attention_capabilities() -> tuple[bool, bool]:
    """Return (requires_contiguous_views, rejects_oversized_virtual_cache).

    Unknown or unparseable builds stay on the conservative contiguous path.
    """
    try:
        actual = importlib_metadata.version("flash_attn")
        parsed = Version(actual)
    except (importlib_metadata.PackageNotFoundError, InvalidVersion):
        return True, True
    local_parts = (parsed.local or "").split(".")
    if "das" in local_parts and any(part.startswith("opt") for part in local_parts):
        # flash-attention-das builds (for example 2.8.4+das.opt1.dtk2610)
        # compile out the oversized-cache TORCH_CHECK, but the C++ wrapper
        # still materializes non-contiguous caches with .contiguous().
        return True, False
    for part in local_parts:
        if len(part) == 10 and part.isdigit():
            if int(part) >= _FLASH_ATTN_CONTIGUOUS_PAGED_ATTENTION_BUILD:
                return True, True
            return False, False
    return True, True


def flash_attn_requires_contiguous_paged_attention_abi() -> bool:
    """Return whether this flash_attn build prefers contiguous PA views."""
    return _flash_attn_paged_attention_capabilities()[0]


def flash_attn_rejects_oversized_virtual_paged_cache() -> bool:
    """Return whether this build rejects >int32-span virtual paged caches."""
    return _flash_attn_paged_attention_capabilities()[1]


def require_compatible_flash_attn() -> None:
    try:
        actual = importlib_metadata.version("flash_attn")
    except importlib_metadata.PackageNotFoundError:
        actual = None

    try:
        parsed = None if actual is None else Version(actual)
    except InvalidVersion as exc:
        raise RuntimeError(
            f"Invalid flash_attn distribution version: {actual!r}"
        ) from exc

    if parsed is None or parsed not in _FLASH_ATTN_COMPATIBLE_VERSIONS:
        raise RuntimeError(
            "HCU requires a compatible flash_attn release "
            f"({_FLASH_ATTN_COMPATIBLE_VERSIONS}); found {actual!r}. "
            "The deployed vendor wheel must separately be validated for "
            "native long-prefill gather."
        )
