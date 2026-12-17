"""Check actual path coverage in a full-option Qwen VL verification run."""

import sys
from pathlib import Path

REQUIRED = (
    "[verified] MLP ",
    "[verified] attention ",
    "[verified] block ",
    "[verified] conv+state ",
    "[verified] w4a8 ",
    "[mm] stage ",
    "[mm] shared decode mask",
    "[mm] SHM owned clone",
    "[parallel_mm] active",
)


def verify(log):
    counts = {marker: log.count(marker) for marker in REQUIRED}
    missing = [marker for marker, count in counts.items() if not count]
    if missing:
        raise ValueError(f"Missing coverage: {missing}")
    if any(
        marker in log
        for marker in ("Traceback (most recent call last)", "AssertionError")
    ):
        raise ValueError("Server traceback or failed assertion")
    return counts


if __name__ == "__main__":
    counts = verify(Path(sys.argv[1]).read_text(errors="replace"))
    for marker, count in counts.items():
        print(marker.strip(), count)
