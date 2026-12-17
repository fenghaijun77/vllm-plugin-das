"""Break out vision, text context, and the remainder across independently collected traces."""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path


def trace(root):
    d = Path(root)
    summary = json.loads((d / "trace-summary.json").read_text())
    server = (d / "server.log").read_text()
    shapes = list(map(int, re.findall(r"\[mm\] stage \[(\d+), 1536\]", server)))
    assert shapes[0] == 196608 and len(shapes) < 20
    ops = list(csv.DictReader((d / "phase_ops.csv").open()))
    phase = Counter()
    for row in ops:
        phase[row["phase"]] += float(row["ms"])
    text = Counter(
        {row["op"]: float(row["ms"]) for row in ops if row["phase"] == "context"}
    )
    vision = Counter(
        {row["op"]: float(row["ms"]) for row in ops if row["phase"] == "vision"}
    )
    rows = list(csv.DictReader((d / "context.csv").open()))
    decode = list(csv.DictReader((d / "decode.csv").open()))

    def sum_decode(field):
        return sum(float(row[field]) for row in decode)

    # A mixed step can dispatch PA for its decode prefix.
    pa_total = sum_decode("PA") + text["PA"]
    assert abs(pa_total - summary["paged_attention_kernel"]["total_ms"]) < 0.1
    n = sum(int(r["context"]) for r in rows)
    fa = list(csv.DictReader((d / "fa.csv").open()))
    assert len(fa) == 10 * len(rows)
    assert summary["traits_dim96"]["calls"] == 27 * (len(shapes) - 1)
    assert summary["_causal_conv1d_fwd_kernel"]["calls"] == 30 * len(rows)
    assert (
        abs(
            sum(float(r["us"]) + float(r["retry_us"]) for r in fa) / 1e3 - text["FA256"]
        )
        < 0.1
    )

    def total(names):
        return sum(text[k] for k in names.split())

    return {
        "vision_rows": sum(shapes[1:]),
        "vision_batches": len(shapes) - 1,
        "context_tokens": n,
        "context_steps": len(rows),
        "gpu_event_ms": summary["gpu_ms"]["total_ms"],
        "gpu_union_ms": summary["gpu_ms"]["union_ms"],
        "gpu_idle_ms": summary["gap_ms"],
        "vision_ms": phase["vision"],
        "vision_gemm_ms": vision["gemm"],
        "vision_fa_ms": vision["FA96"],
        "vision_ms_per_1k": phase["vision"] * 1000 / sum(shapes[1:]),
        "text_context_ms": phase["context"],
        "text_context_ms_per_1k": phase["context"] * 1000 / n,
        "text_fa_ms": text["FA256"],
        "text_fa_ms_per_1k": text["FA256"] * 1000 / n,
        "text_guard_ms": summary["fixed_shift_guard"]["total_ms"],
        "text_retry_ms": summary["fixed_shift_retry"]["total_ms"],
        "gdn_ms": total("conv post output inverse state recompute chunk_misc"),
        "moe_up_glu_down_sum_ms": total("up glu glu_quant down sum"),
        "text_int8_gemm_ms": text["gemm"],
        "decode_steps": int(sum_decode("steps")),
        "decode_ms": sum_decode("total_device_ms"),
        "mixed_pa_ms": text["PA"],
        "mixed_combine_ms": text["combine"],
        "pa_ms": sum_decode("PA"),
        "combine_ms": sum_decode("combine"),
        "shared_ms": sum_decode("aux_ms"),
        "after_sum_layers": int(sum_decode("after_sum_layers")),
        "setup_and_outside_ms": summary["gpu_ms"]["total_ms"]
        - sum(phase.values())
        - sum_decode("total_device_ms"),
    }


print(json.dumps({path: trace(path) for path in sys.argv[1:]}, indent=2))
