"""Compare cold traces without hard-coding step numbers, CPU/GPU timelines in us."""

import gzip
import json
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path

import orjson

source = Path(sys.argv[1])
(trace,) = source.glob("dp*gz")
with gzip.open(trace) as stream:
    ev = orjson.loads(stream.read())["traceEvents"]
ev.sort(key=lambda e: e.get("ts", 0))
gpu = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]


def end(e):
    return e["ts"] + e["dur"]


latest = gpu[0]["ts"]
idle = []
for e in gpu:
    if e["ts"] > latest:
        idle.append((latest, e["ts"]))
    latest = max(latest, end(e))
left, right = zip(*idle)


def measure(seq):
    spans = []
    for e in seq:
        if not spans or e["ts"] > spans[-1][1]:
            spans.append([e["ts"], end(e)])
        else:
            spans[-1][1] = max(spans[-1][1], end(e))
    overlap = sum(
        min(y, b) - max(x, a)
        for a, b in spans
        for x, y in idle[bisect_right(right, a) : bisect_left(left, b)]
    )
    return {
        "calls": len(seq),
        "total_ms": sum(e["dur"] for e in seq) / 1000,
        "union_ms": sum(b - a for a, b in spans) / 1000,
        "gap_ms": overlap / 1000,
    }


pin = ["aten::pin_memory", "hipHostMalloc"]
res = {
    "trace": str(trace),
    "gpu_ms": measure(gpu),
    "gap_ms": sum(b - a for a, b in idle) / 1000,
}
for names in [pin] + [
    [s]
    for s in pin
    + [
        "aten::cat",
        "aten::clone",
        "hipMemcpyWithStream",
        "aten::new_empty",
        "hipGraphLaunch",
    ]
]:
    res["+".join(names)] = measure(
        [
            e
            for e in ev
            if e.get("name") in names and e.get("cat") in ("cpu_op", "cuda_runtime")
        ]
    )
for name in [
    "_bias_gelu_quant",
    "_bias_rope",
    "_add_residual",
    "GeluCUDA",
    "rotary_kernel",
    "_causal_conv1d_fwd_kernel",
    "_fused_post_conv_kernel",
    "fixed_shift_retry",
    "fixed_shift_guard",
    "_glu_int8",
    "traits_dim96",
    "paged_attention_kernel",
]:
    res[name] = measure([e for e in gpu if name in e["name"]])
masks = [
    e
    for e in gpu
    if e["cat"] == "gpu_memset" and e["dur"] > 1000 and not e["args"].get("bytes")
]
res["unreported_memset_bytes"] = measure(masks)
print(json.dumps(res, indent=2))
