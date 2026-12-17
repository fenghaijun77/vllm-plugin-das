"""Join the model steps, FA guard/retry pairs, MoE chunks and adjacent ops."""

import csv
import gzip
import re
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

import orjson

path = Path(sys.argv[1])
(trace_file,) = path.glob("dp*gz")
with gzip.open(trace_file) as stream:
    events = orjson.loads(stream.read())["traceEvents"]
gpu = sorted(
    (e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
    key=lambda e: e["ts"],
)
ts = [e["ts"] for e in gpu]
steps = sorted(
    (e for e in events if e.get("cat") == "gpu_user_annotation" and e["tid"] == 0),
    key=lambda e: e["ts"],
)
keys = [
    "guard",
    "retry",
    "regular",
    "conv",
    "post",
    "state",
    "o",
    "inverse",
    "up",
    "glu",
    "down",
    "sum",
    "mid_quant",
    "direct",
    "memcpy",
    "glu_quant",
    "pa",
    "combine",
]
patterns = [
    "fixed_shift_guard",
    "fixed_shift_retry",
    "flash_fwd_kernel",
    "_causal_conv1d_fwd",
    "_fused_post_conv",
    "gated_delta_rule_fwd",
    "chunk_fwd_o",
    "merge_16x16",
    "_UP",
    "moe_c::glu",
    "_DOWN",
    "moe_sum",
    "_per_token_quant_int8",
    "direct_copy",
    "Memcpy",
    "_glu_int8",
    "paged_attention_kernel",
    "paged_attention_combine",
]


def label(e):
    return next((k for k, p in zip(keys, patterns) if p in e["name"]), e["name"][:30])


def grid(e):
    return "x".join(map(str, e["args"].get("grid", [])))


rows = []
chunks = []
pairs = []
visits = Counter()
phase = Counter()
classes = {
    "_bias_rope": "qkv_rope",
    "_bias_gelu_quant": "fc1_gelu_quant",
    "_add_residual": "bias_residual",
    "traits_dim96": "FA96",
    "I8BS": "gemm",
    "layer_norm": "layernorm",
    "_per_token_quant_int8": "int8",
    "GeluCUDA": "gelu",
    "rotary_kernel": "rotary",
    "direct_copy": "copy",
    "CUDAFunctor_add": "add",
    "paged_attention_kernel": "PA",
    "paged_attention_combine": "combine",
    "topkGating": "topk",
    "sgl_moe": "sort",
    "dynamic_per_token_scaled": "expert_quant",
    "fused_recurrent_gated_delta_rule": "update",
    "_glu_int8": "glu_quant",
    "_causal_conv1d_fwd": "conv",
    "_fused_post_conv": "post",
    "moe_c::glu": "glu",
    "_DOWN": "down",
    "_UP": "up",
    "flash_fwd_kernel": "FA256",
    "moe_sum": "sum",
    "chunk_gated_delta_rule_fwd": "state",
    "chunk_fwd_o": "output",
    "merge_16x16": "inverse",
    "recompute_w_u": "recompute",
    "chunk_scaled_dot": "chunk_misc",
    "chunk_local_cumsum": "chunk_misc",
    "fused_rms_kernel_opt": "rms",
    "fused_add_rms_kernel_opt": "rms",
    "Memcpy DtoD": "DtoD",
}


@lru_cache(None)
def classify(name):
    return next((tag for p, tag in classes.items() if p in name), "other")


batches = defaultdict(list)
decode_times = defaultdict(Counter)
auxiliary = Counter()
after_sum = Counter()
pa_grids = Counter()


def decode(batch, step, seq):
    totals = decode_times[batch]
    for e in seq:
        tag = classify(e["name"])
        totals[tag] += e["dur"] / 1000
        if tag == "PA":
            pa_grids[batch, e["name"], grid(e)] += 1
    batches[batch].append(step["dur"] / 1000)
    aux = [e for e in seq if e["tid"] != 0 and e["cat"] == "kernel"]
    sums = [e for e in seq if classify(e["name"]) == "sum"]
    if len(sums) != 40 or len(aux) != 320 or len({e["tid"] for e in aux}) != 1:
        raise ValueError("Expected 40 MoE layers with 8 auxiliary kernels per layer")
    for j, red in enumerate(sums):
        block = aux[8 * j : 8 * j + 8]
        if sum(classify(e["name"]) == "gemm" for e in block) != 2:
            raise ValueError("Unrecognised shared expert sequence")
        auxiliary[batch] += sum(e["dur"] for e in block) / 1000
        after_sum[batch] += int(block[0]["ts"] >= red["ts"] + red["dur"])


def record(scope, seq):
    for e in seq:
        key = classify(e["name"])
        phase[scope, key] += e["dur"] / 1000


for i, s in enumerate(steps):
    c, m, b, n = map(int, re.findall(r"\d+", s["name"]))
    w = gpu[bisect_left(ts, s["ts"]) : bisect_left(ts, s["ts"] + s["dur"])]

    # Some allocator work of the next step overlaps the previous tail.
    # Assign by External id only in intersecting windows.
    def ext(z):
        return z["args"].get("External id", 0)

    if i and steps[i - 1]["ts"] + steps[i - 1]["dur"] > s["ts"]:
        w = [
            e
            for e in w
            if e["ts"] >= steps[i - 1]["ts"] + steps[i - 1]["dur"] or ext(e) >= ext(s)
        ]
    if i + 1 < len(steps) and steps[i + 1]["ts"] < s["ts"] + s["dur"]:
        w = [e for e in w if e["ts"] < steps[i + 1]["ts"] or ext(e) < ext(steps[i + 1])]
    if not c:
        decode(b, s, w)
        continue
    lo = next(j for j, e in enumerate(w) if "fused_rms_kernel_opt" in e["name"])
    if any("traits_dim96" in e["name"] for e in w[:lo]):
        left = next(j for j, e in enumerate(w[:lo]) if "Custom_Cijk" in e["name"])
        right = max(j for j, e in enumerate(w[:lo]) if "I8BS" in e["name"]) + 2
        record("vision", w[left:right])
    w = w[lo:]
    record("context", w)
    totals = Counter()
    count = Counter()
    streams = defaultdict(list)
    for e in w:
        streams[e["tid"]].append(e)
    for seq in streams.values():
        seq = [e for e in seq if e["cat"] != "gpu_memset"]
        layer = 0
        for j, e in enumerate(seq):
            k = label(e)
            if k == "mid_quant":
                k = "activation_quant"
            if k in ["guard", "regular"]:
                layer += 1
                r = (
                    seq[j + 1]
                    if j + 1 < len(seq) and label(seq[j + 1]) == "retry"
                    else None
                )
                pairs.append(
                    [i, m, b, layer, k, grid(e), e["dur"], r["dur"] if r else 0]
                )
            if k == "retry" and label(seq[j - 1]) != "guard":
                raise ValueError(f"Retry without guard in step {i}")
            if k in ("glu", "glu_quant"):
                a, q, d, h = seq[j - 1 : j + 3]
                post = seq[j + 3]
                chunks.append(
                    [
                        i,
                        m,
                        b,
                        grid(a),
                        grid(q),
                        label(d),
                        grid(d),
                        label(h),
                        label(post),
                        *[t["dur"] for t in (a, q, d, h, post)],
                    ]
                )
            if k in ["conv", "post", "glu", "down", "direct"]:
                visits[
                    k,
                    label(seq[j - 1]),
                    label(seq[j + 1]) if j + 1 < len(seq) else "end",
                ] += e["dur"] / 1000
            if k == "activation_quant" and label(seq[j - 1]) == "glu":
                k = "mid_quant"
            totals[k] += e["dur"] / 1000
            count[k] += 1
    rows.append(
        [i, c, m, b, count["retry"], *[round(totals[k], 4) for k in keys], count["pa"]]
    )
for name, header, data in [
    ("phase_ops", ["phase", "op", "ms"], [[*k, v] for k, v in phase.most_common()]),
    (
        "context",
        ["step", "requests", "context", "decode", "retry_calls"] + keys + ["pa_calls"],
        rows,
    ),
    (
        "chunks",
        [
            "step",
            "context",
            "decode",
            "up_grid",
            "glu_grid",
            "next",
            "next_grid",
            "next2",
            "next3",
            "up_us",
            "glu_us",
            "next_us",
            "next2_us",
            "next3_us",
        ],
        chunks,
    ),
    (
        "fa",
        ["step", "context", "decode", "layer", "mode", "grid", "us", "retry_us"],
        pairs,
    ),
    (
        "adjacent",
        ["op", "prev", "next", "ms"],
        [[*k, v] for k, v in visits.most_common()],
    ),
]:
    with open(name + ".csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data)
print(len(rows), len(chunks), len(pairs), sum(t[-1] for t in pairs))

with open("pa.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["batch", "name", "grid", "calls"])
    writer.writerows([*k, v] for k, v in pa_grids.most_common())
tags = sorted({tag for times in decode_times.values() for tag in times})
with open("decode.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "batch",
            "steps",
            "median_span_ms",
            "total_device_ms",
            "aux_ms",
            "after_sum_layers",
            *tags,
        ]
    )
    for batch, spans in sorted(batches.items(), reverse=True):
        times = decode_times[batch]
        writer.writerow(
            [
                batch,
                len(spans),
                median(spans),
                sum(times.values()),
                auxiliary[batch],
                after_sum[batch],
                *[times[k] for k in tags],
            ]
        )
