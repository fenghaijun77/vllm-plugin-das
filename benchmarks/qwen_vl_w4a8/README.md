# Qwen VL W4A8 benchmark on gfx936

This opt-in harness targets Qwen3.6-35B-A3B channel INT4 W4A8 on a single
BW100 with the vLLM v1 GPU model runner and SHM image inputs. It only installs
process-local overrides in the dedicated launcher and its spawned workers.
The standard plugin entry points and installed packages are unchanged.

## Reproduce

Run from this directory in the HCU environment. The reference run used
vLLM 0.28.1+das.29071fe.dtk2610 and the installed vllm-hcu build d673981.
Select one idle card, a free local port and the checkpoint directory.
Use a trusted checkpoint if passing --trust-remote-code.

```bash
export HIP_VISIBLE_DEVICES=6 PORT=16243 MODEL=/path/to/checkpoint
export VIVO_OPT=shm,stage,mask,gelu,rope,residual,conv,glu,parallel
VIVO_OPT="$VIVO_OPT,check" bash run_server.sh --trust-remote-code >server.log 2>&1
```

Send the validation workload from a separate client. Stop the service and run
`python verify_log.py server.log` to check coverage. Review HTTP responses,
request counts and task outputs separately. The checks sample the first
occurrence of each row count, potentially including warmup. They compare
attention, MLP and full vision block outputs, convolution outputs and state,
and MoE INT8 values and scales. Use a fresh service without `check` or a
profiler for throughput. The measured configuration uses default prefix
matching with prefix caching and Mamba align enabled. To reproduce the original
fine-grained baseline, use a fresh process with

```bash
VIVO_OPT='' bash run_server.sh --trust-remote-code \
    --prefix-match-unit 64 --enable-mamba-fine-grained-prefix-cache
```

For a single-variable comparison keep both prefix flags identical across arms.
Use the same device, input order and concurrency for alternating repeats.

| Option | Effect and scope |
|---|---|
| shm | Clone before releasing the SHM slot, without per-item pinning. |
| parallel | Four decoder threads for independent TP1 image slots. Requires shm. |
| stage | Batch contiguous BF16 pixel rows into event-fenced pinned slots. Up to two 768 MiB slots per thread and device, with fallback when busy. |
| mask | Reuse a zero mask on pure decode. |
| gelu | Fuse vision FC1 bias, BF16 GELU lookup and INT8 quantization. |
| rope | Fuse vision QKV bias, rotary embedding and layout conversion. |
| residual | Fuse bias and residual adds with separate BF16 rounding. Requires gelu and rope. |
| conv | Keep GDN sequence metadata and state handling, tune channel tiling. |
| glu | Fuse large channelwise top-8 W4A8 SiLU GLU and per-token INT8 quantization. |

The GLU adapter relies on private AITER internals. It checks the full SHA-256
in text_ops.py before rewriting two call sites of fused_experts_impl_marlin
in process memory. An incompatible version fails startup. Omit glu when testing
on other builds. Revalidate all private interfaces before porting this harness
to a new stack. Run without Python optimization flags so assertions are active.

## Tests and traces

```bash
python test_launcher.py
python compile_check.py
python bench_mm.py
python bench.py vision conv moe stage
```

The CPU SHM test needs at least 300 MiB of free shared memory plus overhead.
The last command needs a free GPU. It validates outputs before timing and
appends samples to micro.jsonl in the current directory.

Use a separate profiler run with the torch profiler, one compressed rank trace
per directory, iteration logging, and the stage option. Capture the server
log from startup. For each short capture, use an empty output directory
and set TRACE_DIR and LOG to the paths of the trace directory and log.

```bash
tools=$PWD
mkdir -p "$OUT"
(
    cd "$OUT" || exit 1
    cp "$LOG" server.log
    python "$tools/trace_summary.py" "$TRACE_DIR" > trace-summary.json
    python "$tools/context.py" "$TRACE_DIR"
)
python "$tools/workload.py" "$OUT"
```

The offline scripts require orjson and the observed Qwen event structure
(27 vision blocks, 30 GDN and 10 full-attention layers, 40 MoE layers,
8 auxiliary kernels per shared expert). workload.py checks a 196608-row
warmup and fewer than 20 stage log entries to avoid sampled counters.
decode.csv contains device-time sums in ms per batch bucket. Divide by steps
for per-step means. median_span_ms is the median execute annotation duration.
Auxiliary time is a subset of the kernel totals. GPU event sums may include
overlap. Use client wall time for end-to-end comparisons.

## Trace findings

Two 20-row captures used the same model on different BW100 cards. They differ
in image counts, token lengths, prefix granularity and reader concurrency.
Use the comparison to choose profiling targets. A speedup claim needs a
controlled replay.

| Metric | Shorter inputs | Longer inputs |
|---|---:|---:|
| Scheduled context tokens | 178761 | 457040 |
| Text FA256 ms per 1000 context tokens | 7.11 | 13.64 |
| GDN core kernels ms per 1000 context tokens | 13.72 | 13.69 |
| Vision ms per 1000 patch rows | 8.46 | 8.54 |
| Pure decode steps at batch 20 | 236 | 242 |
| PA main kernel ms per batch-20 step | 4.09 | 10.87 |
| PA combine ms per batch-20 step | 0.060 | 0.058 |

1. Collect per-request query and KV lengths before tuning FA256. The longer
   capture spent 6087 ms in the guarded main kernel and 149 ms in retry.
   Preserve range checks and compare long prefill with short mixed queries.
2. Replay PA partitions for batch 20 and the actual steady-state serving
   batch distribution. Both captures show the same gfx936 kernel symbol.
   Recorded graph events lack the grid needed to confirm partition counts.
3. Profile GDN output and state traffic and vision FA96 as independent
   targets. Compare full state writes and verify BF16 rounding before
   measuring any change to the quantization path.
