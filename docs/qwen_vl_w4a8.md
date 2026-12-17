# Qwen VL W4A8 on gfx936

The HCU general plugin installs the [runtime patches](../vllm_hcu/patch/qwen_vl_w4a8)
after registering custom ops. They are disabled by default. Use a dedicated
TP1 service for Qwen3.6-35B-A3B channel INT4 W4A8 with SHM image inputs.
The patches are process-wide, including the SHM and GDN hooks. Use the same
plugin build in the API server and spawned workers. Keep the hcu_ops general
plugin enabled. Set the options before starting vLLM and restart to change them.

After installing this plugin, use your regular serving command with this environment.

```bash
export VLLM_HCU_QWEN_VL_W4A8=shm,stage,mask,gelu,rope,residual,conv,glu,parallel
vllm serve "$MODEL" --tensor-parallel-size 1 --attention-backend FLASH_ATTN \
  --moe-backend aiter --kv-cache-dtype fp8_e5m2 --mm-processor-cache-type shm
```

Unset the variable and restart to restore the original paths. See the
[validation harness](../benchmarks/qwen_vl_w4a8/README.md) for all serving flags,
device tests and the trace procedure.

| Option | Effect and scope |
|---|---|
| shm | Clone before releasing the SHM slot, without per-item pinning. |
| parallel | Four decoder threads for independent TP1 image slots. Requires shm. |
| stage | Batch contiguous BF16 pixel rows into event-fenced pinned slots. Up to two 768 MiB slots per thread and device, with fallback when busy. |
| lengths | Log CPU-scheduled query lengths and computed token counts at each step. Requires mask. Use for diagnostics only. |
| check | Compare sampled kernel results with the original operators. Use for validation only. |
| mask | Reuse a zero mask on pure decode. |
| gelu | Fuse vision FC1 bias, BF16 GELU lookup and INT8 quantization. |
| rope | Fuse vision QKV bias, rotary embedding and layout conversion. |
| residual | Fuse bias and residual adds with separate BF16 rounding. Requires gelu and rope. |
| conv | Keep GDN sequence metadata and state handling, tune channel tiling. |
| glu | Fuse large channelwise top-8 W4A8 SiLU GLU and per-token INT8 quantization. |

The GLU adapter relies on private AITER internals. It checks the full SHA-256
in text_ops.py before rewriting two call sites of fused_experts_impl_marlin
in process memory. An incompatible version fails startup. Omit glu when testing
on other builds. Revalidate all private interfaces before porting the plugin
to a new stack. Run without Python optimization flags so assertions are active.
