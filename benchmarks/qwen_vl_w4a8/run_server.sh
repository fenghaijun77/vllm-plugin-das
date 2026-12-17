#!/usr/bin/env bash
# Run in the vLLM HCU environment. The caller chooses a free device and port.
set -euo pipefail
: "${HIP_VISIBLE_DEVICES:?select a free device}"
: "${MODEL:?set the path to the Qwen3.6 35B A3B channel INT4 W4A8 model}"
: "${PORT:?select a free port}"
export VLLM_HCU_QWEN_VL_W4A8="${VLLM_HCU_QWEN_VL_W4A8-${VIVO_OPT:-}}"
export VLLM_KV_CACHE_LAYOUT=HND GPU_MAX_HW_QUEUES=4 ACCUMULATE_DISPATCH_PROFILE_LEVEL=0
exec python "$(command -v vllm)" serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 1 \
  --attention-backend FLASH_ATTN --moe-backend aiter --kv-cache-dtype fp8_e5m2 \
  --enable-prefix-caching --mamba-cache-mode align \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --max-num-batched-tokens 65535 --max-model-len 40960 --max-num-seqs 64 \
  --mm-shm-cache-max-object-size-mb 512 --mm-encoder-tp-mode data \
  --mm-processor-cache-type shm --gpu-memory-utilization 0.86 \
  --media-io-kwargs '{"video": {"num_frames": 128, "fps": 1, "max_frames": 128}}' \
  --limit-mm-per-prompt '{"video": 1}' --enable-logging-iteration-details "$@"
