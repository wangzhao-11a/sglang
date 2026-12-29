#!/usr/bin/env bash
# Reproduce the GigaChat 3.5 Ascend A3 BF16 accuracy run (refreshed 2026-12-29).
#
# Hardware: single Ascend A3 node, 16 dies (8 cards x 2, 64 GB/die, Ascend910_9392).
# Model:    ai-sage/GigaChat3.5-432B-A28B-bf16 (ModelScope BF16, 65 files / ~808 GiB;
#           note: HuggingFace ai-sage/GigaChat3.5-432B-A28B-base is the FP8 release).
# Results (2026-12-29, sgl-kernel-npu 2026.11.0.post4, sglang 0.5.21):
#   - load_weight=200.15 s, scheduler_e2e=213.62 s, 243,200 KV tokens
#   - HBM loaded: min 64,467 MB / avg 64,626.2 MB / max 64,815 MB (per 65,536 MB die)
#   - GSM8K 5-shot / 200q (completion API, T=0) = 0.965 (193/200), 105.196 tok/s, 259.032 s
#   - bs=16 (128 tok, T=0): 16/16 ok, 35.79 tok/s, P50 57.208 s, P99 57.210 s
#   - Long context: 32k (8.897 s), 64k (12.95 s), 128k (125,009 tok, 24.569 s) PASS
#
# Usage: bash repro_gigachat35_a3.sh [model_path] [port]
set -euo pipefail

MODEL_PATH="${1:-/data/models/ai-sage/GigaChat3.5-432B-A28B-bf16}"
PORT="${2:-8000}"
BASE_URL="http://127.0.0.1:${PORT}"
LOG=/tmp/gigachat35_server.log

# MLAPO fuses the q/kv norm into the MLA preprocess and would drop the low-rank
# sigmoid gate of GigaChat's gated RMSNorm, so it must stay off.
export SGLANG_NPU_USE_MLAPO=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=200
export HCCL_EXEC_TIMEOUT=200
export STREAMS_PER_DEVICE=32
export AUTO_USE_UC_MEMORY=0

python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --trust-remote-code \
  --attention-backend ascend \
  --tp-size 16 \
  --mem-fraction-static 0.92 \
  --disable-radix-cache \
  --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph \
  --port "${PORT}" \
  > "${LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

# Weight load takes ~200-456 s on 16 dies depending on storage; wait up to 60 min.
for _ in $(seq 1 360); do
  if curl -sf "${BASE_URL}/v1/models" > /dev/null; then
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "server exited early; see ${LOG}" >&2
    exit 1
  fi
  sleep 10
done
curl -sf "${BASE_URL}/v1/models" > /dev/null || { echo "server not ready" >&2; exit 1; }

# Smoke completion.
python - "${BASE_URL}" <<'PY'
import sys

import requests

base_url = sys.argv[1]
resp = requests.post(
    f"{base_url}/generate",
    json={
        "text": "The capital of France is",
        "sampling_params": {"temperature": 0, "max_new_tokens": 32},
    },
)
print(resp.json().get("text"))
PY

# GSM8K 5-shot / 200 questions, completion API, temperature 0 (the same harness as
# GSM8KAscendMixin / the registered NPU test test_npu_gigachat35.py).
python -m sglang.test.run_eval \
  --base-url "${BASE_URL}" \
  --model "${MODEL_PATH}" \
  --eval-name gsm8k \
  --api completion \
  --num-shots 5 \
  --num-examples 200 \
  --num-threads 128 \
  --max-tokens 512 \
  --temperature 0
