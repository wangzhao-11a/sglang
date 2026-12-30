#!/usr/bin/env bash
# Reproduce Ling-3.1-flash (560B FP8 E4M3 [128,128], TP2xPP8) on a single 16-die Ascend A3 node.
#
# Hardware: single Ascend A3 node (16x Ascend910_9392, 64 GiB/die), CANN 9.2.0.
# Code:     branch feat/ling31-a3-prep (base 6c552cc0f1, HEAD 4e3be502e9).
# Model:    inclusionAI/Ling-3.1-flash (535 GB, 54 safetensors).
# Results:  - load_weight=502.48 s, 3,750,272 KV tokens, HBM 41,732-60,153 MB/die
#           - B=1 determinism (4x2): 4/4 BIT-EXACT (max_lp_diff=0.00000000)
#           - GSM8K 5-shot / 200q (T=0, parallel=16): 0.845 raw (169/200) / 0.915 first-####
#           - bs=16 (128 tok, T=0): 16/16 ok, 16.44 tok/s, P50 124.573 s
#
# Usage: bash repro_ling31_a3.sh [model_path] [gsm8k_jsonl] [port]
set -euo pipefail

MODEL_PATH="${1:-/data/models/inclusionAI/Ling-3.1-flash}"
GSM8K_PATH="${2:-/data/datasets/gsm8k/test.jsonl}"
PORT="${3:-30000}"
BASE_URL="http://127.0.0.1:${PORT}"
LOG=/tmp/ling31_server.log

export SGLANG_NPU_USE_MLAPO=0
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=0
export SGLANG_DISABLE_NPU_FUSED_SPLIT_QK_NORM=1
export ASCEND_USE_FIA=1
export SGLANG_DISABLE_TRITON_NORM_GATE=0
export SGLANG_NPU_BLOCK_FP8_DEQUANT_BF16=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

python3 -u -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name Ling-3.1-flash \
  --trust-remote-code \
  --device npu \
  --attention-backend ascend \
  --tp-size 2 \
  --pp-size 8 \
  --mem-fraction-static 0.85 \
  --disable-radix-cache \
  --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph \
  --host 0.0.0.0 \
  --port "${PORT}" \
  > "${LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

# Wait up to 30 min for /v1/models (real load takes ~550 s on 16 dies).
for _ in $(seq 1 180); do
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

# Quick smoke check.
curl -sf "${BASE_URL}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Ling-3.1-flash","prompt":"Question: What is 17 * 23?\nAnswer:","temperature":0,"max_tokens":16}' \
  | python3 -m json.tool

# GSM8K 5-shot / 200 questions (matches test_npu_ling_3_1_flash.py).
python3 -u -m sglang.test.few_shot_gsm8k \
  --num-shots 5 \
  --data-path "${GSM8K_PATH}" \
  --num-questions 200 \
  --max-new-tokens 512 \
  --parallel 16 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --temperature 0.0
