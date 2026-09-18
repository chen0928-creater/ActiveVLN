#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a local Hugging Face model}"
VLLM="${VLLM:-/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/vllm}"
PORT="${PORT:-8003}"
VLLM_GPUS="${VLLM_GPUS:-${GPU:-4}}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-}"
LOG_PATH="${LOG_PATH:-/userdata/chenkq/rae_vln/logs/vllm_eval_r2r_${PORT}.log}"
PID_FILE="${PID_FILE:-/userdata/chenkq/rae_vln/logs/vllm_eval_r2r_${PORT}.pid}"

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  echo "MODEL_PATH is not a local Hugging Face model: $MODEL_PATH" >&2
  exit 1
fi
if [[ ! -x "$VLLM" ]]; then
  echo "Missing vLLM executable: $VLLM" >&2
  exit 1
fi
if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "A model server is already responding on port $PORT." >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG_PATH")" "$(dirname "$PID_FILE")"
export CUDA_VISIBLE_DEVICES="$VLLM_GPUS"
export HF_HOME="${HF_HOME:-/userdata/chenkq/rae_vln/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export RAY_TMPDIR="${RAY_TMPDIR:-/userdata/chenkq/ray/eval_vllm_${PORT}}"
export TMPDIR="${TMPDIR:-/userdata/chenkq/rae_vln/cache/tmp}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
mkdir -p "$RAY_TMPDIR" "$TMPDIR"

if [[ -z "$TENSOR_PARALLEL_SIZE" ]]; then
  IFS=',' read -r -a _vllm_gpu_ids <<<"$VLLM_GPUS"
  TENSOR_PARALLEL_SIZE="${#_vllm_gpu_ids[@]}"
fi

nohup nice -n 5 "$VLLM" serve "$MODEL_PATH" \
  --task generate \
  --trust-remote-code \
  --limit-mm-per-prompt image=200,video=0 \
  --mm-processor-kwargs '{"max_pixels":80000}' \
  --max-model-len 32768 \
  --enable-prefix-caching \
  --disable-log-requests \
  --gpu-memory-utilization 0.85 \
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
  --port "$PORT" \
  >"$LOG_PATH" 2>&1 &
echo "$!" >"$PID_FILE"

for _ in $(seq 1 180); do
  if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM evaluation server ready: http://127.0.0.1:${PORT}/v1"
    echo "PID: $(cat "$PID_FILE")"
    echo "Log: $LOG_PATH"
    exit 0
  fi
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "vLLM exited during startup." >&2
    tail -n 100 "$LOG_PATH" >&2 || true
    exit 1
  fi
  sleep 2
done

echo "vLLM did not become ready within 360 seconds." >&2
tail -n 100 "$LOG_PATH" >&2 || true
exit 1
