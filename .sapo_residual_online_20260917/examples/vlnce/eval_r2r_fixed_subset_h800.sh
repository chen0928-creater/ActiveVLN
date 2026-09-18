#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
SERVER_PYTHON="${SERVER_PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python}"
PORT="${PORT:-8003}"
CHUNKS="${CHUNKS:-4}"
MAX_EPISODES="${MAX_EPISODES:-400}"
SUBSET_SEED="${SUBSET_SEED:-2026}"
EPISODE_IDS_FILE="${EPISODE_IDS_FILE:-/userdata/chenkq/rae_vln/eval_results/r2r_fixed400_seed${SUBSET_SEED}/episode_ids_seed${SUBSET_SEED}_${MAX_EPISODES}.json}"
RESULT_PATH="${RESULT_PATH:?Set RESULT_PATH to a unique output directory}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT/vlnce_server/VLN_CE/vlnce_baselines/config/r2r_baselines/activevln_r2r_test.yaml}"
HABITAT_GPUS="${HABITAT_GPUS:-5}"

cd "$ROOT"
if [[ ! -x "$SERVER_PYTHON" ]]; then
  echo "Missing evaluation Python: $SERVER_PYTHON" >&2
  exit 1
fi
if [[ -e "$RESULT_PATH" && "${ALLOW_RESUME:-0}" != "1" ]]; then
  echo "Result path already exists: $RESULT_PATH" >&2
  echo "Set ALLOW_RESUME=1 to resume the same model and subset." >&2
  exit 1
fi

mkdir -p "$(dirname "$EPISODE_IDS_FILE")"
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-http://127.0.0.1:${PORT}/v1}"
export PYTHONPATH="$ROOT/vlnce_server:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$HABITAT_GPUS"
export HF_HOME="${HF_HOME:-/userdata/chenkq/rae_vln/hf_cache}"
export TMPDIR="${TMPDIR:-/userdata/chenkq/rae_vln/cache/tmp}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
mkdir -p "$TMPDIR"

IFS=',' read -r -a _habitat_gpu_ids <<<"$HABITAT_GPUS"
SIMULATOR_GPU_IDS="${SIMULATOR_GPU_IDS:-}"
if [[ -z "$SIMULATOR_GPU_IDS" ]]; then
  SIMULATOR_GPU_IDS="$(
    for idx in "${!_habitat_gpu_ids[@]}"; do
      if [[ "$idx" -gt 0 ]]; then
        printf ','
      fi
      printf '%s' "$idx"
    done
  )"
fi

if ! curl --noproxy '*' -fsS --max-time 5 "$OPENAI_API_BASE/models" >/dev/null; then
  echo "No local OpenAI-compatible model server at $OPENAI_API_BASE" >&2
  echo "Start vLLM first, then rerun this command." >&2
  exit 1
fi

"$SERVER_PYTHON" eval/vlnce/eval_vlnce.py \
  --exp-config "$CONFIG_PATH" \
  --split-num "$CHUNKS" \
  --result-path "$RESULT_PATH" \
  --action-space r2r \
  --max-turns 120 \
  --max-episodes "$MAX_EPISODES" \
  --subset-seed "$SUBSET_SEED" \
  --episode-ids-file "$EPISODE_IDS_FILE" \
  --simulator-gpu-ids "$SIMULATOR_GPU_IDS" \
  --disable-topdown-map

"$SERVER_PYTHON" eval/vlnce/analyze_results.py --path "$RESULT_PATH"
