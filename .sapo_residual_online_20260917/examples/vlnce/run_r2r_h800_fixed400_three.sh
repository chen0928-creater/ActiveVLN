#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
TRAIN_PYTHON="${TRAIN_PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python}"
SERVER_PYTHON="${SERVER_PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/userdata/chenkq/rae_vln/outputs/activevln_recovery_runs}"
EVAL_ROOT="${EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/r2r_fixed400}"
LOG_ROOT="${LOG_ROOT:-/userdata/chenkq/rae_vln/logs}"

SUBSET_SEED="${SUBSET_SEED:-2026}"
MAX_EPISODES="${MAX_EPISODES:-400}"
CHUNKS="${CHUNKS:-4}"
PORT="${PORT:-8003}"
VLLM_GPUS="${VLLM_GPUS:-0,1}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-}"
HABITAT_GPUS="${HABITAT_GPUS:-2,3}"
ALLOW_RESUME="${ALLOW_RESUME:-0}"

IL_MODEL="${IL_MODEL:-/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn}"
BASELINE_RUN_NAME="${BASELINE_RUN_NAME:-r2r_baseline_h800_screen_seed2026_step160}"
CANDIDATE_MODE="${CANDIDATE_MODE:-v3_full}"
CANDIDATE_RUN_NAME="${CANDIDATE_RUN_NAME:-r2r_${CANDIDATE_MODE}_h800_screen_seed2026_step160}"
EXPORT_ROOT="${EXPORT_ROOT:-$OUTPUT_ROOT/_hf_exports}"

RUN_TAG="${RUN_TAG:-seed${SUBSET_SEED}_${MAX_EPISODES}_$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_ROOT="$EVAL_ROOT/$RUN_TAG"
EPISODE_IDS_FILE="${EPISODE_IDS_FILE:-$EVAL_ROOT/episode_ids_seed${SUBSET_SEED}_${MAX_EPISODES}.json}"

cd "$ROOT"
mkdir -p "$RUN_ROOT" "$LOG_ROOT" "$EXPORT_ROOT"

check_gpu_set_free() {
  local label="$1"
  local raw="$2"
  local -a ids
  IFS=',' read -r -a ids <<<"$raw"
  for id in "${ids[@]}"; do
    if [[ ! "$id" =~ ^[0-9]+$ ]]; then
      echo "$label contains an invalid GPU ID: $id" >&2
      exit 1
    fi
    if ! nvidia-smi -i "$id" >/dev/null 2>&1; then
      echo "$label GPU $id does not exist." >&2
      exit 1
    fi
    pids="$(nvidia-smi -i "$id" --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')"
    if [[ -n "$pids" ]]; then
      echo "$label GPU $id already has compute process(es): $pids" >&2
      echo "Refusing to affect another user's workload." >&2
      exit 1
    fi
  done
}

nvidia-smi
all_eval_gpu_count="$(printf '%s\n' ${VLLM_GPUS//,/ } ${HABITAT_GPUS//,/ } | sort -u | wc -l)"
all_eval_gpu_slots="$(printf '%s\n' ${VLLM_GPUS//,/ } ${HABITAT_GPUS//,/ } | sed '/^[[:space:]]*$/d' | wc -l)"
if (( all_eval_gpu_count != all_eval_gpu_slots )); then
  echo "VLLM_GPUS and HABITAT_GPUS must not overlap." >&2
  exit 1
fi
check_gpu_set_free VLLM_GPUS "$VLLM_GPUS"
check_gpu_set_free HABITAT_GPUS "$HABITAT_GPUS"

step_for_run() {
  local run_name="$1"
  "$TRAIN_PYTHON" - "$OUTPUT_ROOT/$run_name/checkpoints/best_checkpoint.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    print(int(json.load(f)["step"]))
PY
}

export_best_if_needed() {
  local run_name="$1"
  local target_dir="$2"
  if [[ -f "$target_dir/config.json" ]]; then
    echo "HF export already exists: $target_dir"
    return 0
  fi
  RUN_NAME="$run_name" TARGET_DIR="$target_dir" bash examples/vlnce/export_best_h800.sh
}

BASELINE_STEP="$(step_for_run "$BASELINE_RUN_NAME")"
CANDIDATE_STEP="$(step_for_run "$CANDIDATE_RUN_NAME")"
BASELINE_HF="$EXPORT_ROOT/${BASELINE_RUN_NAME}_best_step${BASELINE_STEP}_hf"
CANDIDATE_HF="$EXPORT_ROOT/${CANDIDATE_RUN_NAME}_best_step${CANDIDATE_STEP}_hf"

echo "IL model: $IL_MODEL"
echo "Baseline run best step: $BASELINE_STEP"
echo "$CANDIDATE_MODE run best step: $CANDIDATE_STEP"
echo "Episode IDs file: $EPISODE_IDS_FILE"
echo "Run root: $RUN_ROOT"
echo "vLLM GPU(s): $VLLM_GPUS"
echo "vLLM tensor parallel size: ${TENSOR_PARALLEL_SIZE:-auto}"
echo "Habitat eval GPU(s): $HABITAT_GPUS"

export_best_if_needed "$BASELINE_RUN_NAME" "$BASELINE_HF"
export_best_if_needed "$CANDIDATE_RUN_NAME" "$CANDIDATE_HF"

cleanup_vllm() {
  PORT="$PORT" PID_FILE="$LOG_ROOT/vllm_eval_r2r_${PORT}.pid" \
    bash examples/vlnce/stop_eval_vllm_r2r_h800.sh || true
}
trap cleanup_vllm EXIT

run_one_model() {
  local name="$1"
  local model_path="$2"
  local result_path="$RUN_ROOT/$name"
  local vllm_log="$LOG_ROOT/vllm_eval_${RUN_TAG}_${name}_${PORT}.log"

  echo "=============================="
  echo "Evaluating $name"
  echo "Model: $model_path"
  echo "Result: $result_path"

  if [[ -d "$result_path/log" ]]; then
    local done_count
    done_count="$(find "$result_path/log" -name 'stats_*.json' | wc -l)"
    if [[ "$ALLOW_RESUME" == "1" && "$done_count" -ge "$MAX_EPISODES" ]]; then
      echo "$name already has $done_count result files; skipping."
      return 0
    fi
  fi

  cleanup_vllm
  MODEL_PATH="$model_path" \
    VLLM_GPUS="$VLLM_GPUS" \
    TENSOR_PARALLEL_SIZE="$TENSOR_PARALLEL_SIZE" \
    PORT="$PORT" \
    LOG_PATH="$vllm_log" \
    PID_FILE="$LOG_ROOT/vllm_eval_r2r_${PORT}.pid" \
    bash examples/vlnce/start_eval_vllm_r2r_h800.sh

  ACTIVEVLN_ROOT="$ROOT" \
    SERVER_PYTHON="$SERVER_PYTHON" \
    PORT="$PORT" \
    CHUNKS="$CHUNKS" \
    MAX_EPISODES="$MAX_EPISODES" \
    SUBSET_SEED="$SUBSET_SEED" \
    EPISODE_IDS_FILE="$EPISODE_IDS_FILE" \
    RESULT_PATH="$result_path" \
    HABITAT_GPUS="$HABITAT_GPUS" \
    ALLOW_RESUME="$ALLOW_RESUME" \
    bash examples/vlnce/eval_r2r_fixed_subset_h800.sh

  cleanup_vllm
}

run_one_model "il_sft" "$IL_MODEL"
run_one_model "baseline_best_step${BASELINE_STEP}" "$BASELINE_HF"
run_one_model "${CANDIDATE_MODE}_best_step${CANDIDATE_STEP}" "$CANDIDATE_HF"

"$SERVER_PYTHON" scripts/compare_three_r2r_results.py \
  --result "il_sft=$RUN_ROOT/il_sft" \
  --result "baseline_best_step${BASELINE_STEP}=$RUN_ROOT/baseline_best_step${BASELINE_STEP}" \
  --result "${CANDIDATE_MODE}_best_step${CANDIDATE_STEP}=$RUN_ROOT/${CANDIDATE_MODE}_best_step${CANDIDATE_STEP}" \
  --episode-ids-file "$EPISODE_IDS_FILE" \
  --output-md "$RUN_ROOT/paired_comparison.md" \
  --output-csv "$RUN_ROOT/paired_episode_metrics.csv"

echo "Fixed-400 evaluation complete: $RUN_ROOT"
