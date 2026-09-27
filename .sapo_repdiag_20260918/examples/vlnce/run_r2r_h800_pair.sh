#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/userdata/chenkq/rae_vln/outputs/activevln_recovery_runs}"
LOG_ROOT="${LOG_ROOT:-/userdata/chenkq/rae_vln/logs}"
EXPERIMENT_SEED="${EXPERIMENT_SEED:-2026}"
TRAIN_STEPS="${TRAIN_STEPS:-350}"
VALIDATION_FREQ="${VALIDATION_FREQ:-50}"
VAL_ROWS="${VAL_ROWS:-80}"
BASELINE_RUN_NAME="${BASELINE_RUN_NAME:-r2r_baseline_h800_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}}"
CANDIDATE_MODE="${CANDIDATE_MODE:-v3_full}"
CANDIDATE_RUN_NAME="${CANDIDATE_RUN_NAME:-r2r_${CANDIDATE_MODE}_h800_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}}"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:5001}"
RUN_BASELINE="${RUN_BASELINE:-true}"

cleanup_server_envs() {
  curl --noproxy '*' -fsS --max-time 30 \
    -H 'Content-Type: application/json' \
    -X POST "$SERVER_URL/batch/close" \
    -d '{"env_ids": null}' >/dev/null || true
}
trap cleanup_server_envs EXIT

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES to exactly two authorized training GPU IDs." >&2
  exit 1
fi

mkdir -p "$LOG_ROOT"
cd "$ROOT"
cleanup_server_envs

if [[ "$RUN_BASELINE" == "true" || "$RUN_BASELINE" == "1" ]]; then
  MODE=baseline \
  RUN_NAME="$BASELINE_RUN_NAME" \
  TRAIN_STEPS="$TRAIN_STEPS" \
    EXPERIMENT_SEED="$EXPERIMENT_SEED" \
    VALIDATION_FREQ="$VALIDATION_FREQ" \
    VAL_ROWS="$VAL_ROWS" \
    bash examples/vlnce/run_r2r_h800_sgca.sh \
    2>&1 | tee "$LOG_ROOT/${BASELINE_RUN_NAME}.log"
else
  echo "Skipping baseline because RUN_BASELINE=$RUN_BASELINE"
fi

MODE="$CANDIDATE_MODE" \
RUN_NAME="$CANDIDATE_RUN_NAME" \
TRAIN_STEPS="$TRAIN_STEPS" \
  EXPERIMENT_SEED="$EXPERIMENT_SEED" \
  VALIDATION_FREQ="$VALIDATION_FREQ" \
  VAL_ROWS="$VAL_ROWS" \
  bash examples/vlnce/run_r2r_h800_sgca.sh \
  2>&1 | tee "$LOG_ROOT/${CANDIDATE_RUN_NAME}.log"

if [[ "$RUN_BASELINE" == "true" || "$RUN_BASELINE" == "1" ]]; then
  /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
    scripts/compare_best_checkpoints.py \
    --baseline-run "$OUTPUT_ROOT/$BASELINE_RUN_NAME" \
    --candidate-run "$OUTPUT_ROOT/$CANDIDATE_RUN_NAME" \
    | tee "$LOG_ROOT/r2r_h800_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}_best_comparison.md"
else
  echo "Candidate-only run completed: $OUTPUT_ROOT/$CANDIDATE_RUN_NAME"
fi
