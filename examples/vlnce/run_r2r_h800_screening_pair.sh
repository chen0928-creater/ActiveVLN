#!/usr/bin/env bash
set -euo pipefail

# A controlled 4xH800 screening experiment:
#   2 H800s: FSDP2 + vLLM
#   2 H800s: Habitat server
# The baseline and SGCA/ablation runs use identical normal-rollout budgets.

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
EXPERIMENT_SEED="${EXPERIMENT_SEED:-2026}"
TRAIN_STEPS="${TRAIN_STEPS:-160}"
VALIDATION_FREQ="${VALIDATION_FREQ:-40}"
VAL_ROWS="${VAL_ROWS:-120}"
BASELINE_RUN_NAME="${BASELINE_RUN_NAME:-r2r_baseline_h800_screen_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}}"
CANDIDATE_MODE="${CANDIDATE_MODE:-v3_full}"
CANDIDATE_RUN_NAME="${CANDIDATE_RUN_NAME:-r2r_${CANDIDATE_MODE}_h800_screen_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}}"
RUN_BASELINE="${RUN_BASELINE:-true}"

cd "$ROOT"
export EXPERIMENT_SEED TRAIN_STEPS VALIDATION_FREQ VAL_ROWS
export BASELINE_RUN_NAME CANDIDATE_RUN_NAME CANDIDATE_MODE RUN_BASELINE

exec bash examples/vlnce/run_r2r_h800_pair.sh
