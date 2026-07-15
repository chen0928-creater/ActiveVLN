#!/usr/bin/env bash
set -euo pipefail

# Phase 1 for SGCA-GRPO V3:
# online state-action supervised warmup with Habitat observations.
# The oracle compact state is used only as a target label, never as prompt input.

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
EXPERIMENT_SEED="${EXPERIMENT_SEED:-2026}"
TRAIN_STEPS="${TRAIN_STEPS:-120}"
VALIDATION_FREQ="${VALIDATION_FREQ:-40}"
VAL_ROWS="${VAL_ROWS:-120}"
RUN_NAME="${RUN_NAME:-r2r_state_sft_h800_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}}"

cd "$ROOT"

export MODE=state_sft
export EXPERIMENT_SEED TRAIN_STEPS VALIDATION_FREQ VAL_ROWS RUN_NAME
export ROLLOUT_N=1
export MAX_SAMPLE_ATTEMPTS=1
export STATE_ACTION_IL_BC_WEIGHT="${STATE_ACTION_IL_BC_WEIGHT:-1.0}"
export STATE_ACTION_IL_DISABLE_POLICY_LOSS="${STATE_ACTION_IL_DISABLE_POLICY_LOSS:-true}"
export ACTOR_LR="${ACTOR_LR:-5.0e-7}"

exec bash examples/vlnce/run_r2r_h800_sgca.sh
