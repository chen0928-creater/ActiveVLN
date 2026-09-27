#!/usr/bin/env bash
set -euo pipefail

# Phase 1 for SGCA-GRPO V3.1:
# online Clause-State + Action supervised warmup with Habitat observations.
# Subgoals come only from the raw instruction and are safe prompt input.
# The oracle clause/state is used only as the target label and diagnostics.

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
EXPERIMENT_SEED="${EXPERIMENT_SEED:-2026}"
TRAIN_STEPS="${TRAIN_STEPS:-120}"
VALIDATION_FREQ="${VALIDATION_FREQ:-40}"
VAL_ROWS="${VAL_ROWS:-120}"
RUN_NAME="${RUN_NAME:-r2r_state_sft_clause_h800_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}}"

cd "$ROOT"

export MODE=state_sft_clause
export EXPERIMENT_SEED TRAIN_STEPS VALIDATION_FREQ VAL_ROWS RUN_NAME
export ROLLOUT_N=1
export MAX_SAMPLE_ATTEMPTS=1
export STATE_ACTION_IL_BC_WEIGHT="${STATE_ACTION_IL_BC_WEIGHT:-1.0}"
export STATE_ACTION_IL_DISABLE_POLICY_LOSS="${STATE_ACTION_IL_DISABLE_POLICY_LOSS:-true}"
export STATE_ACTION_FREE_RUN_EVAL_ENABLE="${STATE_ACTION_FREE_RUN_EVAL_ENABLE:-true}"
export STATE_ACTION_FREE_RUN_EVAL_INTERVAL="${STATE_ACTION_FREE_RUN_EVAL_INTERVAL:-8}"
export STATE_ACTION_FREE_RUN_EVAL_MAX_ITEMS="${STATE_ACTION_FREE_RUN_EVAL_MAX_ITEMS:-2}"
export ACTOR_LR="${ACTOR_LR:-5.0e-7}"

exec bash examples/vlnce/run_r2r_h800_sgca.sh

