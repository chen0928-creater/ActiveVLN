#!/usr/bin/env bash
set -euo pipefail

# Capability-Constrained Dual-Frontier GRPO v4.
#
# The data path guarantees one reference group in every frozen raw-length bin,
# reserves one of two intervention slots for delayed Navigation-AMR, and grants
# the remaining direct slot only to a full-cost positive-LCB acquisition bin.
# The policy objective balances capability bins before mixing interventions;
# the gradient guard acts only when the proposed total update has a negative
# margin against the capability-reference update.

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=constrained_v4
export DUAL_STATE_COMPLETION_ENABLE=0

export CONSTRAINED_MIN_GROUPS=${CONSTRAINED_MIN_GROUPS:-8}
export CONSTRAINED_MIN_MIXED_GROUPS=${CONSTRAINED_MIN_MIXED_GROUPS:-2}
export CONSTRAINED_MAX_SIM_COST_RATIO=${CONSTRAINED_MAX_SIM_COST_RATIO:-1.50}
export CONSTRAINED_MAX_TOKEN_COST_RATIO=${CONSTRAINED_MAX_TOKEN_COST_RATIO:-1.50}
export CONSTRAINED_RESERVED_AMR_SLOTS=1

export FRONTIER_GRADIENT_GUARD_ENABLE=1
export FRONTIER_GRADIENT_GUARD_MODE=${FRONTIER_GRADIENT_GUARD_MODE:-project}
export FRONTIER_GRADIENT_GUARD_OBJECTIVE=capability_balanced
export FRONTIER_GRADIENT_GUARD_START_STEP=21
export FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP=21
export FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO=0.10

export SEED=${SEED:-2026}
export VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet}
export EVAL_EPISODES=${EVAL_EPISODES:-613}
export EVAL_CHUNKS=${EVAL_CHUNKS:-16}
export EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}

# Checkpoint only at the official 50-step evaluation boundaries.  A maximum of
# three allows the historical best, the current continuation point, and the new
# unevaluated candidate to coexist; the controller prunes again after eval.
export SAVE_FREQ=${SAVE_FREQ:-50}
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-3}
export MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-3}

export RUN_TAG=${RUN_TAG:-20260816_capability_constrained_v4_ranksyncfix3}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_capability_constrained_v4_sft_seed${SEED}_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_capability_constrained_v4}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
export FULL_TRAINING_STEPS=350
export CONTROLLER_FINAL_STEP=350

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
