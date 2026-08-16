#!/usr/bin/env bash
set -euo pipefail

# V5: preserve the original training distribution unless a directed raw-length
# bucket has conservative positive uplift over naturally sampled Uniform.
# Navigation AMR/RBS remains enabled and may replace at most one retry group.
# Route-CVaR anchors protect the worst 20% drift among all current-policy
# action tokens of successful normal trajectories; replay prefix stays masked.

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=uplift_anchor_v5
export DUAL_STATE_COMPLETION_ENABLE=0

export CONSTRAINED_MIN_GROUPS=${CONSTRAINED_MIN_GROUPS:-8}
export CONSTRAINED_MIN_MIXED_GROUPS=${CONSTRAINED_MIN_MIXED_GROUPS:-2}
export CONSTRAINED_MAX_SIM_COST_RATIO=${CONSTRAINED_MAX_SIM_COST_RATIO:-1.50}
export CONSTRAINED_MAX_TOKEN_COST_RATIO=${CONSTRAINED_MAX_TOKEN_COST_RATIO:-1.50}
export CONSTRAINED_RESERVED_AMR_SLOTS=1
export UPLIFT_MIN_RELATIVE_GAIN=${UPLIFT_MIN_RELATIVE_GAIN:-0.05}
export UPLIFT_DEPLOY_PROBABILITY=${UPLIFT_DEPLOY_PROBABILITY:-0.80}

export PAC_ANCHOR_CAPACITY=${PAC_ANCHOR_CAPACITY:-24}
export PAC_ANCHOR_MARGIN_NATS=${PAC_ANCHOR_MARGIN_NATS:-0.02}
export PAC_ANCHOR_DUAL_INIT=${PAC_ANCHOR_DUAL_INIT:-0.05}
export PAC_ANCHOR_DUAL_LR=${PAC_ANCHOR_DUAL_LR:-0.02}
export PAC_ANCHOR_DUAL_MAX=${PAC_ANCHOR_DUAL_MAX:-0.30}
export PAC_ANCHOR_TARGET_VIOLATION=${PAC_ANCHOR_TARGET_VIOLATION:-0.005}
export PAC_ANCHOR_WARMUP_STEPS=${PAC_ANCHOR_WARMUP_STEPS:-2}
export PAC_ANCHOR_MAX_CONTEXT_TOKENS=${PAC_ANCHOR_MAX_CONTEXT_TOKENS:-3200}
export PAC_ANCHOR_TAIL_FRACTION=${PAC_ANCHOR_TAIL_FRACTION:-0.20}

# The old aggregate GRPO gradient guard is deliberately off: a 4/4 or 0/4
# long-route group has no success-only GRPO gradient, so it cannot protect the
# capability that actually regressed. Route-CVaR supplies a nonzero behavioral
# gradient whenever a previously successful action tail loses likelihood.
export FRONTIER_GRADIENT_GUARD_ENABLE=0

export SEED=${SEED:-2026}
export VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet}
export EVAL_EPISODES=${EVAL_EPISODES:-613}
export EVAL_CHUNKS=${EVAL_CHUNKS:-16}
export EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}

export SAVE_FREQ=${SAVE_FREQ:-50}
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-3}
export MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-3}

export RUN_TAG=${RUN_TAG:-20260816_uplift_anchor_v5}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_uplift_anchor_v5_sft_seed${SEED}_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_uplift_anchor_v5}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
export FULL_TRAINING_STEPS=350
export CONTROLLER_FINAL_STEP=350

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
