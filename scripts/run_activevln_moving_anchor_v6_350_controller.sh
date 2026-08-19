#!/usr/bin/env bash
set -euo pipefail

# V6 keeps the empirically successful curriculum pressure active after the
# official 20-step warmup, but makes the acquisition boundary move instead of
# letting short/easy B0 dominate the full schedule. Navigation AMR remains a
# separate, budget-capped retry intervention. The only auxiliary gradient is
# the successful-route CVaR constraint; replay prefixes are never actor tokens.

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export DUAL_STATE_COMPLETION_ENABLE=0

export CONSTRAINED_MIN_GROUPS=${CONSTRAINED_MIN_GROUPS:-8}
export CONSTRAINED_MIN_MIXED_GROUPS=${CONSTRAINED_MIN_MIXED_GROUPS:-2}
export PROGRESSIVE_PROMOTION_WINDOWS=${PROGRESSIVE_PROMOTION_WINDOWS:-2}
export PROGRESSIVE_ROLLBACK_WINDOWS=${PROGRESSIVE_ROLLBACK_WINDOWS:-3}
export PROGRESSIVE_COOLDOWN_STEPS=${PROGRESSIVE_COOLDOWN_STEPS:-10}
export PROGRESSIVE_PROBE_RATIO=${PROGRESSIVE_PROBE_RATIO:-0.75}
export PROGRESSIVE_PROBE_PROBABILITY=${PROGRESSIVE_PROBE_PROBABILITY:-0.70}
export PROGRESSIVE_HARD_SLOT_R_HIGH=${PROGRESSIVE_HARD_SLOT_R_HIGH:-0.50}
export PROGRESSIVE_HARD_SLOT_R_LOW=${PROGRESSIVE_HARD_SLOT_R_LOW:-0.45}
export PROGRESSIVE_HARD_SLOT_TAIL_MARGIN=${PROGRESSIVE_HARD_SLOT_TAIL_MARGIN:-0.03}

# Collect anchors immediately, but leave their Lagrange multiplier at zero for
# the fast first 20 optimizer steps. From step 21 onward this is a real backward
# gradient on the worst-drifting successful action-token tail.
export PAC_ANCHOR_CAPACITY=${PAC_ANCHOR_CAPACITY:-24}
export PAC_ANCHOR_MARGIN_NATS=${PAC_ANCHOR_MARGIN_NATS:-0.02}
export PAC_ANCHOR_DUAL_INIT=${PAC_ANCHOR_DUAL_INIT:-0.04}
export PAC_ANCHOR_DUAL_LR=${PAC_ANCHOR_DUAL_LR:-0.01}
export PAC_ANCHOR_DUAL_MAX=${PAC_ANCHOR_DUAL_MAX:-0.20}
export PAC_ANCHOR_TARGET_VIOLATION=${PAC_ANCHOR_TARGET_VIOLATION:-0.005}
export PAC_ANCHOR_WARMUP_STEPS=${PAC_ANCHOR_WARMUP_STEPS:-20}
export PAC_ANCHOR_MAX_CONTEXT_TOKENS=${PAC_ANCHOR_MAX_CONTEXT_TOKENS:-2400}
export PAC_ANCHOR_TAIL_FRACTION=${PAC_ANCHOR_TAIL_FRACTION:-0.20}
export PAC_ANCHOR_PREFER_LENGTH_BINS=${PAC_ANCHOR_PREFER_LENGTH_BINS:-[1,3,0,2,4]}
export PAC_ANCHOR_MIN_AGE_STEPS=${PAC_ANCHOR_MIN_AGE_STEPS:-5}
export PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS=${PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS:-5}
export PAC_ANCHOR_BIN_DRIFT_EMA_DECAY=${PAC_ANCHOR_BIN_DRIFT_EMA_DECAY:-0.80}

# The retired source-aggregate projection cannot protect a learned 4/4 route,
# because current-batch aggregate GRPO gradients do not reliably measure
# historical behavior loss, even when distance reward leaves a nonzero update.
# Stratified age-gated Route-CVaR is the behavior-level gradient used here.
export FRONTIER_GRADIENT_GUARD_ENABLE=0

export SEED=${SEED:-2026}
export VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet}
export EVAL_EPISODES=${EVAL_EPISODES:-613}
export EVAL_CHUNKS=${EVAL_CHUNKS:-16}
export EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}

export SAVE_FREQ=${SAVE_FREQ:-50}
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-3}
export MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-3}

export RUN_TAG=${RUN_TAG:-20260816_moving_anchor_v6_1}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_moving_anchor_v6_1_sft_seed${SEED}_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_moving_anchor_v6}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
export FULL_TRAINING_STEPS=${FULL_TRAINING_STEPS:-350}
export CONTROLLER_FINAL_STEP=${CONTROLLER_FINAL_STEP:-350}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
