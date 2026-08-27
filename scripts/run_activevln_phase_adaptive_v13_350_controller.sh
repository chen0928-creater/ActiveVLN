#!/usr/bin/env bash
set -euo pipefail

# V13 is the evidence-backed composition of two matched positive results:
# exact V6 acquisition from SFT, followed by exact single-pass V9 structural
# credit only after reference groups cease to be confidently acquisition-
# dominated.  There is no parameter-gradient snapshot/projection path.

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export DUAL_STATE_COMPLETION_ENABLE=0

# Keep the V6 moving boundary task-primary. Structural credit cannot promote
# its own future data distribution after the phase transition.
export MOVING_TASK_PRIMARY_SIGNAL=1
export MOVING_STRUCTURAL_SIGNAL=0
export MOVING_CHALLENGER_GATE=0

# Always collect ordered Habitat milestone diagnostics. During acquisition the
# effective structural lambda is exactly zero; after the reference-side phase
# test promotes, the original V9 token-level objective joins the ordinary GRPO
# advantage in the same actor backward.
export STRUCTURAL_MILESTONE_ENABLE=1
export STRUCTURAL_ADAPTIVE_PHASE_ENABLE=1
export STRUCTURAL_LIFECYCLE_ENABLE=0
export STRUCTURAL_MAX_RELATIVE_RMS=1.0
export STRUCTURAL_GRADIENT_GUARD_ENABLE=0
export FRONTIER_GRADIENT_GUARD_ENABLE=0

# Frozen V6 moving-boundary settings.
export CONSTRAINED_MIN_GROUPS=8
export CONSTRAINED_MIN_MIXED_GROUPS=2
export PROGRESSIVE_PROMOTION_WINDOWS=2
export PROGRESSIVE_ROLLBACK_WINDOWS=3
export PROGRESSIVE_COOLDOWN_STEPS=10
export PROGRESSIVE_PROBE_RATIO=0.75
export PROGRESSIVE_PROBE_PROBABILITY=0.70
export PROGRESSIVE_HARD_SLOT_R_HIGH=0.50
export PROGRESSIVE_HARD_SLOT_R_LOW=0.45
export PROGRESSIVE_HARD_SLOT_TAIL_MARGIN=0.03

# Frozen V6/V9 historical-success Route-CVaR. This is a behavioral likelihood
# constraint over saved successful actions, not the removed aggregate-gradient
# projection.
export PAC_PROTECTION_MODE=route_token_cvar
export PAC_ANCHOR_CAPACITY=24
export PAC_ANCHOR_MARGIN_NATS=0.02
export PAC_ANCHOR_DUAL_INIT=0.04
export PAC_ANCHOR_DUAL_LR=0.01
export PAC_ANCHOR_DUAL_MAX=0.20
export PAC_ANCHOR_TARGET_VIOLATION=0.005
export PAC_ANCHOR_WARMUP_STEPS=20
export PAC_ANCHOR_MAX_CONTEXT_TOKENS=2400
export PAC_ANCHOR_TAIL_FRACTION=0.20
export PAC_ANCHOR_PREFER_LENGTH_BINS='[1,3,0,2,4]'
export PAC_ANCHOR_MIN_AGE_STEPS=5
export PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS=5
export PAC_ANCHOR_BIN_DRIFT_EMA_DECAY=0.80

# Execution-only H800 protection validated by the V9 run. These do not alter
# rollout, rewards, advantages, optimizer state, or sampling semantics.
export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40

export SEED=${SEED:-2026}
export VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet}
export EVAL_EPISODES=${EVAL_EPISODES:-613}
export EVAL_CHUNKS=${EVAL_CHUNKS:-16}
export EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}

export SAVE_FREQ=${SAVE_FREQ:-50}
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-3}
export MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-3}
export FULL_TRAINING_STEPS=${FULL_TRAINING_STEPS:-350}
export CONTROLLER_FINAL_STEP=${CONTROLLER_FINAL_STEP:-350}

# Explicit physical allocation most recently authorized by the user.
export TRAIN_SERVER_GPUS=${TRAIN_SERVER_GPUS:-1,2}
export TRAINER_GPUS=${TRAINER_GPUS:-3,4}
export EVAL_HABITAT_GPUS=${EVAL_HABITAT_GPUS:-1,2}
export EVAL_VLLM_GPUS=${EVAL_VLLM_GPUS:-3,4}
export EXPECTED_TRAINER_GPUS=${EXPECTED_TRAINER_GPUS:-3,4}

export RUN_TAG=${RUN_TAG:-20260827_phase_adaptive_v13}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_phase_adaptive_v13_sft_seed${SEED}_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_phase_adaptive_v13}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
