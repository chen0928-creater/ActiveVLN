#!/usr/bin/env bash
set -euo pipefail

# V14 preserves the exact V6 task objective while it is efficient, then
# continuously fills only the measured task-update-energy deficit with the
# proven V9 single-pass structural credit. No parameter-gradient projection.

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export DUAL_STATE_COMPLETION_ENABLE=0

export MOVING_TASK_PRIMARY_SIGNAL=1
export MOVING_STRUCTURAL_SIGNAL=0
export MOVING_CHALLENGER_GATE=0

export STRUCTURAL_MILESTONE_ENABLE=1
export STRUCTURAL_ADAPTIVE_PHASE_ENABLE=1
export STRUCTURAL_ADAPTIVE_PHASE_MODE=task_energy_deficit
export STRUCTURAL_LIFECYCLE_ENABLE=0
export STRUCTURAL_MAX_RELATIVE_RMS=1.0
export STRUCTURAL_GRADIENT_GUARD_ENABLE=0
export FRONTIER_GRADIENT_GUARD_ENABLE=0

# Frozen V6 controller evidence requirements. V14 reuses them instead of
# introducing a validation threshold or a fixed switch step.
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

# Frozen positive V6/V9 behavioral retention path; this is not a gradient
# projection and does not alter the ordinary task advantage.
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

export TRAIN_SERVER_GPUS=${TRAIN_SERVER_GPUS:-1,2}
export TRAINER_GPUS=${TRAINER_GPUS:-3,4}
export EVAL_HABITAT_GPUS=${EVAL_HABITAT_GPUS:-1,2}
export EVAL_VLLM_GPUS=${EVAL_VLLM_GPUS:-3,4}
export EXPECTED_TRAINER_GPUS=${EXPECTED_TRAINER_GPUS:-3,4}

export RUN_TAG=${RUN_TAG:-20260827_task_signal_deficit_v14}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_task_signal_deficit_v14_sft_seed${SEED}_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_task_signal_deficit_v14}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
