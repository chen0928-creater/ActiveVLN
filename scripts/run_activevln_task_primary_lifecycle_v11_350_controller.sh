#!/usr/bin/env bash
set -euo pipefail

# V11 keeps the empirically fast V6 acquisition path, but prevents structural
# consolidation from changing what the Frontier samples or opposing the exact
# task/Route-CVaR update.  K itself is the phase controller: K<=2 is pure task
# acquisition; K>=3 may refine success-discriminative physical action cost.

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export DUAL_STATE_COMPLETION_ENABLE=0

# Task-success learning alone moves the adjacent capability boundary.
# Structural energy cannot promote its own training distribution.
export MOVING_TASK_PRIMARY_SIGNAL=1
export MOVING_STRUCTURAL_SIGNAL=0
export MOVING_CHALLENGER_GATE=1

# Structural credit is lifecycle-gated and optimized in a separate exact PPO
# pass.  Only the auxiliary gradient is norm-capped/projected on conflict.
export STRUCTURAL_MILESTONE_ENABLE=1
export STRUCTURAL_LIFECYCLE_ENABLE=1
export STRUCTURAL_MAX_RELATIVE_RMS=1.0
export STRUCTURAL_GRADIENT_GUARD_ENABLE=1
export STRUCTURAL_GRADIENT_GUARD_MODE=${STRUCTURAL_GRADIENT_GUARD_MODE:-project}
export STRUCTURAL_GRADIENT_MAX_NORM_RATIO=1.0
export FRONTIER_GRADIENT_GUARD_ENABLE=0

# Same V6 moving-boundary evidence requirements; no new tunable schedule.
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

# Preserve the V6 historical-success guard as part of the primary gradient.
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

# Execution-only H800 memory controls. The extra structural pass is sequential
# and the one exact FSDP gradient snapshot is held on CPU.
export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40

export SEED=${SEED:-2026}
export VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet}
export EVAL_EPISODES=${EVAL_EPISODES:-613}
export EVAL_CHUNKS=${EVAL_CHUNKS:-16}
export EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}

export SAVE_FREQ=${SAVE_FREQ:-50}
# The controller keeps best+current after evaluation. Three is the minimum
# safe transient limit while the next current checkpoint is being written.
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-3}
export MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-3}
export FULL_TRAINING_STEPS=${FULL_TRAINING_STEPS:-350}
export CONTROLLER_FINAL_STEP=${CONTROLLER_FINAL_STEP:-350}

# Explicit physical allocation authorized by the user.
export TRAIN_SERVER_GPUS=${TRAIN_SERVER_GPUS:-1,2}
export TRAINER_GPUS=${TRAINER_GPUS:-3,4}
export EVAL_HABITAT_GPUS=${EVAL_HABITAT_GPUS:-1,2}
export EVAL_VLLM_GPUS=${EVAL_VLLM_GPUS:-3,4}
export EXPECTED_TRAINER_GPUS=${EXPECTED_TRAINER_GPUS:-3,4}

export RUN_TAG=${RUN_TAG:-20260826_task_primary_lifecycle_v11}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_task_primary_lifecycle_v11_sft_seed${SEED}_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_task_primary_lifecycle_v11}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
