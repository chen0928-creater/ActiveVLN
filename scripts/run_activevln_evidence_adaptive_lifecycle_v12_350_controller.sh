#!/usr/bin/env bash
set -euo pipefail

# V12 preserves V11's moving Frontier, lifecycle K gate, structural milestones,
# replay masking, and historical Route-CVaR path. The only algorithmic change
# is task-evidence-adaptive arbitration of the separately computed structural
# gradient. There is no step delay or hand-selected early/late switch.
export STRUCTURAL_GRADIENT_GUARD_MODE=evidence_adaptive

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

# Explicit physical allocation authorized for this experiment.
export TRAIN_SERVER_GPUS=${TRAIN_SERVER_GPUS:-1,2}
export TRAINER_GPUS=${TRAINER_GPUS:-3,4}
export EVAL_HABITAT_GPUS=${EVAL_HABITAT_GPUS:-1,2}
export EVAL_VLLM_GPUS=${EVAL_VLLM_GPUS:-3,4}
export EXPECTED_TRAINER_GPUS=${EXPECTED_TRAINER_GPUS:-3,4}

export RUN_TAG=${RUN_TAG:-20260826_evidence_adaptive_lifecycle_v12}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_evidence_adaptive_lifecycle_v12_sft_seed${SEED}_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_evidence_adaptive_lifecycle_v12}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_task_primary_lifecycle_v11_350_controller.sh
