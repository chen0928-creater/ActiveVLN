#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to exactly four authorized physical GPU IDs}"
IFS=',' read -r -a V16_PHYSICAL_GPUS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#V16_PHYSICAL_GPUS[@]} != 4 )); then
  echo "V16 requires exactly four authorized physical GPUs; got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi
declare -A V16_SEEN_GPUS=()
for gpu_id in "${V16_PHYSICAL_GPUS[@]}"; do
  if [[ ! "${gpu_id}" =~ ^[0-9]+$ ]] || [[ -n "${V16_SEEN_GPUS[${gpu_id}]:-}" ]]; then
    echo "V16 requires four distinct numeric physical GPU IDs; got ${CUDA_VISIBLE_DEVICES}" >&2
    exit 2
  fi
  V16_SEEN_GPUS["${gpu_id}"]=1
done

# Unified capability-flow model:
#   sampling side  : residual P(R)*(1-P(T|R)), UCB fixed-G4 leases,
#                    then LCB deployment against displaced Uniform;
#   optimization   : current-G4 task advantage projected onto risk-set T.
# The legacy V9/V15 structural objective, completion fixed slot, PAC/Route-CVaR
# actor loss, and every gradient-projection path are deliberately disabled.
export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export MOVING_MARGINAL_GATE=1
export MOVING_RESIDUAL_FLOW_GATE=1
export MOVING_OPTIMISTIC_LEASE=1
export MOVING_STRUCTURAL_SIGNAL=0
export MOVING_CHALLENGER_GATE=0
# Residual history proposes where to explore, but an arm may renew/deploy only
# from original task-GRPO energy.  Flow cannot vote for more of its own data.
export MOVING_TASK_PRIMARY_SIGNAL=1
export DUAL_STATE_COMPLETION_ENABLE=0

export RISK_SET_FLOW_ENABLE=1
export RISK_SET_FLOW_ALLOW_BOOTSTRAP_ON_MISSING_STATE=0
export RISK_SET_FLOW_GAMMA=0.95
# The first 20 updates remain exact task-only GRPO.  Flow evidence is still
# collected, so step21 can start from an informed residual model.
export RISK_SET_FLOW_WARMUP_STEPS=20
export STRUCTURAL_INDEPENDENT_TERMINAL_EDGES=1
export STRUCTURAL_MILESTONE_ENABLE=0
export STRUCTURAL_ADAPTIVE_PHASE_ENABLE=0
export STRUCTURAL_LIFECYCLE_ENABLE=0
export STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE=0
export STRUCTURAL_TERMINAL_BRIDGE_ENABLE=0
export STRUCTURAL_GRADIENT_GUARD_ENABLE=0
export FRONTIER_GRADIENT_GUARD_ENABLE=0
export PAC_ANCHOR_ENABLE=0
export RBS_TRAINING_ENABLE=0

# Reuse the already audited evidence/cost requirements.  UCB receives a
# one-window exploration lease without a new score threshold; conservative
# LCB evidence controls persistent deployment.
export CONSTRAINED_MIN_GROUPS=8
export CONSTRAINED_MIN_MIXED_GROUPS=2
export LENGTH_FRONTIER_WARMUP_STEPS_OVERRIDE=20
export PROGRESSIVE_COOLDOWN_STEPS=10
export PROGRESSIVE_PROBE_RATIO=0.75
export PROGRESSIVE_PROBE_PROBABILITY=0.70

# Execution-only memory settings already used by the successful V15/V9 path.
export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40

export SEED=${SEED:-2026}
export VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet}
export EVAL_EPISODES=${EVAL_EPISODES:-613}
export EVAL_CHUNKS=${EVAL_CHUNKS:-16}
export EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}
export FULL_TRAINING_STEPS=${FULL_TRAINING_STEPS:-350}
export CONTROLLER_FINAL_STEP=${CONTROLLER_FINAL_STEP:-350}
export SAVE_FREQ=${SAVE_FREQ:-50}
# A stage can temporarily contain the protected best checkpoint, the resume
# checkpoint, and the newly written checkpoint before official evaluation.
# Keeping three prevents the trainer's internal rotation from deleting the
# protected best prematurely; the controller prunes back to best+resume after
# every evaluation and to best-only after the final evaluation.
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-3}
export MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-3}

export TRAIN_SERVER_GPUS=${TRAIN_SERVER_GPUS:-${V16_PHYSICAL_GPUS[0]},${V16_PHYSICAL_GPUS[1]}}
export TRAINER_GPUS=${TRAINER_GPUS:-${V16_PHYSICAL_GPUS[2]},${V16_PHYSICAL_GPUS[3]}}
export EVAL_HABITAT_GPUS=${EVAL_HABITAT_GPUS:-${TRAIN_SERVER_GPUS}}
export EVAL_VLLM_GPUS=${EVAL_VLLM_GPUS:-${TRAINER_GPUS}}
export EXPECTED_TRAINER_GPUS=${EXPECTED_TRAINER_GPUS:-${TRAINER_GPUS}}

export RUN_TAG=${RUN_TAG:-20260902_residual_flow_v16_fast_acquisition}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_residual_flow_v16_sft_seed${SEED}_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_residual_flow_v16_fast_acquisition}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
