#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=0,1,2,3}"
if [[ "${CUDA_VISIBLE_DEVICES}" != "0,1,2,3" ]]; then
  echo "This V15 official-RL350 run is authorized only on physical GPUs 0,1,2,3; got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SEED=${SEED:-2026}
RUN_TAG=${RUN_TAG:-20260914_v15_official_rl350_freshopt_v1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_completion_aligned_v15_official_rl350_seed${SEED}_local50_official613_${RUN_TAG}}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
OFFICIAL_RL350=/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000
STEP0_SOURCE=/userdata/chenkq/rae_vln/eval_results/activevln_pac_rl350_seed2026_100step_official613_20260801_pac_v1_layoutfix1/step0

# Exact V15 switches used by the successful step300-to350 run.
export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export MOVING_MARGINAL_GATE=1
export DUAL_STATE_COMPLETION_ENABLE=0
export CONSTRAINED_MIN_GROUPS=8
export CONSTRAINED_MIN_MIXED_GROUPS=2
export LENGTH_FRONTIER_WARMUP_STEPS_OVERRIDE=20
export PROGRESSIVE_COOLDOWN_STEPS=10
export PROGRESSIVE_PROBE_RATIO=0.75
export PROGRESSIVE_PROBE_PROBABILITY=0.70

export STRUCTURAL_MILESTONE_ENABLE=1
export STRUCTURAL_ADAPTIVE_PHASE_ENABLE=0
export STRUCTURAL_LIFECYCLE_ENABLE=0
export STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE=1
export STRUCTURAL_TERMINAL_BRIDGE_ENABLE=1
export STRUCTURAL_MAX_RELATIVE_RMS=1.0
export STRUCTURAL_GRADIENT_GUARD_ENABLE=0
export FRONTIER_GRADIENT_GUARD_ENABLE=0
export MOVING_STRUCTURAL_SIGNAL=0
export MOVING_CHALLENGER_GATE=0
export MOVING_TASK_PRIMARY_SIGNAL=0
export MOVING_RESIDUAL_FLOW_GATE=0
export MOVING_OPTIMISTIC_LEASE=0
export RISK_SET_FLOW_ENABLE=0
export RESIDUAL_CREDIT_ENABLE=0
export RESIDUAL_CREDIT_HISTORY_CAP_ENABLE=0

# Preserve V15's diagnostic-only Route-CVaR path.
export PAC_PROTECTION_MODE=route_token_cvar
export PAC_ANCHOR_ENABLE=1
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
export PAC_ROUTE_GRADIENT_MODE=diagnostic
export PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP=0
export PAC_ROUTE_CVAR_FRACTION=0.50
export PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS=0.0
export PAC_ROUTE_MAX_CORRECTION_RATIO=1.0
export PAC_ROUTE_MAX_DUAL_UPDATE_RATIO=1.0

export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40
export RBS_TRAINING_ENABLE=1
export MODEL_PATH=${MODEL_PATH:-${OFFICIAL_RL350}}
export TRAIN_PARQUET=${TRAIN_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet}
export VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet}
export EPISODE_IDS=${EPISODE_IDS:-${EVAL_ROOT}/eval_episode_ids.json}
export FULL_TRAINING_STEPS=50
export CONTROLLER_FINAL_STEP=50
export EVAL_EPISODES=613
export EVAL_CHUNKS=16
export EVAL_MAX_ATTEMPTS=3
export CONTINUOUS_STAGE_MODE=1
export CONTROL_VARIANT=v15
export TRAIN_STAGE_SCRIPT=scripts/run_activevln_counterfactual_rbs_grpo.sh
export SKIP_SMOKE=0
export STEP0_EVAL_SOURCE=${STEP0_EVAL_SOURCE:-${STEP0_SOURCE}}
export KEEP_ALL_CHECKPOINTS=1
export SAVE_FREQ=50
export MAX_ACTOR_CKPT_TO_KEEP=2
export MAX_CRITIC_CKPT_TO_KEEP=2
export SEED RUN_TAG EXPERIMENT_NAME LOG_ROOT RUN_DIR
export C_RBS_EVAL_ROOT=${EVAL_ROOT}

cd "${ROOT}"
if [[ -e "${RUN_DIR}" || -e "${EVAL_ROOT}" ]]; then
  echo "Refusing to overwrite V15 official-RL350 output." >&2
  echo "run_dir=${RUN_DIR}" >&2
  echo "eval_root=${EVAL_ROOT}" >&2
  exit 1
fi
for path in \
  "${MODEL_PATH}/config.json" \
  "${TRAIN_PARQUET}" \
  "${VAL_PARQUET}" \
  "${STEP0_EVAL_SOURCE}/metrics.json" \
  "$(dirname "${STEP0_EVAL_SOURCE}")/eval_episode_ids.json"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing frozen V15 official-RL350 input: ${path}" >&2
    exit 1
  fi
done

exec bash scripts/run_activevln_rl350_control_controller.sh
