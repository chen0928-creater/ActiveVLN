#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SEED=${SEED:-2026}
RUN_TAG=${RUN_TAG:-20260801_vanilla_control_v1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_vanilla_rl350_seed${SEED}_100step_official613_${RUN_TAG}}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_pac_key_controls}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
FULL_PAC_EVAL_ROOT=/userdata/chenkq/rae_vln/eval_results/activevln_pac_rl350_seed2026_100step_official613_20260801_pac_v1_layoutfix1

export MODEL_PATH=/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000
export TRAIN_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet
export EPISODE_IDS=${EVAL_ROOT}/eval_episode_ids.json
export FULL_TRAINING_STEPS=100
export CONTROLLER_FINAL_STEP=100
export EVAL_EPISODES=613
export EVAL_CHUNKS=16
export EVAL_MAX_ATTEMPTS=3
export CONTINUOUS_STAGE_MODE=1

export CONTROL_VARIANT=vanilla
export TRAIN_STAGE_SCRIPT=scripts/run_activevln_rl350_vanilla_stage.sh
export DUAL_FRONTIER_ENABLE=0
export LENGTH_FRONTIER_MODE=global_v1
export DUAL_STATE_COMPLETION_ENABLE=0
export PAC_REQUIRE_NONZERO_LAMBDA=1

# Vanilla has a distinct rollout path, so retain its cheap one-step smoke.
# The untouched deterministic step0 model/evaluation is shared exactly.
export SKIP_SMOKE=0
export STEP0_EVAL_SOURCE=${FULL_PAC_EVAL_ROOT}/step0
export SEED RUN_TAG EXPERIMENT_NAME LOG_ROOT RUN_DIR
export C_RBS_EVAL_ROOT=${EVAL_ROOT}

cd "${ROOT}"
if [[ -e "${RUN_DIR}" || -e "${EVAL_ROOT}" ]]; then
  echo "Refusing to overwrite vanilla control output." >&2
  exit 1
fi
for path in \
  "${MODEL_PATH}/config.json" \
  "${TRAIN_PARQUET}" \
  "${VAL_PARQUET}" \
  "${STEP0_EVAL_SOURCE}/metrics.json" \
  "${FULL_PAC_EVAL_ROOT}/eval_episode_ids.json"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing frozen vanilla-control input: ${path}" >&2
    exit 1
  fi
done

exec bash scripts/run_activevln_rl350_control_controller.sh
