#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SEED=${SEED:-2026}
RUN_TAG=${RUN_TAG:-20260801_pac_v1_layoutfix1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_pac_rl350_seed${SEED}_100step_official613_${RUN_TAG}}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_pac_rl350_intervention100}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

export MODEL_PATH=/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000
export TRAIN_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet
export EPISODE_IDS=${EVAL_ROOT}/eval_episode_ids.json
export FULL_TRAINING_STEPS=100
export CONTROLLER_FINAL_STEP=100
export EVAL_EPISODES=613
export EVAL_CHUNKS=16
export EVAL_MAX_ATTEMPTS=3
# Save step50 and step100 during one uninterrupted formal trainer process.
# Evaluation happens afterwards, so the midpoint never resets vLLM RNG state.
export CONTINUOUS_STAGE_MODE=1

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=pac_v1
export DUAL_STATE_COMPLETION_ENABLE=1
export AMR_FRESH_AGE_MIN=2
export COMPLETION_FRESH_AGE_MIN=1
export COMPLETION_FRESH_AGE_MAX=3

# Frozen PAC-v1 intervention parameters.  Changes require a new run tag.
export PAC_ANCHOR_CAPACITY=16
export PAC_ANCHOR_MARGIN_NATS=0.02
export PAC_ANCHOR_DUAL_INIT=0.05
export PAC_ANCHOR_DUAL_LR=0.02
export PAC_ANCHOR_DUAL_MAX=0.50
export PAC_ANCHOR_TARGET_VIOLATION=0.005
export PAC_ANCHOR_WARMUP_STEPS=2

export SEED RUN_TAG EXPERIMENT_NAME LOG_ROOT RUN_DIR
export C_RBS_EVAL_ROOT=${EVAL_ROOT}

cd "${ROOT}"
if [[ -e "${RUN_DIR}" || -e "${EVAL_ROOT}" ]]; then
  if [[ "${RECOVER_FAILED_SMOKE:-0}" == "1" ]] \
    && [[ -f "${RUN_DIR}/controller_exit_status.txt" ]] \
    && [[ "$(tr -d '[:space:]' < "${RUN_DIR}/controller_exit_status.txt")" != "0" ]] \
    && ! find "${RUN_DIR}/checkpoints" -mindepth 1 -maxdepth 1 -type d \
      -name 'global_step_*' -print -quit 2>/dev/null | grep -q . \
    && [[ ! -e "${EVAL_ROOT}/step50/metrics.json" ]]; then
    echo "Recovering an exact post-smoke controller failure without overwriting formal artifacts."
  else
    echo "Refusing to overwrite a PAC intervention run." >&2
    echo "RUN_DIR=${RUN_DIR}" >&2
    echo "EVAL_ROOT=${EVAL_ROOT}" >&2
    exit 1
  fi
fi
for path in \
  "${MODEL_PATH}/config.json" \
  "${TRAIN_PARQUET}" \
  "${VAL_PARQUET}" \
  /userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.manifest.json; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing frozen PAC input: ${path}" >&2
    exit 1
  fi
done

exec bash scripts/run_activevln_counterfactual_rbs350_controller.sh
