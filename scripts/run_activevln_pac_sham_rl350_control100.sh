#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SEED=${SEED:-2026}
RUN_TAG=${RUN_TAG:-20260801_pac_sham_control_v1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_pac_sham_rl350_seed${SEED}_100step_official613_${RUN_TAG}}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_pac_key_controls}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
FULL_PAC_EVAL_ROOT=/userdata/chenkq/rae_vln/eval_results/activevln_pac_rl350_seed2026_100step_official613_20260801_pac_v1_layoutfix1
FULL_PAC_RUN=/userdata/chenkq/rae_vln/logs/activevln_pac_rl350_intervention100/activevln_pac_rl350_seed2026_100step_official613_20260801_pac_v1_layoutfix1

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

export CONTROL_VARIANT=pac_sham
export TRAIN_STAGE_SCRIPT=scripts/run_activevln_counterfactual_rbs_grpo.sh
export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=pac_v1
export DUAL_STATE_COMPLETION_ENABLE=1
export AMR_FRESH_AGE_MIN=2
export COMPLETION_FRESH_AGE_MIN=1
export COMPLETION_FRESH_AGE_MAX=3

# Equal-forward sham: anchor collection, selection, causal forward and logging
# remain enabled, but the constraint gradient is identically zero.
export PAC_ANCHOR_CAPACITY=16
export PAC_ANCHOR_MARGIN_NATS=0.02
export PAC_ANCHOR_DUAL_INIT=0.0
export PAC_ANCHOR_DUAL_LR=0.0
export PAC_ANCHOR_DUAL_MAX=0.0
export PAC_ANCHOR_TARGET_VIOLATION=0.005
export PAC_ANCHOR_WARMUP_STEPS=2
export PAC_REQUIRE_NONZERO_LAMBDA=0

# The queue only invokes this wrapper after the full-PAC controller succeeds.
# Reuse its already-proven GPU path and deterministic untouched step0 eval.
export SKIP_SMOKE=1
export SKIP_SMOKE_PROOF=${FULL_PAC_RUN}/controller_exit_status.txt
export STEP0_EVAL_SOURCE=${FULL_PAC_EVAL_ROOT}/step0
export SEED RUN_TAG EXPERIMENT_NAME LOG_ROOT RUN_DIR
export C_RBS_EVAL_ROOT=${EVAL_ROOT}

cd "${ROOT}"
if [[ -e "${RUN_DIR}" || -e "${EVAL_ROOT}" ]]; then
  echo "Refusing to overwrite PAC-sham control output." >&2
  exit 1
fi
for path in \
  "${MODEL_PATH}/config.json" \
  "${TRAIN_PARQUET}" \
  "${VAL_PARQUET}" \
  "${STEP0_EVAL_SOURCE}/metrics.json" \
  "${FULL_PAC_EVAL_ROOT}/eval_episode_ids.json" \
  "${SKIP_SMOKE_PROOF}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing frozen PAC-sham input: ${path}" >&2
    exit 1
  fi
done

exec bash scripts/run_activevln_rl350_control_controller.sh
