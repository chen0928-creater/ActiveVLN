#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=0,1,2,3}"
[[ "${CUDA_VISIBLE_DEVICES}" == "0,1,2,3" ]] || { echo "This experiment is authorized on 0,1,2,3 only" >&2; exit 2; }
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
export ACTOR_RESUME_LR=2e-7
export CONTINUOUS_STAGE_MODE=1
export SAVE_FREQ=50
export CHECKPOINT_SAVE_STEPS='[400]'
export OFFICIAL_EVAL_STEPS='400'
export MAX_ACTOR_CKPT_TO_KEEP=3
export MAX_CRITIC_CKPT_TO_KEEP=3
export KEEP_ALL_RUN_CHECKPOINTS=1
export RUN_TAG=20260915_v15_low_lr_2e7_350to400
export EXPERIMENT_NAME=activevln_v15_low_lr_2e7_seed2026_350to400_20260915
export LOG_ROOT=/userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15
export RUN_DIR=${LOG_ROOT}/${EXPERIMENT_NAME}
export TRAIN_SERVER_PORT=5012
export EVAL_VLLM_PORT=8012
export TMP_ROOT=/userdata/chenkq/t/v15lr
export TRAIN_SERVER_RAY_TMP=/userdata/chenkq/ray/v15lrs
export TRAIN_RAY_TMP=/userdata/chenkq/ray/v15lrt
export SMOKE_RAY_TMP=/userdata/chenkq/ray/v15lrm
export EVAL_RAY_TMP=/userdata/chenkq/ray/v15lre
if [[ -e "${RUN_DIR}/controller_state.txt" ]]; then
  echo "Experiment already attempted; inspect state before explicitly resuming: ${RUN_DIR}" >&2
  exit 2
fi
exec bash scripts/run_activevln_completion_aligned_v15_from350_400_controller.sh
