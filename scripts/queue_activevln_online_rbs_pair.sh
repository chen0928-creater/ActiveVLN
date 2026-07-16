#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=2,3}"
WAIT_FOR_PIDS=${WAIT_FOR_PIDS:-}
RUN_TAG=${RUN_TAG:-20260716_v1}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo100}
SMOKE_RUN_TAG=${SMOKE_RUN_TAG:-${RUN_TAG}_smoke}
RUN_PAIRED_BASELINE=${RUN_PAIRED_BASELINE:-true}

for pid in ${WAIT_FOR_PIDS//,/ }; do
  if [[ ! "${pid}" =~ ^[0-9]+$ ]]; then
    echo "Invalid WAIT_FOR_PIDS entry: ${pid}"
    exit 2
  fi
  while kill -0 "${pid}" 2>/dev/null; do
    echo "Waiting for existing user process ${pid} to finish..."
    sleep 30
  done
done

# Let Ray workers from the previous run terminate before checking GPU memory.
sleep 15
nvidia-smi

SMOKE_EXPERIMENT=activevln_online_rbs_sft_seed2026_step1_unseen500_${SMOKE_RUN_TAG}
SMOKE_DIR=${LOG_ROOT}/${SMOKE_EXPERIMENT}
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
TRAIN_STEPS=1 \
SAVE_FREQ=-1 \
TEST_FREQ=-1 \
RUN_TAG="${SMOKE_RUN_TAG}" \
EXPERIMENT_NAME="${SMOKE_EXPERIMENT}" \
RBS_MIN_PROGRESS_M=0.0 \
RBS_MIN_REGRESSION_M=0.0 \
RBS_MIN_STEPS_AFTER_BEST=0 \
RBS_MAX_BEST_DISTANCE=100.0 \
bash scripts/run_activevln_online_rbs_grpo.sh rbs

if ! rg -q 'eligible_groups=[1-9][0-9]*/' "${SMOKE_DIR}/train.log"; then
  echo "Smoke run did not exercise an online RBS replay; refusing full launch."
  exit 1
fi
if ! rg -q '"strategy": "online_rbs"' "${SMOKE_DIR}/checkpoints/rollout.jsonl"; then
  echo "Smoke rollout lacks online_rbs branch metadata; refusing full launch."
  exit 1
fi
if rg -q 'Traceback|Dynamic replay prefix entered|physical mismatch|model context mismatch' "${SMOKE_DIR}/train.log"; then
  echo "Smoke log contains an RBS safety failure; refusing full launch."
  exit 1
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
RUN_TAG="${RUN_TAG}" \
bash scripts/run_activevln_online_rbs_grpo.sh rbs

if [[ "${RUN_PAIRED_BASELINE}" == "true" ]]; then
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  RUN_TAG="${RUN_TAG}" \
  bash scripts/run_activevln_online_rbs_grpo.sh baseline
fi
