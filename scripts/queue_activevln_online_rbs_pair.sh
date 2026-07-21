#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=2,3}"
if [[ "${CUDA_VISIBLE_DEVICES}" != "2,3" ]]; then
  echo "This queue requires CUDA_VISIBLE_DEVICES=2,3; Habitat uses 0,1"
  exit 2
fi
WAIT_FOR_PIDS=${WAIT_FOR_PIDS:-}
RUN_TAG=${RUN_TAG:-20260721_buffer_v1}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350}
SMOKE_RUN_TAG=${SMOKE_RUN_TAG:-${RUN_TAG}_smoke}
TRAIN_STEPS=${TRAIN_STEPS:-350}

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
RBS_NEAR_BEST_TOLERANCE_M=1.0 \
RBS_TARGET_FRACTION=1.0 \
bash scripts/run_activevln_online_rbs_grpo.sh rbs

if ! rg -q 'mined_groups=[1-9][0-9]*/' "${SMOKE_DIR}/train.log"; then
  echo "Smoke run did not exercise an online RBS replay; refusing full launch."
  exit 1
fi
if ! rg -q 'scheduled=[1-9][0-9]*' "${SMOKE_DIR}/train.log"; then
  echo "Smoke run mined but did not schedule an online RBS replay; refusing full launch."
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

# Give the smoke Ray workers time to release GPUs 2 and 3 before the full run.
# The Habitat service remains isolated on physical GPUs 0 and 1.
sleep 15
nvidia-smi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
TRAIN_STEPS="${TRAIN_STEPS}" \
RUN_TAG="${RUN_TAG}" \
bash scripts/run_activevln_online_rbs_grpo.sh rbs
