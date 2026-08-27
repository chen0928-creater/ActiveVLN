#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
LOG_ROOT=/userdata/chenkq/rae_vln/logs/activevln_causal_consolidation_v8
SMOKE_NAME=causal_consolidation_v8_auto_final_from350_step351_smoke_20260820
SMOKE_RUN=${LOG_ROOT}/${SMOKE_NAME}
SMOKE_CHECKPOINT=${SMOKE_RUN}/checkpoints/global_step_351

mkdir -p "${LOG_ROOT}"
cd "${ROOT}"

gpu_0123_idle() {
  nvidia-smi \
    --query-gpu=index,utilization.gpu,memory.used \
    --format=csv,noheader,nounits \
  | awk -F, '
      ($1 + 0) < 4 {
        count += 1
        if (($2 + 0) > 5 || ($3 + 0) > 512) busy = 1
      }
      END { exit !(count == 4 && busy == 0) }
    '
}

stable=0
while (( stable < 3 )); do
  if gpu_0123_idle; then
    stable=$((stable + 1))
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPU0123 idle check ${stable}/3"
  else
    stable=0
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPU0123 still occupied; waiting without allocation"
    nvidia-smi \
      --query-gpu=index,power.draw,utilization.gpu,memory.used \
      --format=csv,noheader,nounits \
    | awk 'NR <= 4 { print }'
  fi
  if (( stable < 3 )); then
    sleep 30
  fi
done

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) starting final V8 causal smoke on GPU0123"
CUDA_VISIBLE_DEVICES=0,1,2,3 \
TARGET_STEP=351 \
EXPERIMENT_NAME="${SMOKE_NAME}" \
RUN_DIR="${SMOKE_RUN}" \
bash scripts/run_activevln_causal_consolidation_v8_smoke.sh

if [[ ! -f "${SMOKE_CHECKPOINT}/data.pt" ]]; then
  echo "Final smoke passed without the expected recoverable checkpoint: ${SMOKE_CHECKPOINT}" >&2
  exit 1
fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) final smoke passed; removing exact temporary checkpoint"
du -sh "${SMOKE_CHECKPOINT}"
rm -r "${SMOKE_CHECKPOINT}"

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) starting protected step350->400 official613 run on GPU0123"
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash scripts/run_activevln_causal_consolidation_v8_400_controller.sh
