#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
POLL_SECONDS=${POLL_SECONDS:-30}
REQUIRED_FREE_CHECKS=${REQUIRED_FREE_CHECKS:-2}
MAX_USED_MIB=${MAX_USED_MIB:-256}
MAX_UTIL_PERCENT=${MAX_UTIL_PERCENT:-5}

gpu_set_is_free() {
  local expected=0
  local index used util
  while IFS=',' read -r index used util; do
    index=${index//[[:space:]]/}
    used=${used//[[:space:]]/}
    util=${util//[[:space:]]/}
    if (( index < 0 || index > 3 )); then
      continue
    fi
    if (( index != expected || used > MAX_USED_MIB || util > MAX_UTIL_PERCENT )); then
      return 1
    fi
    expected=$((expected + 1))
  done < <(
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
      --format=csv,noheader,nounits
  )
  (( expected == 4 ))
}

cd "${ROOT}"
echo "queue_started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "waiting_for_physical_gpus=0,1,2,3"
echo "free_gate=used_mib<=${MAX_USED_MIB},util_percent<=${MAX_UTIL_PERCENT},consecutive_checks=${REQUIRED_FREE_CHECKS}"

free_checks=0
while (( free_checks < REQUIRED_FREE_CHECKS )); do
  if gpu_set_is_free; then
    free_checks=$((free_checks + 1))
    echo "gpu_free_check=${free_checks}/${REQUIRED_FREE_CHECKS} utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  else
    if (( free_checks > 0 )); then
      echo "gpu_free_streak_reset utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    fi
    free_checks=0
  fi
  if (( free_checks < REQUIRED_FREE_CHECKS )); then
    sleep "${POLL_SECONDS}"
  fi
done

echo "launching_v15_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
nvidia-smi
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  exec bash scripts/run_activevln_completion_aligned_v15_official_rl350_50step.sh
