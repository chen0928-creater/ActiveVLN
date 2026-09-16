#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
RUN=/userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1
RESUME=${RUN}/checkpoints/global_step_50
cd "${ROOT}"

: "${CUDA_VISIBLE_DEVICES:?Explicitly authorize GPUs 0,1,2,3}"
[[ "${CUDA_VISIBLE_DEVICES}" == "0,1,2,3" ]] || {
  echo "This staged continuation is authorized only on GPUs 0,1,2,3." >&2
  exit 2
}

for path in \
  "${RESUME}/actor/model_world_size_2_rank_0.pt" \
  "${RESUME}/actor/model_world_size_2_rank_1.pt" \
  "${RESUME}/actor/optim_world_size_2_rank_0.pt" \
  "${RESUME}/actor/optim_world_size_2_rank_1.pt" \
  "${RESUME}/actor/extra_state_world_size_2_rank_0.pt" \
  "${RESUME}/actor/extra_state_world_size_2_rank_1.pt" \
  "${RESUME}/actor/huggingface/config.json" \
  "${RESUME}/data.pt" \
  "${RESUME}/length_frontier.pt" \
  "${RESUME}/residual_credit_stats.pt" \
  "${RESUME}/method_state/amr_rank0.pt" \
  "${RESUME}/method_state/amr_rank1.pt"; do
  [[ -s "${path}" ]] || {
    echo "Incomplete step50 continuation state: ${path}" >&2
    exit 1
  }
done

# Admission is read-only: never stop or signal an existing process. Once all
# four authorized devices are free, the controller trains step50 to step100,
# atomically checkpoints all method state, then runs fixed official-613 eval.
deadline=$(( $(date +%s) + 259200 ))
while true; do
  busy=0
  while IFS=',' read -r gpu memory; do
    gpu=${gpu// /}; memory=${memory// /}
    if [[ "${gpu}" =~ ^[0123]$ ]] && (( memory > 512 )); then
      busy=1
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  if [[ -n "$(nvidia-smi -i 0,1,2,3 --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
    busy=1
  fi
  if (( busy == 0 )); then
    break
  fi
  if (( $(date +%s) >= deadline )); then
    echo "Timed out after 72 hours waiting for GPUs 0,1,2,3; no process was changed." >&2
    exit 1
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPUs 0-3 occupied; waiting without interference."
  sleep 30
done

exec env \
  CUDA_VISIBLE_DEVICES=0,1,2,3 \
  CONTINUOUS_STAGE_MODE=0 \
  GPU_PHASE_BRIDGE_MODE=1 \
  CONTROLLER_RESUME_FROM_PATH="${RESUME}" \
  SOURCE_SNAPSHOT_DIR="${RUN}/source_snapshot_resume50_staged_bridge_20260909" \
  MAX_ACTOR_CKPT_TO_KEEP=3 \
  MAX_CRITIC_CKPT_TO_KEEP=3 \
  bash scripts/run_activevln_residual_credit_history_350_controller.sh
