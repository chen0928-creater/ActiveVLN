#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
RUN=/userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1
RESUME=${RUN}/checkpoints/global_step_50
cd "${ROOT}"

: "${CUDA_VISIBLE_DEVICES:?Explicitly authorize GPUs 0,1,2,3}"
[[ "${CUDA_VISIBLE_DEVICES}" == "0,1,2,3" ]] || {
  echo "This continuation is authorized only on GPUs 0,1,2,3." >&2
  exit 2
}

for path in \
  "${RESUME}/actor/model_world_size_2_rank_0.pt" \
  "${RESUME}/actor/model_world_size_2_rank_1.pt" \
  "${RESUME}/actor/optim_world_size_2_rank_0.pt" \
  "${RESUME}/actor/optim_world_size_2_rank_1.pt" \
  "${RESUME}/actor/extra_state_world_size_2_rank_0.pt" \
  "${RESUME}/actor/extra_state_world_size_2_rank_1.pt" \
  "${RESUME}/data.pt" \
  "${RESUME}/length_frontier.pt" \
  "${RESUME}/residual_credit_stats.pt" \
  "${RESUME}/method_state/amr_rank0.pt" \
  "${RESUME}/method_state/amr_rank1.pt"; do
  [[ -s "${path}" ]] || { echo "Incomplete step50 continuation state: ${path}" >&2; exit 1; }
done

# Wait without touching any existing process. Once admitted, one learner runs
# step50->350 and writes every 50-step full state; only then are checkpoints
# evaluated. This removes the repeated phase vacancy that stopped the old run.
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
  CONTINUOUS_STAGE_MODE=1 \
  CONTROLLER_RESUME_FROM_PATH="${RESUME}" \
  SOURCE_SNAPSHOT_DIR="${RUN}/source_snapshot_resume50_continuous_20260909" \
  MAX_ACTOR_CKPT_TO_KEEP=8 \
  MAX_CRITIC_CKPT_TO_KEEP=8 \
  bash scripts/run_activevln_residual_credit_history_350_controller.sh
