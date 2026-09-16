#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
RUN=/userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1
RESUME=${RUN}/checkpoints/global_step_150
LOCK_FILE=${RUN}/resume_step150_to350.lock

POLL_SECONDS=${POLL_SECONDS:-2}
IDLE_CONFIRMATIONS=${IDLE_CONFIRMATIONS:-3}
MAX_IDLE_MEMORY_MIB=${MAX_IDLE_MEMORY_MIB:-128}
CHECK_ONLY=${CHECK_ONLY:-0}

cd "${ROOT}"

: "${CUDA_VISIBLE_DEVICES:?Explicitly authorize GPUs 0,1,2,3}"
[[ "${CUDA_VISIBLE_DEVICES}" == "0,1,2,3" ]] || {
  echo "This continuation is authorized only on GPUs 0,1,2,3." >&2
  exit 2
}

for value in "${POLL_SECONDS}" "${IDLE_CONFIRMATIONS}" "${MAX_IDLE_MEMORY_MIB}"; do
  [[ "${value}" =~ ^[1-9][0-9]*$ ]] || {
    echo "Polling and idle-confirmation settings must be positive integers." >&2
    exit 2
  }
done
[[ "${CHECK_ONLY}" == "0" || "${CHECK_ONLY}" == "1" ]] || {
  echo "CHECK_ONLY must be 0 or 1." >&2
  exit 2
}

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "Another step150-to350 watcher already holds ${LOCK_FILE}." >&2
  exit 3
fi

required_checkpoint_files=(
  actor/model_world_size_2_rank_0.pt
  actor/model_world_size_2_rank_1.pt
  actor/optim_world_size_2_rank_0.pt
  actor/optim_world_size_2_rank_1.pt
  actor/extra_state_world_size_2_rank_0.pt
  actor/extra_state_world_size_2_rank_1.pt
  actor/huggingface/config.json
  actor/huggingface/model.safetensors.index.json
  data.pt
  length_frontier.pt
  residual_credit_stats.pt
  method_state/amr_rank0.pt
  method_state/amr_rank1.pt
)
for relative_path in "${required_checkpoint_files[@]}"; do
  [[ -s "${RESUME}/${relative_path}" ]] || {
    echo "Incomplete step150 continuation state: ${RESUME}/${relative_path}" >&2
    exit 1
  }
done

mapfile -t hf_shards < <(
  find "${RESUME}/actor/huggingface" -maxdepth 1 -type f \
    -name 'model-*-of-*.safetensors' -size +0c -print | sort
)
(( ${#hf_shards[@]} == 4 )) || {
  echo "Expected four non-empty Hugging Face shards in ${RESUME}/actor/huggingface; found ${#hf_shards[@]}." >&2
  exit 1
}

newer_checkpoint_exists() {
  local checkpoint name step
  while IFS= read -r checkpoint; do
    name=${checkpoint##*/}
    step=${name#global_step_}
    if [[ "${step}" =~ ^[0-9]+$ ]] && (( step > 150 )); then
      echo "${checkpoint}"
      return 0
    fi
  done < <(find "${RUN}/checkpoints" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' -print)
  return 1
}

gpus_are_idle() {
  local gpu memory gpu_state compute_pids
  local seen=0
  gpu_state=$(
    nvidia-smi -i 0,1,2,3 \
      --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null
  ) || return 1
  while IFS=',' read -r gpu memory; do
    gpu=${gpu//[[:space:]]/}
    memory=${memory//[[:space:]]/}
    [[ "${gpu}" =~ ^[0123]$ ]] || continue
    [[ "${memory}" =~ ^[0-9]+$ ]] || return 1
    ((seen += 1))
    (( memory <= MAX_IDLE_MEMORY_MIB )) || return 1
  done <<< "${gpu_state}"
  (( seen == 4 )) || return 1

  compute_pids=$(
    nvidia-smi -i 0,1,2,3 \
      --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null
  ) || return 1
  [[ -z "${compute_pids}" ]]
}

if newer_checkpoint=$(newer_checkpoint_exists); then
  echo "Refusing stale step150 resume because a newer checkpoint exists: ${newer_checkpoint}" >&2
  exit 4
fi

if [[ "${CHECK_ONLY}" == "1" ]]; then
  if gpus_are_idle; then
    echo "CHECK_ONLY: step150 is complete and GPUs 0-3 are currently idle."
  else
    echo "CHECK_ONLY: step150 is complete; GPUs 0-3 are currently occupied."
  fi
  exit 0
fi

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Validated complete step150 state: ${RESUME}"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Waiting for GPUs 0,1,2,3; no running process will be stopped."

while true; do
  idle_count=0
  last_report=0
  while (( idle_count < IDLE_CONFIRMATIONS )); do
    if newer_checkpoint=$(newer_checkpoint_exists); then
      echo "A newer checkpoint appeared while waiting; refusing stale resume: ${newer_checkpoint}" >&2
      exit 4
    fi

    if gpus_are_idle; then
      ((idle_count += 1))
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPUs 0-3 idle confirmation ${idle_count}/${IDLE_CONFIRMATIONS}."
    else
      idle_count=0
      now=$(date +%s)
      if (( now - last_report >= 60 )); then
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPUs 0-3 occupied; waiting without interference."
        last_report=${now}
      fi
    fi
    (( idle_count >= IDLE_CONFIRMATIONS )) || sleep "${POLL_SECONDS}"
  done

  # Close the small launch race as far as possible without touching other
  # users' processes. If another job takes a card, resume waiting.
  if gpus_are_idle; then
    break
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) A GPU became occupied before launch; resuming the watcher."
done

source_snapshot=${RUN}/source_snapshot_resume150_continuous_then_eval_$(date -u +%Y%m%dT%H%M%SZ)
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPUs 0-3 are free; launching the original RCR history-cap continuation from step150 to step350."
echo "source_snapshot=${source_snapshot}"

exec env \
  CUDA_VISIBLE_DEVICES=0,1,2,3 \
  CONTINUOUS_STAGE_MODE=1 \
  GPU_PHASE_BRIDGE_MODE=1 \
  CONTROLLER_TRAIN_ONLY_MODE=1 \
  CONTROLLER_RESUME_UNEVALUATED_STEP=1 \
  CONTROLLER_RESUME_FROM_PATH="${RESUME}" \
  CHECKPOINT_SAVE_STEPS='[150,250,350]' \
  OFFICIAL_EVAL_STEPS='150 250 350' \
  BEST_MIN_STEP=0 \
  SOURCE_SNAPSHOT_DIR="${source_snapshot}" \
  MAX_ACTOR_CKPT_TO_KEEP=8 \
  MAX_CRITIC_CKPT_TO_KEEP=8 \
  bash scripts/run_activevln_residual_credit_history_350_controller.sh
