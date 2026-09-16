#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
RUN=/userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1
CHECKPOINT=${RUN}/checkpoints/global_step_100
STATE=${RUN}/controller_state.txt
OLD_SESSION=activevln_rcr_history_staged_bridge
NEW_SESSION=activevln_rcr_history_continuous_350
NEW_LOG=${RUN}/train100_to350_then_eval100_150_250_350.log

cd "${ROOT}"

checkpoint_complete() {
  local path
  for path in \
    "${CHECKPOINT}/actor/model_world_size_2_rank_0.pt" \
    "${CHECKPOINT}/actor/model_world_size_2_rank_1.pt" \
    "${CHECKPOINT}/actor/optim_world_size_2_rank_0.pt" \
    "${CHECKPOINT}/actor/optim_world_size_2_rank_1.pt" \
    "${CHECKPOINT}/actor/extra_state_world_size_2_rank_0.pt" \
    "${CHECKPOINT}/actor/extra_state_world_size_2_rank_1.pt" \
    "${CHECKPOINT}/actor/huggingface/config.json" \
    "${CHECKPOINT}/actor/huggingface/model.safetensors.index.json" \
    "${CHECKPOINT}/data.pt" \
    "${CHECKPOINT}/length_frontier.pt" \
    "${CHECKPOINT}/residual_credit_stats.pt" \
    "${CHECKPOINT}/method_state/amr_rank0.pt" \
    "${CHECKPOINT}/method_state/amr_rank1.pt"; do
    [[ -s "${path}" ]] || return 1
  done
  [[ "$(find "${CHECKPOINT}/actor/huggingface" -maxdepth 1 -type f -name 'model-*.safetensors' | wc -l)" -eq 4 ]]
}

at_handoff_boundary() {
  [[ -s "${STATE}" ]] \
    && rg -q '^phase=official_eval500$' "${STATE}" \
    && rg -q '^step=100$' "${STATE}"
}

find_owned_controller() {
  local pane_pid pid child args
  pane_pid=$(tmux display-message -p -t "${OLD_SESSION}:0.0" '#{pane_pid}') || return 1
  local -a queue=("${pane_pid}")
  while ((${#queue[@]})); do
    pid=${queue[0]}
    queue=("${queue[@]:1}")
    args=$(ps -p "${pid}" -o args= 2>/dev/null || true)
    if [[ "${args}" == "bash scripts/run_activevln_counterfactual_rbs350_controller.sh" ]]; then
      printf '%s\n' "${pid}"
      return 0
    fi
    while read -r child; do
      [[ -n "${child}" ]] && queue+=("${child}")
    done < <(pgrep -P "${pid}" 2>/dev/null || true)
  done
  return 1
}

echo "Waiting for complete step100 and the old controller's evaluation boundary."
until checkpoint_complete && at_handoff_boundary; do
  tmux has-session -t "${OLD_SESSION}" 2>/dev/null || {
    echo "Old session exited before the handoff boundary." >&2
    exit 1
  }
  sleep 10
done

controller_pid=$(find_owned_controller) || {
  echo "Could not identify the exact owned controller under ${OLD_SESSION}." >&2
  exit 1
}
echo "Gracefully stopping only the old staged controller:"
ps -o user,pid,ppid,pgid,stat,etime,args -p "${controller_pid}"
kill -TERM "${controller_pid}"
for _ in $(seq 1 180); do
  kill -0 "${controller_pid}" 2>/dev/null || break
  sleep 1
done
kill -0 "${controller_pid}" 2>/dev/null && {
  echo "Old controller did not clean up in 180 seconds; refusing forced termination." >&2
  exit 1
}
checkpoint_complete || { echo "step100 failed post-cleanup validation." >&2; exit 1; }

tmux has-session -t "${NEW_SESSION}" 2>/dev/null && {
  echo "Target session already exists: ${NEW_SESSION}" >&2
  exit 1
}
tmux new-session -d -s "${NEW_SESSION}" -c "${ROOT}" \
  "bash -o pipefail -c 'CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/resume_activevln_rcr_history_step100_to350_continuous_then_eval.sh 2>&1 | tee ${NEW_LOG}'"
echo "Started session=${NEW_SESSION} GPUs=0,1,2,3 log=${NEW_LOG}"
tmux list-panes -t "${NEW_SESSION}" -F 'pane_pid=#{pane_pid} command=#{pane_start_command}'
