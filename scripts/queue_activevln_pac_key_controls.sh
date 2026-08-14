#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
CURRENT_SESSION=activevln_pac_rl350_100_fix2
CURRENT_RUN=/userdata/chenkq/rae_vln/logs/activevln_pac_rl350_intervention100/activevln_pac_rl350_seed2026_100step_official613_20260801_pac_v1_layoutfix1
CURRENT_EVAL=/userdata/chenkq/rae_vln/eval_results/activevln_pac_rl350_seed2026_100step_official613_20260801_pac_v1_layoutfix1
CONTROL_ROOT=/userdata/chenkq/rae_vln/logs/activevln_pac_key_controls
ANALYSIS_ROOT=${CONTROL_ROOT}/analysis
SHAM_RUN=${CONTROL_ROOT}/activevln_pac_sham_rl350_seed2026_100step_official613_20260801_pac_sham_control_v1
VANILLA_RUN=${CONTROL_ROOT}/activevln_vanilla_rl350_seed2026_100step_official613_20260801_vanilla_control_v1

cd "${ROOT}"
mkdir -p "${CONTROL_ROOT}"

wait_for_gpus_0_to_3() {
  local busy
  while true; do
    busy=$(nvidia-smi pmon -c 1 2>/dev/null | awk '
      $1 ~ /^[0-3]$/ && $2 ~ /^[0-9]+$/ {print $0}
    ')
    if [[ -z "${busy}" ]]; then
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPUs 0,1,2,3 are idle."
      return
    fi
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) waiting: authorized GPUs are occupied; no process will be stopped."
    echo "${busy}"
    sleep 60
  done
}

echo "Waiting for full PAC controller session ${CURRENT_SESSION} to finish."
while tmux has-session -t "${CURRENT_SESSION}" 2>/dev/null; do
  state=unknown
  if [[ -f "${CURRENT_RUN}/controller_state.txt" ]]; then
    state=$(tr '\n' ' ' < "${CURRENT_RUN}/controller_state.txt")
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) full PAC still active: ${state}"
  sleep 60
done

# The controller writes its exit status atomically during cleanup.  Allow Ray
# and simulator process groups a short grace period before validating it.
sleep 20
if [[ ! -f "${CURRENT_RUN}/controller_exit_status.txt" ]] \
  || [[ "$(tr -d '[:space:]' < "${CURRENT_RUN}/controller_exit_status.txt")" != "0" ]]; then
  echo "Full PAC did not finish successfully; key-control queue stops without using GPUs." >&2
  exit 1
fi
for path in \
  "${CURRENT_RUN}/checkpoints/best_official500.json" \
  "${CURRENT_EVAL}/step0/metrics.json" \
  "${CURRENT_EVAL}/eval_episode_ids.json"; do
  if [[ ! -f "${path}" ]]; then
    echo "Full PAC success proof is incomplete: ${path}" >&2
    exit 1
  fi
done

mkdir -p "${ANALYSIS_ROOT}"
echo "Running CPU paired/mechanism analysis before selecting the next experiment."
/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
  tools/rbs/gate_pac_after_current.py \
  --eval-root "${CURRENT_EVAL}" \
  --pac-log "${CURRENT_RUN}/checkpoints/pac_mechanism.jsonl" \
  --episode-ids "${CURRENT_EVAL}/eval_episode_ids.json" \
  --output "${ANALYSIS_ROOT}/after_full_pac.json"
if [[ ! -s "${ANALYSIS_ROOT}/after_full_pac.json" ]]; then
  echo "Current-run analysis did not produce a decision; controls are not launched." >&2
  exit 1
fi
echo "Current-run decision:"
/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["decision"])' \
  "${ANALYSIS_ROOT}/after_full_pac.json"

wait_for_gpus_0_to_3
echo "Starting key control 1/2: equal-forward PAC-Sham on GPUs 0,1,2,3."
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/run_activevln_pac_sham_rl350_control100.sh
if [[ ! -f "${SHAM_RUN}/controller_exit_status.txt" ]] \
  || [[ "$(tr -d '[:space:]' < "${SHAM_RUN}/controller_exit_status.txt")" != "0" ]]; then
  echo "PAC-Sham failed; vanilla is not launched." >&2
  exit 1
fi

sleep 20
wait_for_gpus_0_to_3
echo "Starting key control 2/2: vanilla RL350 continuation on GPUs 0,1,2,3."
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/run_activevln_vanilla_rl350_control100.sh
if [[ ! -f "${VANILLA_RUN}/controller_exit_status.txt" ]] \
  || [[ "$(tr -d '[:space:]' < "${VANILLA_RUN}/controller_exit_status.txt")" != "0" ]]; then
  echo "Vanilla control failed." >&2
  exit 1
fi

echo "Running final three-way paired and mechanism decision on CPU."
/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
  tools/rbs/decide_pac_controls.py \
  --full-eval "${CURRENT_EVAL}" \
  --sham-eval "/userdata/chenkq/rae_vln/eval_results/activevln_pac_sham_rl350_seed2026_100step_official613_20260801_pac_sham_control_v1" \
  --vanilla-eval "/userdata/chenkq/rae_vln/eval_results/activevln_vanilla_rl350_seed2026_100step_official613_20260801_vanilla_control_v1" \
  --full-pac-log "${CURRENT_RUN}/checkpoints/pac_mechanism.jsonl" \
  --sham-pac-log "${SHAM_RUN}/checkpoints/pac_mechanism.jsonl" \
  --episode-ids "${CURRENT_EVAL}/eval_episode_ids.json" \
  --output-json "${ANALYSIS_ROOT}/final_three_way_decision.json" \
  --output-md "${ANALYSIS_ROOT}/final_three_way_decision.md"

echo "Both key controls completed successfully."
