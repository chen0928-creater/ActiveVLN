#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SERVER_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python
SERVER_ENV=/userdata/chenkq/rae_vln/envs/activevln_server_017
VLLM=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/vllm
EXPERIMENT_NAME=activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1
RUN_DIR=/userdata/chenkq/rae_vln/logs/activevln_residual_credit/${EXPERIMENT_NAME}
EVAL_ROOT=/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}
EPISODE_IDS=${EVAL_ROOT}/eval_episode_ids.json
CONFIG=${ROOT}/vlnce_server/VLN_CE/vlnce_baselines/config/r2r_baselines/activevln_r2r_test.yaml

EVAL_STEPS=${EVAL_STEPS:-150 250 350}
HABITAT_GPUS=0,1
VLLM_GPUS=2,3
PORT=${PORT:-8003}
CHUNKS=${CHUNKS:-16}
EXPECTED_EPISODES=613
SEED=2026
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
MAX_IDLE_MEMORY_MIB=${MAX_IDLE_MEMORY_MIB:-128}
TMP_ROOT=/userdata/chenkq/t/rcr_eval0123
RAY_TMP_ROOT=/userdata/chenkq/ray/rcr_eval0123
STATE_PATH=${EVAL_ROOT}/steps150_250_350_official613_gpus0123_state.env
LOCK_FILE=${EVAL_ROOT}/steps150_250_350_official613_gpus0123.lock

export HF_HOME=/userdata/chenkq/rae_vln/hf_cache
export HUGGINGFACE_HUB_CACHE=${HF_HOME}/hub
export TRANSFORMERS_CACHE=${HF_HOME}
export XDG_CACHE_HOME=/userdata/chenkq/rae_vln/cache
export TMPDIR=${TMP_ROOT}
export RAY_TMPDIR=${RAY_TMP_ROOT}
export OPENAI_API_KEY=EMPTY
export OPENAI_API_BASE=http://127.0.0.1:${PORT}/v1
export PYTHONPATH=${ROOT}:${ROOT}/vlnce_server:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${SERVER_ENV}/lib/python3.10/site-packages/habitat_sim/_ext:${SERVER_ENV}/lib:${LD_LIBRARY_PATH:-}
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export NO_PROXY=${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost
export no_proxy=${no_proxy:+${no_proxy},}127.0.0.1,localhost
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy RAY_ADDRESS || true

: "${CUDA_VISIBLE_DEVICES:?Explicitly authorize GPUs 0,1,2,3}"
[[ "${CUDA_VISIBLE_DEVICES}" == "0,1,2,3" ]] || {
  echo "This official613 evaluation is authorized only on GPUs 0,1,2,3." >&2
  exit 2
}

for step in ${EVAL_STEPS}; do
  [[ "${step}" =~ ^[0-9]+$ ]] || {
    echo "EVAL_STEPS must contain only integer checkpoint steps." >&2
    exit 2
  }
done

mkdir -p "${EVAL_ROOT}" "${TMP_ROOT}" "${RAY_TMP_ROOT}"
cd "${ROOT}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "Another sequential RCR official613 evaluation already holds ${LOCK_FILE}." >&2
  exit 3
fi

VLLM_PID=
CURRENT_STEP=none

write_state() {
  local phase=$1
  local detail=${2:-}
  local temporary=${STATE_PATH}.tmp.$$
  {
    echo "updated_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "phase=${phase}"
    echo "step=${CURRENT_STEP}"
    echo "detail=${detail}"
  } > "${temporary}"
  mv -f -- "${temporary}" "${STATE_PATH}"
}

stop_vllm() {
  local pid=${VLLM_PID:-}
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    VLLM_PID=
    return
  fi
  echo "Stopping this evaluation's exact vLLM process group PGID=${pid}"
  kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  for _ in $(seq 1 60); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  if kill -0 "${pid}" 2>/dev/null; then
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  fi
  wait "${pid}" 2>/dev/null || true
  VLLM_PID=
}

cleanup() {
  local status=$?
  trap - EXIT INT TERM HUP
  set +e
  stop_vllm
  if (( status == 0 )); then
    write_state complete all_requested_metrics_ready
  else
    write_state stopped_or_failed "exit_${status}"
  fi
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT HUP
trap 'exit 143' TERM

validate_inputs() {
  local path step model shard_count ids_count
  for path in "${EPISODE_IDS}" "${CONFIG}" "${SERVER_PYTHON}" "${VLLM}"; do
    [[ -e "${path}" ]] || { echo "Required path is missing: ${path}" >&2; return 1; }
  done

  ids_count=$("${SERVER_PYTHON}" - "${EPISODE_IDS}" <<'PY'
import json
import sys

ids = json.load(open(sys.argv[1]))
assert len(ids) == len(set(map(str, ids)))
print(len(ids))
PY
  )
  [[ "${ids_count}" -eq "${EXPECTED_EPISODES}" ]] || {
    echo "Expected ${EXPECTED_EPISODES} unique episode IDs, found ${ids_count}." >&2
    return 1
  }

  for step in ${EVAL_STEPS}; do
    model=${RUN_DIR}/checkpoints/global_step_${step}/actor/huggingface
    for path in "${model}/config.json" "${model}/model.safetensors.index.json"; do
      [[ -s "${path}" ]] || { echo "Required checkpoint file is missing or empty: ${path}" >&2; return 1; }
    done
    shard_count=$(find "${model}" -maxdepth 1 -type f -name 'model-*.safetensors' -size +0c | wc -l)
    [[ "${shard_count}" -eq 4 ]] || {
      echo "Expected four non-empty model shards, found ${shard_count}: ${model}" >&2
      return 1
    }
  done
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

wait_for_idle_gpus() {
  local last_report=0 now
  while ! gpus_are_idle; do
    now=$(date +%s)
    if (( now - last_report >= 60 )); then
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) GPUs 0-3 are occupied; waiting without interference."
      last_report=${now}
    fi
    sleep 2
  done
}

port_is_free() {
  ! curl --noproxy '*' -fsS --max-time 2 "${OPENAI_API_BASE}/models" >/dev/null 2>&1 \
    && ! ss -ltn "( sport = :${PORT} )" | tail -n +2 | grep -q .
}

wait_for_vllm() {
  local log_path=$1
  for _ in $(seq 1 180); do
    if curl --noproxy '*' -fsS --max-time 2 "${OPENAI_API_BASE}/models" >/dev/null 2>&1; then
      echo "Evaluation vLLM ready: PID=${VLLM_PID}"
      return 0
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "Evaluation vLLM exited during startup." >&2
      tail -n 180 "${log_path}" >&2 || true
      return 1
    fi
    sleep 2
  done
  echo "Evaluation vLLM did not become ready within 360 seconds." >&2
  tail -n 180 "${log_path}" >&2 || true
  return 1
}

start_vllm() {
  local step=$1
  local attempt=$2
  local model=${RUN_DIR}/checkpoints/global_step_${step}/actor/huggingface
  local log_path=${EVAL_ROOT}/step${step}_official613_gpus0123_vllm_attempt${attempt}.log
  port_is_free || { echo "Port ${PORT} is occupied; refusing unknown service." >&2; return 1; }
  echo "Starting step${step} vLLM on physical GPUs ${VLLM_GPUS}; port=${PORT}; log=${log_path}"
  CUDA_VISIBLE_DEVICES=${VLLM_GPUS} \
  setsid nice -n 5 "${VLLM}" serve "${model}" \
    --task generate \
    --trust-remote-code \
    --limit-mm-per-prompt image=200,video=0 \
    --mm-processor-kwargs '{"max_pixels":80000}' \
    --max-model-len 32768 \
    --enable-prefix-caching \
    --disable-log-requests \
    --gpu-memory-utilization 0.85 \
    --tensor-parallel-size 2 \
    --seed "${SEED}" \
    --port "${PORT}" \
    > "${log_path}" 2>&1 &
  VLLM_PID=$!
  echo "${VLLM_PID}" > "${EVAL_ROOT}/step${step}_official613_gpus0123_vllm.pgid"
  wait_for_vllm "${log_path}"
}

evaluate_step() {
  local step=$1
  local model=${RUN_DIR}/checkpoints/global_step_${step}/actor/huggingface
  local result_path=${EVAL_ROOT}/step${step}
  local manifest=${EVAL_ROOT}/step${step}_official613_gpus0123_manifest.txt
  local attempt eval_status summary_status

  CURRENT_STEP=${step}
  mkdir -p "${result_path}"
  if [[ -s "${result_path}/metrics.json" ]]; then
    echo "step${step}: completed metrics already exist; preserving and skipping."
    return 0
  fi

  {
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "step=${step}"
    echo "model=${model}"
    echo "episodes=${EXPECTED_EPISODES}"
    echo "episode_ids=${EPISODE_IDS}"
    echo "chunks=${CHUNKS}"
    echo "seed=${SEED}"
    echo "habitat_gpus=${HABITAT_GPUS}"
    echo "vllm_gpus=${VLLM_GPUS}"
    echo "vllm_port=${PORT}"
    echo "config=${CONFIG}"
    echo "git_commit=$(git rev-parse HEAD)"
    sha256sum \
      "${model}/config.json" \
      "${model}/model.safetensors.index.json" \
      "${EPISODE_IDS}" \
      "${CONFIG}" \
      eval/vlnce/eval_vlnce.py \
      "$0"
  } > "${manifest}"

  for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
    write_state waiting_for_gpus "attempt_${attempt}"
    wait_for_idle_gpus
    write_state starting_vllm "attempt_${attempt}"
    set +e
    start_vllm "${step}" "${attempt}"
    eval_status=$?
    if (( eval_status == 0 )); then
      write_state evaluating "attempt_${attempt}"
      echo "Official ActiveVLN evaluation: step=${step}, episodes=${EXPECTED_EPISODES}, Habitat GPUs=${HABITAT_GPUS}, vLLM GPUs=${VLLM_GPUS}" \
        | tee -a "${result_path}/eval.log"
      CUDA_VISIBLE_DEVICES=${HABITAT_GPUS} \
      nice -n 5 "${SERVER_PYTHON}" eval/vlnce/eval_vlnce.py \
        --exp-config "${CONFIG}" \
        --split-num "${CHUNKS}" \
        --result-path "${result_path}" \
        --action-space r2r \
        --max-turns 120 \
        --max-episodes "${EXPECTED_EPISODES}" \
        --subset-seed "${SEED}" \
        --generation-seed "${SEED}" \
        --episode-ids-file "${EPISODE_IDS}" \
        --simulator-gpu-ids 0,1 \
        --disable-topdown-map \
        2>&1 | tee -a "${result_path}/eval.log"
      eval_status=${PIPESTATUS[0]}
    fi
    stop_vllm

    summary_status=1
    if (( eval_status == 0 )); then
      write_state summarizing "attempt_${attempt}"
      "${SERVER_PYTHON}" tools/rbs/summarize_official_eval.py \
        --result-path "${result_path}" \
        --expected-episodes "${EXPECTED_EPISODES}" \
        --episode-ids-file "${EPISODE_IDS}" \
        --output "${result_path}/metrics.json" \
        2>&1 | tee -a "${result_path}/metrics.log"
      summary_status=${PIPESTATUS[0]}
    fi
    set -e

    if (( eval_status == 0 && summary_status == 0 )); then
      write_state step_complete metrics_ready
      return 0
    fi
    echo "step${step} attempt ${attempt}/${MAX_ATTEMPTS} incomplete: eval_status=${eval_status}, summary_status=${summary_status}; completed episode files are retained." \
      | tee -a "${result_path}/eval.log"
    if (( attempt < MAX_ATTEMPTS )); then
      sleep 15
    fi
  done

  write_state failed_after_retries "step_${step}"
  return 1
}

validate_inputs
write_state starting "steps_${EVAL_STEPS// /_}"

for step in ${EVAL_STEPS}; do
  evaluate_step "${step}"
done

CURRENT_STEP=all
write_state complete all_requested_metrics_ready
echo "All requested official613 evaluations completed: ${EVAL_STEPS}"
for step in ${EVAL_STEPS}; do
  echo "step${step}:"
  cat "${EVAL_ROOT}/step${step}/metrics.json"
done
