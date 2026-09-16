#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SERVER_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python
SERVER_ENV=/userdata/chenkq/rae_vln/envs/activevln_server_017
VLLM=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/vllm
EXPERIMENT_NAME=activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1
RUN_DIR=/userdata/chenkq/rae_vln/logs/activevln_residual_credit/${EXPERIMENT_NAME}
EVAL_ROOT=/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}
MODEL=${RUN_DIR}/checkpoints/global_step_100/actor/huggingface
RESULT_PATH=${EVAL_ROOT}/step100
EPISODE_IDS=${EVAL_ROOT}/eval_episode_ids.json
CONFIG=${ROOT}/vlnce_server/VLN_CE/vlnce_baselines/config/r2r_baselines/activevln_r2r_test.yaml

HABITAT_GPUS=4,5
VLLM_GPUS=6,7
PORT=8004
CHUNKS=16
EXPECTED_EPISODES=613
SEED=2026
MAX_ATTEMPTS=3
TMP_ROOT=/userdata/chenkq/t/e4_100
RAY_TMP_ROOT=/userdata/chenkq/ray/e4_100
STATE_PATH=${EVAL_ROOT}/step100_async_4567_state.env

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

VLLM_PID=

write_state() {
  local phase=$1
  local detail=${2:-}
  local temporary=${STATE_PATH}.tmp.$$
  {
    echo "updated_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "phase=${phase}"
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
    write_state complete metrics_ready
  else
    write_state stopped_or_failed "exit_${status}"
  fi
  exit "${status}"
}
trap cleanup EXIT INT TERM HUP

validate_inputs() {
  local path shard_count ids_count used
  for path in \
    "${MODEL}/config.json" \
    "${MODEL}/model.safetensors.index.json" \
    "${EPISODE_IDS}" \
    "${CONFIG}" \
    "${SERVER_PYTHON}" \
    "${VLLM}"; do
    [[ -e "${path}" ]] || { echo "Required path is missing: ${path}" >&2; return 1; }
  done
  shard_count=$(find "${MODEL}" -maxdepth 1 -type f -name 'model-*.safetensors' | wc -l)
  [[ "${shard_count}" -eq 4 ]] || {
    echo "Expected four model shards, found ${shard_count}: ${MODEL}" >&2
    return 1
  }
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
  [[ ! -s "${RESULT_PATH}/metrics.json" ]] || {
    echo "Completed metrics already exist: ${RESULT_PATH}/metrics.json" >&2
    return 1
  }
  if curl --noproxy '*' -fsS --max-time 2 "${OPENAI_API_BASE}/models" >/dev/null 2>&1 \
    || ss -ltn "( sport = :${PORT} )" | tail -n +2 | grep -q .; then
    echo "Port ${PORT} is occupied; refusing unknown service." >&2
    return 1
  fi
  if [[ -n "$(nvidia-smi -i 4,5,6,7 --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
    echo "At least one of GPUs 4,5,6,7 already has a compute process." >&2
    return 1
  fi
  while read -r used; do
    if (( used > 512 )); then
      echo "At least one of GPUs 4,5,6,7 has more than 512 MiB allocated." >&2
      return 1
    fi
  done < <(nvidia-smi -i 4,5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits)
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
  local attempt=$1
  local log_path=${EVAL_ROOT}/step100_async_4567_vllm_attempt${attempt}.log
  echo "Starting evaluation vLLM on physical GPUs ${VLLM_GPUS}; port=${PORT}; log=${log_path}"
  CUDA_VISIBLE_DEVICES=${VLLM_GPUS} \
  setsid nice -n 5 "${VLLM}" serve "${MODEL}" \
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
  echo "${VLLM_PID}" > "${EVAL_ROOT}/step100_async_4567_vllm.pgid"
  wait_for_vllm "${log_path}"
}

mkdir -p "${EVAL_ROOT}" "${RESULT_PATH}" "${TMP_ROOT}" "${RAY_TMP_ROOT}"
cd "${ROOT}"
validate_inputs

{
  echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "model=${MODEL}"
  echo "episodes=${EXPECTED_EPISODES}"
  echo "episode_ids=${EPISODE_IDS}"
  echo "chunks=${CHUNKS}"
  echo "seed=${SEED}"
  echo "habitat_gpus=${HABITAT_GPUS}"
  echo "vllm_gpus=${VLLM_GPUS}"
  echo "vllm_port=${PORT}"
  echo "config=${CONFIG}"
  echo "git_commit=$(git rev-parse HEAD)"
  sha256sum "${MODEL}/config.json" "${MODEL}/model.safetensors.index.json" "${EPISODE_IDS}" "${CONFIG}"
} > "${EVAL_ROOT}/step100_async_4567_manifest.txt"

success=0
for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
  write_state starting_vllm "attempt_${attempt}"
  set +e
  start_vllm "${attempt}"
  eval_status=$?
  if (( eval_status == 0 )); then
    write_state evaluating "attempt_${attempt}"
    echo "Official ActiveVLN evaluation: step=100, episodes=${EXPECTED_EPISODES}, Habitat GPUs=${HABITAT_GPUS}, vLLM GPUs=${VLLM_GPUS}" \
      | tee -a "${RESULT_PATH}/eval.log"
    CUDA_VISIBLE_DEVICES=${HABITAT_GPUS} \
    nice -n 5 "${SERVER_PYTHON}" eval/vlnce/eval_vlnce.py \
      --exp-config "${CONFIG}" \
      --split-num "${CHUNKS}" \
      --result-path "${RESULT_PATH}" \
      --action-space r2r \
      --max-turns 120 \
      --max-episodes "${EXPECTED_EPISODES}" \
      --subset-seed "${SEED}" \
      --generation-seed "${SEED}" \
      --episode-ids-file "${EPISODE_IDS}" \
      --simulator-gpu-ids 0,1 \
      --disable-topdown-map \
      2>&1 | tee -a "${RESULT_PATH}/eval.log"
    eval_status=${PIPESTATUS[0]}
  fi
  stop_vllm

  summary_status=1
  if (( eval_status == 0 )); then
    write_state summarizing "attempt_${attempt}"
    "${SERVER_PYTHON}" tools/rbs/summarize_official_eval.py \
      --result-path "${RESULT_PATH}" \
      --expected-episodes "${EXPECTED_EPISODES}" \
      --episode-ids-file "${EPISODE_IDS}" \
      --output "${RESULT_PATH}/metrics.json" \
      2>&1 | tee -a "${RESULT_PATH}/metrics.log"
    summary_status=${PIPESTATUS[0]}
  fi
  set -e

  if (( eval_status == 0 && summary_status == 0 )); then
    success=1
    break
  fi
  echo "Attempt ${attempt}/${MAX_ATTEMPTS} incomplete: eval_status=${eval_status}, summary_status=${summary_status}; completed episode files are retained." \
    | tee -a "${RESULT_PATH}/eval.log"
  if (( attempt < MAX_ATTEMPTS )); then
    sleep 15
  fi
done

if (( success == 0 )); then
  write_state failed_after_retries step100
  exit 1
fi

write_state complete metrics_ready
