#!/usr/bin/env bash
set -Eeuo pipefail

: "${MODEL:?Set MODEL to the checkpoint actor/huggingface directory}"
: "${RUN_ROOT:?Set RUN_ROOT under /userdata/chenkq for this evaluation}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=0,1,2,3}"
if [[ "${CUDA_VISIBLE_DEVICES}" != "0,1,2,3" ]]; then
  echo "This audited full1839 evaluation requires authorized GPUs 0,1,2,3; got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SERVER_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python
SERVER_ENV=/userdata/chenkq/rae_vln/envs/activevln_server_017
VLLM=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/vllm
CONFIG=${ROOT}/vlnce_server/VLN_CE/vlnce_baselines/config/r2r_baselines/activevln_r2r_test.yaml
RESULT_TAG=${RESULT_TAG:-step350}
RESULT_PATH=${RUN_ROOT}/${RESULT_TAG}
EPISODE_IDS=${RUN_ROOT}/eval_episode_ids_full1839.json
PORT=${PORT:-8011}
VLLM_GPUS=2,3
HABITAT_GPUS=0,1
CHUNKS=32
EXPECTED_EPISODES=1839
GENERATION_SEED=2026
MAX_ATTEMPTS=3

case "$(readlink -m "${RUN_ROOT}")" in
  /userdata/chenkq/*) ;;
  *) echo "RUN_ROOT must stay under /userdata/chenkq: ${RUN_ROOT}" >&2; exit 2 ;;
esac
case "$(readlink -m "${MODEL}")" in
  /userdata/chenkq/*) ;;
  *) echo "MODEL must stay under /userdata/chenkq: ${MODEL}" >&2; exit 2 ;;
esac

export HF_HOME=/userdata/chenkq/rae_vln/hf_cache
export HUGGINGFACE_HUB_CACHE=${HF_HOME}/hub
export TRANSFORMERS_CACHE=${HF_HOME}
export XDG_CACHE_HOME=/userdata/chenkq/rae_vln/cache
export TMPDIR=/userdata/chenkq/t/v15f
export RAY_TMPDIR=/userdata/chenkq/ray/v15f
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

mkdir -p "${RUN_ROOT}" "${RESULT_PATH}" "${TMPDIR}" "${RAY_TMPDIR}"
cd "${ROOT}"

VLLM_PID=

write_state() {
  local phase=$1
  local detail=$2
  local temporary=${RUN_ROOT}/.state.json.tmp.$$
  "${SERVER_PYTHON}" - "${phase}" "${detail}" "${temporary}" <<'PY'
import datetime
import json
import pathlib
import sys

phase, detail, output = sys.argv[1:]
payload = {
    "phase": phase,
    "detail": detail,
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
pathlib.Path(output).write_text(json.dumps(payload, indent=2) + "\n")
PY
  mv -f -- "${temporary}" "${RUN_ROOT}/state.json"
}

stop_vllm() {
  local pid=${VLLM_PID:-}
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    VLLM_PID=
    return
  fi
  echo "Stopping this evaluation's exact vLLM process group PGID=${pid}"
  ps -o user,pid,ppid,pgid,stat,etime,args -g "${pid}" || true
  kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  for _ in $(seq 1 60); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  if kill -0 "${pid}" 2>/dev/null; then
    echo "vLLM did not stop after 60 seconds; forcing only PGID=${pid}."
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
  printf '%s\n' "${status}" > "${RUN_ROOT}/exit_status.txt"
  if (( status == 0 )); then
    write_state complete full1839
  else
    write_state stopped_or_failed "exit_${status}"
  fi
  nvidia-smi || true
  exit "${status}"
}
trap cleanup EXIT INT TERM HUP

validate_inputs() {
  local path shard_count
  for path in \
    "${MODEL}/config.json" \
    "${MODEL}/model.safetensors.index.json" \
    "${CONFIG}" \
    "${SERVER_PYTHON}" \
    "${VLLM}"; do
    if [[ ! -e "${path}" ]]; then
      echo "Required path is missing: ${path}" >&2
      return 1
    fi
  done
  shard_count=$(find "${MODEL}" -maxdepth 1 -type f -name 'model-*.safetensors' | wc -l)
  if [[ "${shard_count}" -ne 4 ]]; then
    echo "Expected four model shards, found ${shard_count}: ${MODEL}" >&2
    return 1
  fi
  if [[ -f "${RESULT_PATH}/metrics.json" ]]; then
    echo "Completed metrics already exist; refusing to overwrite: ${RESULT_PATH}/metrics.json" >&2
    return 1
  fi
  if curl --noproxy '*' -fsS --max-time 2 "${OPENAI_API_BASE}/models" >/dev/null 2>&1 \
    || ss -ltn "( sport = :${PORT} )" | tail -n +2 | grep -q .; then
    echo "Port ${PORT} is already occupied; refusing to reuse unknown service." >&2
    return 1
  fi
}

write_manifest() {
  {
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "model=${MODEL}"
    echo "result_tag=${RESULT_TAG}"
    echo "config=${CONFIG}"
    echo "protocol=official ActiveVLN eval_vlnce.py full R2R val_unseen"
    echo "episodes=${EXPECTED_EPISODES}"
    echo "chunks=${CHUNKS}"
    echo "temperature=0.2"
    echo "top_p=0.8"
    echo "max_turns=120"
    echo "generation_seed=${GENERATION_SEED}"
    echo "vllm_seed=${GENERATION_SEED}"
    echo "request_seed_scheme=sha256(generation_seed:episode_id:policy_turn)"
    echo "vllm_gpus=${VLLM_GPUS}"
    echo "habitat_gpus=${HABITAT_GPUS}"
    echo "server_python=${SERVER_PYTHON}"
    echo "vllm=${VLLM}"
    echo "max_attempts=${MAX_ATTEMPTS}"
    echo "git_commit=$(git rev-parse HEAD)"
    echo "git_status_begin"
    git status --short
    echo "git_status_end"
    sha256sum \
      "${MODEL}/config.json" \
      "${MODEL}/model.safetensors.index.json" \
      "${CONFIG}" \
      "${ROOT}/eval/vlnce/eval_vlnce.py" \
      "${ROOT}/tools/rbs/summarize_official_eval.py" \
      "${ROOT}/scripts/run_activevln_full1839_checkpoint_eval.sh"
  } > "${RUN_ROOT}/manifest.txt"
}

wait_for_vllm() {
  local log_path=$1
  for _ in $(seq 1 180); do
    if curl --noproxy '*' -fsS --max-time 2 "${OPENAI_API_BASE}/models" >/dev/null 2>&1; then
      echo "Evaluation vLLM ready: PID=${VLLM_PID}; log=${log_path}"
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
  local log_path=${RUN_ROOT}/vllm_attempt${attempt}.log
  if curl --noproxy '*' -fsS --max-time 2 "${OPENAI_API_BASE}/models" >/dev/null 2>&1 \
    || ss -ltn "( sport = :${PORT} )" | tail -n +2 | grep -q .; then
    echo "Port ${PORT} became occupied; refusing unknown service." >&2
    return 1
  fi
  echo "Starting vLLM on physical GPUs ${VLLM_GPUS}; model=${MODEL}; log=${log_path}"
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
    --seed "${GENERATION_SEED}" \
    --port "${PORT}" \
    >"${log_path}" 2>&1 &
  VLLM_PID=$!
  printf '%s\n' "${VLLM_PID}" > "${RUN_ROOT}/vllm_attempt${attempt}.pgid"
  wait_for_vllm "${log_path}"
}

summarize_results() {
  "${SERVER_PYTHON}" tools/rbs/summarize_official_eval.py \
    --result-path "${RESULT_PATH}" \
    --expected-episodes "${EXPECTED_EPISODES}" \
    --episode-ids-file "${EPISODE_IDS}" \
    --output "${RESULT_PATH}/metrics.json" \
    2>&1 | tee -a "${RESULT_PATH}/metrics.log"
}

validate_inputs
write_manifest
write_state preflight checked
nvidia-smi

success=0
for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
  write_state official_full1839 "attempt_${attempt}"
  {
    echo
    echo "===== ${RESULT_TAG} full1839 attempt=${attempt}/${MAX_ATTEMPTS} utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
  } | tee -a "${RESULT_PATH}/eval.log"

  set +e
  start_vllm "${attempt}"
  eval_status=$?
  if (( eval_status == 0 )); then
    echo "Official full eval: 1839 episodes, 32 chunks, generation seed 2026, Habitat physical GPUs 0,1, vLLM physical GPUs 2,3" \
      | tee -a "${RESULT_PATH}/eval.log"
    CUDA_VISIBLE_DEVICES=${HABITAT_GPUS} \
    nice -n 5 "${SERVER_PYTHON}" eval/vlnce/eval_vlnce.py \
      --exp-config "${CONFIG}" \
      --split-num "${CHUNKS}" \
      --result-path "${RESULT_PATH}" \
      --action-space r2r \
      --max-turns 120 \
      --max-episodes "${EXPECTED_EPISODES}" \
      --subset-seed "${GENERATION_SEED}" \
      --generation-seed "${GENERATION_SEED}" \
      --episode-ids-file "${EPISODE_IDS}" \
      --simulator-gpu-ids 0,1 \
      --disable-topdown-map \
      2>&1 | tee -a "${RESULT_PATH}/eval.log"
    eval_status=${PIPESTATUS[0]}
  fi
  stop_vllm

  summarize_results
  summary_status=$?
  set -e
  if (( eval_status == 0 && summary_status == 0 )); then
    success=1
    break
  fi

  echo "Attempt ${attempt}/${MAX_ATTEMPTS} incomplete: eval_status=${eval_status}, summary_status=${summary_status}. Completed atomic episode files are retained and skipped on retry." \
    | tee -a "${RESULT_PATH}/eval.log"
  if (( attempt < MAX_ATTEMPTS )); then
    sleep 15
  fi
done

if (( success == 0 )); then
  write_state failed_after_retries full1839
  exit 1
fi

"${SERVER_PYTHON}" eval/vlnce/analyze_results.py \
  --path "${RESULT_PATH}" \
  2>&1 | tee -a "${RESULT_PATH}/metrics.log"

date -u +%Y-%m-%dT%H:%M:%SZ > "${RUN_ROOT}/completed_utc.txt"
write_state complete full1839
