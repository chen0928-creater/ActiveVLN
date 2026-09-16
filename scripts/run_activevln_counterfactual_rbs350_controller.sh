#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
TRAIN_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python
SERVER_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python
SERVER_ENV=/userdata/chenkq/rae_vln/envs/activevln_server_017
VLLM=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/vllm
MODEL_PATH=${MODEL_PATH:-/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn}
TRAIN_PARQUET=${TRAIN_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet}
VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet}
OFFICIAL_CONFIG="$ROOT/vlnce_server/VLN_CE/vlnce_baselines/config/r2r_baselines/activevln_r2r_test.yaml"

SEED=${SEED:-2026}
DUAL_FRONTIER_ENABLE=${DUAL_FRONTIER_ENABLE:-0}
RUN_TAG=${RUN_TAG:-20260728_c_v1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_counterfactual_rbs_sft_seed${SEED}_step350_official500_${RUN_TAG}}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_counterfactual_rbs_grpo350}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
CHECKPOINT_ROOT=${RUN_DIR}/checkpoints
EVAL_RUN_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
EPISODE_IDS=${EPISODE_IDS:-${EVAL_RUN_ROOT}/eval_episode_ids.json}
CONTROLLER_LOG=${RUN_DIR}/controller.log

TRAIN_SERVER_PORT=${TRAIN_SERVER_PORT:-5001}
EVAL_VLLM_PORT=${EVAL_VLLM_PORT:-8003}
TRAIN_SERVER_URL=http://127.0.0.1:${TRAIN_SERVER_PORT}
EVAL_API_BASE=http://127.0.0.1:${EVAL_VLLM_PORT}/v1
TRAIN_SERVER_GPUS=${TRAIN_SERVER_GPUS:-0,1}
TRAINER_GPUS=${TRAINER_GPUS:-2,3}
EVAL_HABITAT_GPUS=${EVAL_HABITAT_GPUS:-${TRAIN_SERVER_GPUS}}
EVAL_VLLM_GPUS=${EVAL_VLLM_GPUS:-${TRAINER_GPUS}}
EVAL_CHUNKS=${EVAL_CHUNKS:-16}
EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}
CONTROLLER_RESUME_FROM_PATH=${CONTROLLER_RESUME_FROM_PATH:-}
PROTECTED_EXTERNAL_RESUME_PATH=${PROTECTED_EXTERNAL_RESUME_PATH:-}
CONTROLLER_FINAL_STEP=${CONTROLLER_FINAL_STEP:-350}
FULL_TRAINING_STEPS=${FULL_TRAINING_STEPS:-350}
EVAL_EPISODES=${EVAL_EPISODES:-500}
LENGTH_FRONTIER_MODE=${LENGTH_FRONTIER_MODE:-global_v1}
DUAL_STATE_COMPLETION_ENABLE=${DUAL_STATE_COMPLETION_ENABLE:-0}
CONTINUOUS_STAGE_MODE=${CONTINUOUS_STAGE_MODE:-0}
GPU_PHASE_BRIDGE_MODE=${GPU_PHASE_BRIDGE_MODE:-0}
CONTROLLER_TRAIN_ONLY_MODE=${CONTROLLER_TRAIN_ONLY_MODE:-0}
CHECKPOINT_SAVE_STEPS=${CHECKPOINT_SAVE_STEPS:-}
OFFICIAL_EVAL_STEPS=${OFFICIAL_EVAL_STEPS:-50 100 150 200 250 300 350}
BEST_MIN_STEP=${BEST_MIN_STEP:-0}
CONTROLLER_RESUME_UNEVALUATED_STEP=${CONTROLLER_RESUME_UNEVALUATED_STEP:-0}
FRONTIER_GRADIENT_GUARD_ENABLE=${FRONTIER_GRADIENT_GUARD_ENABLE:-0}
FRONTIER_GRADIENT_GUARD_MODE=${FRONTIER_GRADIENT_GUARD_MODE:-project}
FRONTIER_GRADIENT_GUARD_OBJECTIVE=${FRONTIER_GRADIENT_GUARD_OBJECTIVE:-official}
FRONTIER_GRADIENT_GUARD_START_STEP=${FRONTIER_GRADIENT_GUARD_START_STEP:-21}
FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP=${FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP:-21}
FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO=${FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO:-1.0}
STRUCTURAL_ADAPTIVE_PHASE_ENABLE=${STRUCTURAL_ADAPTIVE_PHASE_ENABLE:-0}
STRUCTURAL_ADAPTIVE_PHASE_MODE=${STRUCTURAL_ADAPTIVE_PHASE_MODE:-maturity_balance}
STRUCTURAL_GRADIENT_GUARD_ENABLE=${STRUCTURAL_GRADIENT_GUARD_ENABLE:-0}
PAC_PROTECTION_MODE=${PAC_PROTECTION_MODE:-route_token_cvar}
PAC_ANCHOR_ENABLE=${PAC_ANCHOR_ENABLE:-1}
RISK_SET_FLOW_ENABLE=${RISK_SET_FLOW_ENABLE:-0}
RESIDUAL_CREDIT_ENABLE=${RESIDUAL_CREDIT_ENABLE:-0}
RBS_TRAINING_ENABLE=${RBS_TRAINING_ENABLE:-1}
SAVE_FREQ=${SAVE_FREQ:-50}
MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-8}
MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-8}

if [[ "${CONTINUOUS_STAGE_MODE}" != "0" \
   && "${CONTINUOUS_STAGE_MODE}" != "1" ]]; then
  echo "CONTINUOUS_STAGE_MODE must be 0 or 1." >&2
  exit 2
fi
if [[ "${GPU_PHASE_BRIDGE_MODE}" != "0" \
   && "${GPU_PHASE_BRIDGE_MODE}" != "1" ]]; then
  echo "GPU_PHASE_BRIDGE_MODE must be 0 or 1." >&2
  exit 2
fi
if [[ "${CONTROLLER_TRAIN_ONLY_MODE}" != "0" \
   && "${CONTROLLER_TRAIN_ONLY_MODE}" != "1" ]]; then
  echo "CONTROLLER_TRAIN_ONLY_MODE must be 0 or 1." >&2
  exit 2
fi
if [[ "${CONTROLLER_TRAIN_ONLY_MODE}" == "1" \
   && "${CONTINUOUS_STAGE_MODE}" != "1" ]]; then
  echo "CONTROLLER_TRAIN_ONLY_MODE requires CONTINUOUS_STAGE_MODE=1." >&2
  exit 2
fi
for eval_step in ${OFFICIAL_EVAL_STEPS}; do
  [[ "${eval_step}" =~ ^[0-9]+$ ]] || {
    echo "OFFICIAL_EVAL_STEPS must be a space-separated list of integer steps." >&2
    exit 2
  }
done
[[ "${BEST_MIN_STEP}" =~ ^[0-9]+$ ]] || {
  echo "BEST_MIN_STEP must be a non-negative integer." >&2
  exit 2
}
if [[ "${CONTROLLER_RESUME_UNEVALUATED_STEP}" != "0" \
   && "${CONTROLLER_RESUME_UNEVALUATED_STEP}" != "1" ]]; then
  echo "CONTROLLER_RESUME_UNEVALUATED_STEP must be 0 or 1." >&2
  exit 2
fi
if [[ "${FRONTIER_GRADIENT_GUARD_ENABLE}" == "1" \
   && "${DUAL_FRONTIER_ENABLE}" != "1" ]]; then
  echo "Frontier gradient guard requires DUAL_FRONTIER_ENABLE=1." >&2
  exit 2
fi
if [[ "${CONTINUOUS_STAGE_MODE}" == "1" \
   && "${CONTROLLER_FINAL_STEP}" != "100" \
   && "${CONTROLLER_FINAL_STEP}" != "350" \
   && "${CONTROLLER_FINAL_STEP}" != "400" ]]; then
  echo "Continuous stage mode supports 100, 350 or 400 steps." >&2
  exit 2
fi

if [[ "${CONTROLLER_FINAL_STEP}" != "100" \
   && "${CONTROLLER_FINAL_STEP}" != "300" \
   && "${CONTROLLER_FINAL_STEP}" != "350" \
   && "${CONTROLLER_FINAL_STEP}" != "400" \
   && "${CONTROLLER_FINAL_STEP}" != "450" ]]; then
  echo "CONTROLLER_FINAL_STEP must be 100, 300, 350, 400, or 450." >&2
  exit 2
fi
if (( CONTROLLER_FINAL_STEP > FULL_TRAINING_STEPS )); then
  echo "CONTROLLER_FINAL_STEP cannot exceed FULL_TRAINING_STEPS." >&2
  exit 2
fi
if [[ "${LENGTH_FRONTIER_MODE}" != "global_v1" \
   && "${LENGTH_FRONTIER_MODE}" != "local_v2" \
   && "${LENGTH_FRONTIER_MODE}" != "progressive_v3" \
   && "${LENGTH_FRONTIER_MODE}" != "progressive_v3_1" \
   && "${LENGTH_FRONTIER_MODE}" != "pac_v1" \
   && "${LENGTH_FRONTIER_MODE}" != "constrained_v4" \
   && "${LENGTH_FRONTIER_MODE}" != "uplift_anchor_v5" \
   && "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" ]]; then
  echo "Unsupported LENGTH_FRONTIER_MODE=${LENGTH_FRONTIER_MODE}" >&2
  exit 2
fi

# These roots intentionally stay short. Ray, datasets, and multiprocess append
# long session/manager names before creating AF_UNIX sockets (108-byte limit).
TMP_ROOT=${TMP_ROOT:-/userdata/chenkq/t/c}
TRAIN_SERVER_RAY_TMP=${TRAIN_SERVER_RAY_TMP:-/userdata/chenkq/ray/s}
TRAIN_RAY_TMP=${TRAIN_RAY_TMP:-/userdata/chenkq/ray/t}
SMOKE_RAY_TMP=${SMOKE_RAY_TMP:-/userdata/chenkq/ray/m}
EVAL_RAY_TMP=${EVAL_RAY_TMP:-/userdata/chenkq/ray/e}
TRAIN_SERVER_PID_FILE=${RUN_DIR}/active_training_server.pgid
VLLM_PID_FILE=${RUN_DIR}/active_eval_vllm.pgid

TRAIN_SERVER_PID=
VLLM_PID=

export HF_HOME=/userdata/chenkq/rae_vln/hf_cache
export TRANSFORMERS_CACHE="${HF_HOME}"
export XDG_CACHE_HOME=/userdata/chenkq/rae_vln/cache
export TMPDIR="${TMP_ROOT}"
export PYTHONPATH="$ROOT:$ROOT/vlnce_server:${PYTHONPATH:-}"
HABITAT_SIM_EXT="$SERVER_ENV/lib/python3.10/site-packages/habitat_sim/_ext"
export LD_LIBRARY_PATH="$HABITAT_SIM_EXT:$SERVER_ENV/lib:${LD_LIBRARY_PATH:-}"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
unset RAY_ADDRESS || true

stop_process_group() {
  local pid=$1
  local label=$2
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    return
  fi
  echo "Stopping ${label} exact process group PGID=${pid}"
  ps -o user,pid,ppid,pgid,stat,etime,args -g "$pid" || true
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "${label} did not stop after 60 seconds; killing exact PGID=${pid}."
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
}

stop_training_server() {
  local pid=${TRAIN_SERVER_PID:-}
  if [[ -z "${pid}" && -s "${TRAIN_SERVER_PID_FILE}" ]]; then
    read -r pid < "${TRAIN_SERVER_PID_FILE}"
  fi
  stop_process_group "${pid:-}" "training Habitat server"
  TRAIN_SERVER_PID=
  rm -f -- "${TRAIN_SERVER_PID_FILE}"
}

stop_vllm() {
  local pid=${VLLM_PID:-}
  if [[ -z "${pid}" && -s "${VLLM_PID_FILE}" ]]; then
    read -r pid < "${VLLM_PID_FILE}"
  fi
  stop_process_group "${pid:-}" "evaluation vLLM"
  VLLM_PID=
  rm -f -- "${VLLM_PID_FILE}"
}

cleanup() {
  status=$?
  # Cleanup must not be interrupted by a second EXIT/HUP or by a best-effort
  # diagnostic command failing.
  trap - EXIT INT TERM HUP
  set +e
  echo "$status" > "${RUN_DIR}/controller_exit_status.txt"
  write_phase controller 0 "exit_${status}"
  stop_vllm
  stop_training_server
  echo "Controller exit status=${status}"
  nvidia-smi || true
  exit "$status"
}
trap cleanup EXIT INT TERM HUP

write_phase() {
  local phase=$1
  local step=${2:-0}
  local status=${3:-running}
  local temporary=${RUN_DIR}/.controller_state.tmp
  {
    echo "updated_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "phase=${phase}"
    echo "step=${step}"
    echo "status=${status}"
  } > "${temporary}"
  mv -f -- "${temporary}" "${RUN_DIR}/controller_state.txt"
}

wait_for_url() {
  local url=$1
  local pid=$2
  local log=$3
  local label=$4
  for _ in $(seq 1 180); do
    if curl --noproxy '*' -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      echo "${label} ready: ${url}"
      return
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "${label} exited during startup." >&2
      tail -n 180 "$log" >&2 || true
      return 1
    fi
    sleep 2
  done
  echo "${label} did not become ready within 360 seconds." >&2
  tail -n 180 "$log" >&2 || true
  return 1
}

assert_rcr_idle_pair() {
  [[ "${RESIDUAL_CREDIT_ENABLE}" == "1" ]] || return 0
  local ids=$1 usage processes used
  nvidia-smi -i "${ids}"
  usage=$(nvidia-smi -i "${ids}" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
  processes=$(nvidia-smi -i "${ids}" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
  [[ -z "${processes}" ]] || { echo "GPUs ${ids} already have processes; refusing new phase." >&2; return 1; }
  while read -r used; do
    if (( used > 512 )); then
      echo "GPUs ${ids} have occupied memory (${used} MiB); refusing new phase." >&2
      return 1
    fi
  done <<< "${usage}"
}

phase_bridge_enabled() {
  [[ "${CONTINUOUS_STAGE_MODE}" == "1" \
    || "${GPU_PHASE_BRIDGE_MODE}" == "1" ]]
}

training_server_ready() {
  [[ -n "${TRAIN_SERVER_PID:-}" \
    && -s "${TRAIN_SERVER_PID_FILE}" ]] \
    && kill -0 "${TRAIN_SERVER_PID}" 2>/dev/null \
    && curl --noproxy '*' -fsS --max-time 2 \
      "${TRAIN_SERVER_URL}/health" >/dev/null 2>&1
}

start_training_server() {
  local tag=$1
  assert_rcr_idle_pair "${TRAIN_SERVER_GPUS}" || return 1
  local log="${RUN_DIR}/server_${tag}.log"
  if [[ -e "${log}" ]]; then
    log="${RUN_DIR}/server_${tag}_retry_$(date -u +%Y%m%dT%H%M%SZ).log"
  fi
  if curl --noproxy '*' -fsS --max-time 2 \
    "${TRAIN_SERVER_URL}/health" >/dev/null 2>&1; then
    echo "Port ${TRAIN_SERVER_PORT} already has a server; refusing unknown state." >&2
    return 1
  fi
  mkdir -p "${TRAIN_SERVER_RAY_TMP}"
  echo "Starting training Habitat server on physical GPUs ${TRAIN_SERVER_GPUS}; log=${log}"
  CUDA_VISIBLE_DEVICES="${TRAIN_SERVER_GPUS}" \
  SERVER_GPU_PLAN=16,16 \
  SERVER_PORT="${TRAIN_SERVER_PORT}" \
  RAY_TMPDIR="${TRAIN_SERVER_RAY_TMP}" \
  setsid nice -n 5 bash examples/vlnce/start_server_h800.sh \
    >"${log}" 2>&1 &
  TRAIN_SERVER_PID=$!
  echo "${TRAIN_SERVER_PID}" > "${RUN_DIR}/server_${tag}.pid"
  echo "${TRAIN_SERVER_PID}" > "${TRAIN_SERVER_PID_FILE}"
  wait_for_url \
    "${TRAIN_SERVER_URL}/health" \
    "${TRAIN_SERVER_PID}" \
    "${log}" \
    "training Habitat server"
}

start_vllm() {
  # During post-training checkpoint sweeps, bridge mode intentionally keeps
  # the previous owned model alive while Habitat 0,1 restarts. Replace that
  # exact model only when the next checkpoint is ready to load.
  if [[ -n "${VLLM_PID:-}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    stop_vllm
  fi
  assert_rcr_idle_pair "${EVAL_VLLM_GPUS}" || return 1
  # In bridge mode the exact training Habitat server deliberately holds
  # GPUs 0,1 while the next evaluation model is loading on 2,3.  It is stopped
  # only after vLLM is ready, immediately before evaluation Habitat starts.
  if ! phase_bridge_enabled || ! training_server_ready; then
    assert_rcr_idle_pair "${EVAL_HABITAT_GPUS}" || return 1
  fi
  local model_path=$1
  local tag=$2
  local log="${EVAL_RUN_ROOT}/${tag}_vllm.log"
  if curl --noproxy '*' -fsS --max-time 2 \
    "${EVAL_API_BASE}/models" >/dev/null 2>&1; then
    echo "Port ${EVAL_VLLM_PORT} already serves a model; refusing unknown state." >&2
    return 1
  fi
  echo "Starting evaluation vLLM on physical GPUs ${EVAL_VLLM_GPUS}; model=${model_path}; log=${log}"
  CUDA_VISIBLE_DEVICES="${EVAL_VLLM_GPUS}" \
  setsid nice -n 5 "${VLLM}" serve "${model_path}" \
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
    --port "${EVAL_VLLM_PORT}" \
    >"${log}" 2>&1 &
  VLLM_PID=$!
  echo "${VLLM_PID}" > "${EVAL_RUN_ROOT}/${tag}_vllm.pid"
  echo "${VLLM_PID}" > "${VLLM_PID_FILE}"
  wait_for_url \
    "${EVAL_API_BASE}/models" \
    "${VLLM_PID}" \
    "${log}" \
    "evaluation vLLM"
}

run_official_eval500() {
  local step=$1
  local checkpoint="${CHECKPOINT_ROOT}/global_step_${step}"
  local model="${checkpoint}/actor/huggingface"
  if [[ "${step}" == "0" ]]; then
    checkpoint="initial_model:${MODEL_PATH}"
    model="${MODEL_PATH}"
  fi
  local tag=step${step}
  local out="${EVAL_RUN_ROOT}/${tag}"
  local attempt eval_status summary_status bridge_status
  if [[ ! -f "${model}/config.json" ]]; then
    echo "Evaluation checkpoint is incomplete: ${model}" >&2
    return 1
  fi
  mkdir -p "${out}" "${EVAL_RAY_TMP}"
  export OPENAI_API_KEY=EMPTY
  export OPENAI_API_BASE="${EVAL_API_BASE}"
  export RAY_TMPDIR="${EVAL_RAY_TMP}"
  for attempt in $(seq 1 "${EVAL_MAX_ATTEMPTS}"); do
    write_phase official_eval500 "${step}" "attempt_${attempt}"
    {
      echo
      echo "===== step=${step} official500 attempt=${attempt}/${EVAL_MAX_ATTEMPTS} utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
    } | tee -a "${out}/eval.log"

    set +e
    start_vllm "${model}" "${tag}_attempt${attempt}"
    eval_status=$?
    if (( eval_status == 0 )); then
      if phase_bridge_enabled && training_server_ready; then
        stop_training_server
      fi
      echo "Official ActiveVLN evaluation: step=${step}, episodes=${EVAL_EPISODES}, attempt=${attempt}, GPUs Habitat=${EVAL_HABITAT_GPUS}, vLLM=${EVAL_VLLM_GPUS}" | tee -a "${out}/eval.log"
      CUDA_VISIBLE_DEVICES="${EVAL_HABITAT_GPUS}" \
      nice -n 5 "${SERVER_PYTHON}" eval/vlnce/eval_vlnce.py \
        --exp-config "${OFFICIAL_CONFIG}" \
        --split-num "${EVAL_CHUNKS}" \
        --result-path "${out}" \
        --action-space r2r \
        --max-turns 120 \
        --max-episodes "${EVAL_EPISODES}" \
        --subset-seed "${SEED}" \
        --generation-seed "${SEED}" \
        --episode-ids-file "${EPISODE_IDS}" \
        --simulator-gpu-ids 0,1 \
        --disable-topdown-map \
        2>&1 | tee -a "${out}/eval.log"
      eval_status=${PIPESTATUS[0]}
    fi
    summary_status=1
    if (( eval_status == 0 )); then
      "${SERVER_PYTHON}" tools/rbs/summarize_official_eval.py \
        --result-path "${out}" \
        --expected-episodes "${EVAL_EPISODES}" \
        --episode-ids-file "${EPISODE_IDS}" \
        --output "${out}/metrics.json" \
        2>&1 | tee -a "${out}/metrics.log"
      summary_status=${PIPESTATUS[0]}
    fi

    # Start our next training-side Habitat service while evaluation vLLM still
    # owns 2,3. This closes the only long train/eval vacancy without using an
    # idle reservation process. On a successful non-final evaluation, vLLM is
    # kept until run_train_stage is ready to replace it with the learner.
    bridge_status=0
    if phase_bridge_enabled && (( step < CONTROLLER_FINAL_STEP )); then
      if ! training_server_ready; then
        start_training_server "eval_bridge_${tag}_attempt${attempt}"
        bridge_status=$?
      fi
    fi
    if (( eval_status != 0 || summary_status != 0 || bridge_status != 0 )) \
      || ! phase_bridge_enabled \
      || (( step >= CONTROLLER_FINAL_STEP )); then
      stop_vllm
    fi
    set -e

    if (( eval_status == 0 && summary_status == 0 && bridge_status == 0 )); then
      write_phase official_eval500 "${step}" complete
      return 0
    fi
    echo "Official500 attempt ${attempt}/${EVAL_MAX_ATTEMPTS} failed: eval_status=${eval_status}, summary_status=${summary_status}. Completed atomic episode files are retained and will be skipped on retry." | tee -a "${out}/eval.log"
    if (( attempt < EVAL_MAX_ATTEMPTS )); then
      sleep 15
    fi
  done
  write_phase official_eval500 "${step}" failed_checkpoint_preserved
  echo "Official500 failed after ${EVAL_MAX_ATTEMPTS} attempts. Checkpoint ${checkpoint} is preserved; best selection and pruning were not run." >&2
  return 1
}

update_best_step() {
  local step=$1
  "${SERVER_PYTHON}" - \
    "${CHECKPOINT_ROOT}" \
    "${EVAL_RUN_ROOT}" \
    "$step" \
    "${MODEL_PATH}" \
    "${BEST_MIN_STEP}" <<'PY'
import json
import os
import pathlib
import sys

checkpoint_root = pathlib.Path(sys.argv[1])
eval_root = pathlib.Path(sys.argv[2])
step = int(sys.argv[3])
initial_model = pathlib.Path(sys.argv[4]).resolve()
best_min_step = int(sys.argv[5])
metric_path = eval_root / f"step{step}" / "metrics.json"
metrics = json.loads(metric_path.read_text())
state_path = checkpoint_root / "best_official500.json"
old = json.loads(state_path.read_text()) if state_path.exists() else None
if old is not None and int(old.get("step", -1)) < best_min_step:
    old = None

def rank(row):
    metrics = row["metrics"]
    return (
        float(metrics["sr"]),
        float(metrics["spl"]),
        -float(metrics["distance_to_goal"]),
    )

current = {
    "step": step,
    "protocol": "official ActiveVLN eval_vlnce.py",
    "episode_ids": str(eval_root / "eval_episode_ids.json"),
    "checkpoint": (
        str(initial_model)
        if step == 0
        else str(checkpoint_root / f"global_step_{step}" / "actor" / "huggingface")
    ),
    "training_checkpoint": (
        None
        if step == 0
        else str(checkpoint_root / f"global_step_{step}")
    ),
    "metrics": metrics,
}
best = current if old is None or rank(current) > rank(old) else old
temporary = state_path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(best, indent=2, sort_keys=True) + "\n")
os.replace(temporary, state_path)
link = checkpoint_root / "best_checkpoint"
temporary_link = checkpoint_root / ".best_checkpoint.tmp"
try:
    temporary_link.unlink()
except FileNotFoundError:
    pass
if int(best["step"]) == 0:
    temporary_link.symlink_to(initial_model)
elif best.get("training_checkpoint"):
    temporary_link.symlink_to(best["training_checkpoint"])
else:
    temporary_link.symlink_to(f"global_step_{best['step']}")
os.replace(temporary_link, link)
print(json.dumps({"current": current, "best": best}, sort_keys=True))
PY
}

prune_checkpoints() {
  if [[ "${KEEP_ALL_RUN_CHECKPOINTS:-0}" == "1" ]]; then
    echo "Preserving all checkpoints in this run: ${CHECKPOINT_ROOT}"
    return
  fi
  local current_step=$1
  local final=$2
  local best_step checkpoint
  best_step=$("${SERVER_PYTHON}" - "${CHECKPOINT_ROOT}/best_official500.json" <<'PY'
import json
import sys
print(int(json.load(open(sys.argv[1]))["step"]))
PY
)
  while IFS= read -r checkpoint; do
    [[ -n "${checkpoint}" ]] || continue
    local name step
    name=$(basename "${checkpoint}")
    step=${name#global_step_}
    if [[ "${step}" == "${best_step}" ]]; then
      continue
    fi
    if [[ "${final}" != "true" && "${step}" == "${current_step}" ]]; then
      continue
    fi
    case "${checkpoint}" in
      "${CHECKPOINT_ROOT}"/global_step_[0-9]*) ;;
      *)
        echo "Refusing unsafe checkpoint deletion path: ${checkpoint}" >&2
        exit 1
        ;;
    esac
    echo "Deleting non-best, non-resume checkpoint after official evaluation:"
    du -sh "${checkpoint}" || true
    echo "exact_path=${checkpoint}"
    "${SERVER_PYTHON}" - "${checkpoint}" "${CHECKPOINT_ROOT}" <<'PY'
import pathlib
import shutil
import sys

path = pathlib.Path(sys.argv[1]).resolve()
root = pathlib.Path(sys.argv[2]).resolve()
allowed = pathlib.Path("/userdata/chenkq").resolve()
if (
    allowed not in path.parents
    or path.parent != root
    or not path.name.startswith("global_step_")
    or not path.name.removeprefix("global_step_").isdigit()
):
    raise RuntimeError(f"refusing unsafe checkpoint deletion: {path}")
shutil.rmtree(path)
print(f"deleted exact checkpoint tree: {path}")
PY
  done < <(
    find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d \
      -name 'global_step_*' -print | sort -V
  )
}

run_train_stage() {
  local target=$1
  local resume=$2
  write_phase training "${target}" starting
  if training_server_ready; then
    echo "Reusing exact bridged training Habitat server PGID=${TRAIN_SERVER_PID} for target step ${target}."
  else
    start_training_server "to${target}"
  fi
  # In staged bridge mode, evaluation vLLM deliberately remains alive until
  # the learner is ready to take 2,3. Stop only that exact owned process group.
  if [[ "${GPU_PHASE_BRIDGE_MODE}" == "1" \
     && -n "${VLLM_PID:-}" ]] \
     && kill -0 "${VLLM_PID}" 2>/dev/null; then
    stop_vllm
  fi
  assert_rcr_idle_pair "${TRAINER_GPUS}"
  export RAY_TMPDIR="${TRAIN_RAY_TMP}"
  CUDA_VISIBLE_DEVICES="${TRAINER_GPUS}" \
  EXPECTED_TRAINER_GPUS="${TRAINER_GPUS}" \
  RUN_TAG="${RUN_TAG}" \
  EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
  LOG_ROOT="${LOG_ROOT}" \
  RUN_DIR="${RUN_DIR}" \
  MODEL_PATH="${MODEL_PATH}" \
  TRAIN_PARQUET="${TRAIN_PARQUET}" \
  VAL_PARQUET="${VAL_PARQUET}" \
  SERVER_URL="${TRAIN_SERVER_URL}" \
  FULL_TRAINING_STEPS="${FULL_TRAINING_STEPS}" \
  RUN_UNTIL_STEP="${target}" \
  SAVE_FREQ="${SAVE_FREQ}" \
  CHECKPOINT_SAVE_STEPS="${CHECKPOINT_SAVE_STEPS}" \
  MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP}" \
  MAX_CRITIC_CKPT_TO_KEEP="${MAX_CRITIC_CKPT_TO_KEEP}" \
  RESUME_FROM_PATH="${resume}" \
  DUAL_FRONTIER_ENABLE="${DUAL_FRONTIER_ENABLE}" \
  LENGTH_FRONTIER_MODE="${LENGTH_FRONTIER_MODE}" \
  DUAL_STATE_COMPLETION_ENABLE="${DUAL_STATE_COMPLETION_ENABLE}" \
  STRUCTURAL_ADAPTIVE_PHASE_MODE="${STRUCTURAL_ADAPTIVE_PHASE_MODE}" \
  COMPLETION_FRESH_AGE_MIN="${COMPLETION_FRESH_AGE_MIN:-1}" \
  COMPLETION_FRESH_AGE_MAX="${COMPLETION_FRESH_AGE_MAX:-3}" \
  bash scripts/run_activevln_counterfactual_rbs_grpo.sh
  if ! phase_bridge_enabled; then
    stop_training_server
  fi
  write_phase training "${target}" complete
  if ! phase_bridge_enabled; then
    sleep 10
  fi
  nvidia-smi
}

run_residual_credit_smoke() {
  local smoke_name=${EXPERIMENT_NAME}_smoke
  local smoke_dir=${LOG_ROOT}/${smoke_name}
  local target resume_from=
  write_phase smoke 12 starting
  for target in 6 12; do
    start_training_server smoke
    assert_rcr_idle_pair "${TRAINER_GPUS}"
    CUDA_VISIBLE_DEVICES="${TRAINER_GPUS}" EXPECTED_TRAINER_GPUS="${TRAINER_GPUS}" \
      RUN_TAG="${RUN_TAG}_smoke" EXPERIMENT_NAME="${smoke_name}" \
      LOG_ROOT="${LOG_ROOT}" RUN_DIR="${smoke_dir}" \
      MODEL_PATH="${MODEL_PATH}" TRAIN_PARQUET="${TRAIN_PARQUET}" VAL_PARQUET="${VAL_PARQUET}" \
      SERVER_URL="${TRAIN_SERVER_URL}" FULL_TRAINING_STEPS="${FULL_TRAINING_STEPS}" \
      RUN_UNTIL_STEP="${target}" SAVE_FREQ=6 RESUME_FROM_PATH="${resume_from}" \
      RAY_TMPDIR="${SMOKE_RAY_TMP}" \
      bash scripts/run_activevln_counterfactual_rbs_grpo.sh
    stop_training_server
    resume_from=${smoke_dir}/checkpoints/global_step_${target}
    "${TRAIN_PYTHON}" tools/rbs/validate_residual_credit_smoke.py \
      --run-dir "${smoke_dir}" --step "${target}"
  done
  # Keep small evidence/logs for auditing. Only this run's two temporary full
  # training checkpoints are removed, after reporting exact paths and sizes.
  for target in 6 12; do
    local disposable=${smoke_dir}/checkpoints/global_step_${target}
    echo "Validated RCR smoke; removing temporary checkpoint only: ${disposable}"
    du -sh "${disposable}"
    "${TRAIN_PYTHON}" - "${smoke_dir}" "${disposable}" <<'PY'
import pathlib, shutil, sys
root = pathlib.Path(sys.argv[1]).resolve()
path = pathlib.Path(sys.argv[2])
if (not str(root).startswith('/userdata/chenkq/') or not root.name.endswith('_smoke')
        or path.is_symlink() or path.resolve().parent != root / 'checkpoints'
        or path.name not in {'global_step_6', 'global_step_12'}):
    raise RuntimeError(f'unsafe smoke checkpoint cleanup: {path}')
shutil.rmtree(path)
PY
  done
  write_phase smoke 12 complete
}

run_smoke() {
  if [[ "${RESIDUAL_CREDIT_ENABLE}" == "1" ]]; then
    run_residual_credit_smoke
    return
  fi
  local smoke_name=${EXPERIMENT_NAME}_smoke
  local smoke_dir=${LOG_ROOT}/${smoke_name}
  local smoke_target=1
  local smoke_resume=
  local smoke_log=
  local reuse_complete_smoke=0
  if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
    # Candidate maturity, alternating rank ownership, and the requirement that
    # the current rank also contain a 0/4 target make one exact trigger step
    # data-dependent. Six steps provide two mature-rank opportunities.
    smoke_target=6
    if [[ "${RISK_SET_FLOW_ENABLE}" == "1" ]]; then
      # The production V16 controller has a ten-step evidence window.  Its
      # first decision is made after step 10 and can only affect a later
      # precommitted actor group.  A six-step smoke can validate the flow loss
      # but can never exercise that sampler path, so its old trial gate was
      # logically impossible.  Step 12 is the first deterministic seeded
      # opportunity that covers both sides without changing production
      # controller hyperparameters.
      smoke_target=12
    fi
    smoke_log=${smoke_dir}/train_step0_to${smoke_target}.log
    if [[ ! -f "${smoke_log}" \
       && "${RISK_SET_FLOW_ENABLE}" == "1" \
       && "${smoke_target}" == "12" \
       && -f "${smoke_dir}/train_resume_step6_to12.log" ]]; then
      smoke_log=${smoke_dir}/train_resume_step6_to12.log
    fi
    # A smoke may finish training and then be stopped by a post-run evidence
    # gate.  Revalidate that complete immutable artifact instead of spending
    # another GPU run merely to obtain a different stochastic AMR outcome.
    if [[ -f "${smoke_log}" ]] \
      && [[ -f "${smoke_dir}/checkpoints/rollout.jsonl" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/data.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/actor/model_world_size_2_rank_0.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/actor/model_world_size_2_rank_1.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/actor/optim_world_size_2_rank_0.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/actor/optim_world_size_2_rank_1.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/actor/extra_state_world_size_2_rank_0.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/actor/extra_state_world_size_2_rank_1.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/actor/huggingface/config.json" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/length_frontier.pt" ]] \
      && { [[ "${RBS_TRAINING_ENABLE}" != "1" ]] \
        || { [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/method_state/amr_rank0.pt" ]] \
          && [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/method_state/amr_rank1.pt" ]]; }; } \
      && { [[ "${PAC_ANCHOR_ENABLE}" != "1" ]] \
        || [[ "${LENGTH_FRONTIER_MODE}" != "pac_v1" \
            && "${LENGTH_FRONTIER_MODE}" != "uplift_anchor_v5" \
            && "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" ]] \
        || [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/pac_anchor.pt" ]]; } \
      && { [[ "${RISK_SET_FLOW_ENABLE}" != "1" ]] \
        || [[ -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/risk_set_flow.pt" ]]; }; then
      reuse_complete_smoke=1
      echo "Revalidating complete smoke artifact after a post-run gate failure: ${smoke_dir}"
    # A complete six-step V16 flow-loss preflight predates the sampler-control
    # boundary.  Resume it rather than repeating those expensive updates.
    elif [[ "${RISK_SET_FLOW_ENABLE}" == "1" ]] \
      && [[ "${smoke_target}" == "12" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_6/data.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_6/length_frontier.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_6/risk_set_flow.pt" ]]; then
      smoke_resume=${smoke_dir}/checkpoints/global_step_6
      echo "Resuming V16 smoke from exact step-6 flow checkpoint: ${smoke_resume}"
    # A deliberately stopped four-step preflight is resumable. Reusing it also
    # verifies restoration of model/optimizer/dataloader/frontier/AMR state.
    elif [[ -f "${smoke_dir}/checkpoints/global_step_4/data.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_4/length_frontier.pt" ]] \
      && { [[ "${RBS_TRAINING_ENABLE}" != "1" ]] \
        || { [[ -f "${smoke_dir}/checkpoints/global_step_4/method_state/amr_rank0.pt" ]] \
          && [[ -f "${smoke_dir}/checkpoints/global_step_4/method_state/amr_rank1.pt" ]]; }; } \
      && { [[ "${RISK_SET_FLOW_ENABLE}" != "1" ]] \
        || [[ -f "${smoke_dir}/checkpoints/global_step_4/risk_set_flow.pt" ]]; }; then
      smoke_resume=${smoke_dir}/checkpoints/global_step_4
      echo "Resuming dual-frontier smoke from exact step-4 preflight: ${smoke_resume}"
    fi
  fi
  write_phase smoke "${smoke_target}" starting
  if [[ "${reuse_complete_smoke}" != "1" ]]; then
    start_training_server smoke
    # Smoke-only evidence thresholds: the production run keeps its configured
    # 8-group / 2-mixed gate, while this short preflight opens one real direct
    # intervention as soon as a mixed reference exists.  The gradient guard is
    # therefore exercised even if every stochastic AMR retry happens to be 0/4.
    CUDA_VISIBLE_DEVICES="${TRAINER_GPUS}" \
    EXPECTED_TRAINER_GPUS="${TRAINER_GPUS}" \
    RUN_TAG="${RUN_TAG}_smoke" \
    EXPERIMENT_NAME="${smoke_name}" \
    LOG_ROOT="${LOG_ROOT}" \
    RUN_DIR="${smoke_dir}" \
    MODEL_PATH="${MODEL_PATH}" \
    TRAIN_PARQUET="${TRAIN_PARQUET}" \
    VAL_PARQUET="${VAL_PARQUET}" \
    SERVER_URL="${TRAIN_SERVER_URL}" \
    FULL_TRAINING_STEPS="${FULL_TRAINING_STEPS}" \
    RUN_UNTIL_STEP="${smoke_target}" \
    SAVE_FREQ="${smoke_target}" \
    RESUME_FROM_PATH="${smoke_resume}" \
    DUAL_FRONTIER_ENABLE="${DUAL_FRONTIER_ENABLE}" \
    LENGTH_FRONTIER_MODE="${LENGTH_FRONTIER_MODE}" \
    DUAL_STATE_COMPLETION_ENABLE="${DUAL_STATE_COMPLETION_ENABLE}" \
    STRUCTURAL_ADAPTIVE_PHASE_MODE="${STRUCTURAL_ADAPTIVE_PHASE_MODE}" \
    CONSTRAINED_MIN_GROUPS=$([[ "${LENGTH_FRONTIER_MODE}" == "constrained_v4" ]] && echo 1 || echo "${CONSTRAINED_MIN_GROUPS:-8}") \
    CONSTRAINED_MIN_MIXED_GROUPS=$([[ "${LENGTH_FRONTIER_MODE}" == "constrained_v4" ]] && echo 1 || echo "${CONSTRAINED_MIN_MIXED_GROUPS:-2}") \
    RBS_MIN_PROGRESS_M=0.0 \
    RBS_SUCCESS_DISTANCE=0.0 \
    RBS_NEAR_BEST_TOLERANCE_M=1.0 \
    RBS_DISTANCE_TIE_TOLERANCE_M=1.0 \
    RBS_MIN_REMAINING_ACTIONS=1 \
    RBS_MIN_REMAINING_TURNS=1 \
    FRONTIER_GRADIENT_GUARD_START_STEP=$([[ "${FRONTIER_GRADIENT_GUARD_ENABLE}" == "1" ]] && echo 1 || echo "${FRONTIER_GRADIENT_GUARD_START_STEP}") \
    FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP=$([[ "${FRONTIER_GRADIENT_GUARD_ENABLE}" == "1" ]] && echo 1 || echo "${FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP}") \
	    LENGTH_FRONTIER_WARMUP_STEPS_OVERRIDE=$([[ "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ]] && echo 0 || echo "") \
	    RISK_SET_FLOW_WARMUP_STEPS=$([[ "${RISK_SET_FLOW_ENABLE}" == "1" ]] && echo 0 || echo "${RISK_SET_FLOW_WARMUP_STEPS:-0}") \
	    PAC_ANCHOR_WARMUP_STEPS=$([[ "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ]] && echo 0 || echo "${PAC_ANCHOR_WARMUP_STEPS:-2}") \
	    PAC_ANCHOR_MIN_AGE_STEPS=$([[ "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ]] && echo 2 || echo "${PAC_ANCHOR_MIN_AGE_STEPS:-5}") \
	    PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS=$([[ "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ]] && echo 2 || echo "${PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS:-5}") \
	    RAY_TMPDIR="${SMOKE_RAY_TMP}" \
    bash scripts/run_activevln_counterfactual_rbs_grpo.sh
    stop_training_server
    smoke_log=${smoke_dir}/train_step0_to${smoke_target}.log
    if [[ -n "${smoke_resume}" ]]; then
      local smoke_resume_step
      smoke_resume_step=${smoke_resume##*/global_step_}
      smoke_log=${smoke_dir}/train_resume_step${smoke_resume_step}_to${smoke_target}.log
    fi
  fi
  if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
    if [[ "${RBS_TRAINING_ENABLE}" == "1" ]]; then
      if ! grep -aqE '(\[AMR\]|\[Dual-State AMR\]) result .*K=[0-4]/4' "${smoke_log}"; then
        echo "Smoke did not exercise a delayed four-new AMR group." >&2
        exit 1
      fi
      "${TRAIN_PYTHON}" tools/rbs/validate_amr_smoke.py \
        --rollout "${smoke_dir}/checkpoints/rollout.jsonl" \
        --queue navigation \
        --rollout-n 4
    fi
    if [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/length_frontier.pt" ]] \
      || { [[ "${RBS_TRAINING_ENABLE}" == "1" ]] \
        && { [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/method_state/amr_rank0.pt" ]] \
          || [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/method_state/amr_rank1.pt" ]]; }; }; then
      echo "Smoke checkpoint lacks resumable dual-frontier state." >&2
      exit 1
    fi
    if [[ "${PAC_ANCHOR_ENABLE}" == "1" \
       && ( "${LENGTH_FRONTIER_MODE}" == "pac_v1" \
       || "${LENGTH_FRONTIER_MODE}" == "uplift_anchor_v5" \
       || "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ) ]] \
      && [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/pac_anchor.pt" ]]; then
      echo "PAC smoke checkpoint lacks anchor-memory state." >&2
      exit 1
    fi
    if [[ "${PAC_ANCHOR_ENABLE}" == "1" \
       && ( "${LENGTH_FRONTIER_MODE}" == "pac_v1" \
       || "${LENGTH_FRONTIER_MODE}" == "uplift_anchor_v5" \
       || "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ) ]]; then
      "${TRAIN_PYTHON}" - \
        "${smoke_dir}/checkpoints/global_step_${smoke_target}/pac_anchor.pt" \
        "${smoke_dir}/checkpoints/pac_mechanism.jsonl" <<'PY'
import json
import pathlib
import sys

import torch

state_path = pathlib.Path(sys.argv[1])
log_path = pathlib.Path(sys.argv[2])
state = torch.load(state_path, map_location="cpu", weights_only=False)
if state.get("schema_version") != "activevln.pac_anchor.stratified_age_gated_route_cvar_v4":
    raise RuntimeError(f"unexpected PAC schema: {state.get('schema_version')}")
if not state.get("anchors"):
    raise RuntimeError("PAC smoke never collected a successful route anchor")
if int(state.get("total_constraint_forwards", 0)) <= 0:
    raise RuntimeError("PAC smoke never entered the rank-synchronous constraint forward")
if not log_path.is_file():
    raise RuntimeError(f"PAC mechanism evidence log is missing: {log_path}")
rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
active_rows = [row for row in rows if row.get("attachment", {}).get("active")]
if not active_rows:
    raise RuntimeError("PAC mechanism log contains no active anchor attachment")
if not all(
    int(row["attachment"].get("selected_age_steps", -1))
    >= int(state["config"]["min_anchor_age_steps"])
    for row in active_rows
):
    raise RuntimeError("PAC smoke selected a fresh, non-mature anchor")
print(
    "PAC smoke guard exercised:",
    json.dumps(
        {
            "anchors": len(state["anchors"]),
            "constraint_forwards": state["total_constraint_forwards"],
            "nonzero_updates": state["total_constraint_updates"],
            "mechanism_rows": len(rows),
        },
        sort_keys=True,
    ),
)
PY
    fi
    if [[ "${RISK_SET_FLOW_ENABLE}" == "1" ]]; then
      if [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/risk_set_flow.pt" ]] \
        || [[ ! -s "${smoke_dir}/checkpoints/risk_set_flow_evidence.jsonl" ]]; then
        echo "V16 smoke lacks resumable risk-set-flow state/evidence." >&2
        exit 1
      fi
      "${TRAIN_PYTHON}" - \
        "${smoke_dir}/checkpoints/global_step_${smoke_target}/risk_set_flow.pt" \
        "${smoke_dir}/checkpoints/risk_set_flow_evidence.jsonl" \
        "${smoke_target}" \
        "${smoke_dir}/checkpoints/global_step_${smoke_target}/length_frontier.pt" \
        "${MOVING_OPTIMISTIC_LEASE:-0}" <<'PY'
import json
import pathlib
import sys

import torch

state_path = pathlib.Path(sys.argv[1])
evidence_path = pathlib.Path(sys.argv[2])
target = int(sys.argv[3])
frontier_path = pathlib.Path(sys.argv[4])
optimistic_lease = bool(int(sys.argv[5]))
state = torch.load(state_path, map_location="cpu", weights_only=False)
if state.get("schema_version") != "activevln.risk_set_flow.group_conditional_local_horizon_v3":
    raise RuntimeError(f"unexpected risk-set-flow schema: {state.get('schema_version')}")
if int(state.get("last_applied_step", -1)) != target:
    raise RuntimeError(
        f"risk-set-flow state stopped at {state.get('last_applied_step')}, expected {target}"
    )
if not state.get("stats"):
    raise RuntimeError("risk-set-flow smoke collected no reference statistics")
frontier_state = torch.load(
    frontier_path, map_location="cpu", weights_only=False
)
expected_frontier_schema = (
    "activevln.length_frontier.residual_flow_v16_fast_acquisition"
    if optimistic_lease
    else "activevln.length_frontier.residual_flow_v16"
)
if frontier_state.get("schema_version") != expected_frontier_schema:
    raise RuntimeError(
        "unexpected residual-flow sampler schema: "
        f"{frontier_state.get('schema_version')} != {expected_frontier_schema}"
    )
rows = [
    json.loads(line)
    for line in evidence_path.read_text().splitlines()
    if line.strip()
]
if len(rows) != target or not all(
    row.get("residual", {}).get("temporal_firewall") is True
    and int(row.get("residual", {}).get("actor_group_size", -1)) == 4
    and row.get("metrics", {}).get("risk_set_flow/history_sampling_only") == 1.0
    and row.get("metrics", {}).get("risk_set_flow/group_conditional_credit") == 1.0
    for row in rows
):
    raise RuntimeError(
        "risk-set-flow smoke violated history/actor separation or fixed-G4 evidence"
    )
trials = [
    group
    for row in rows
    for group in row.get("groups", [])
    if group.get("frontier_role") == "moving_frontier_trial"
]
if not trials:
    raise RuntimeError("V16 smoke never exercised a precommitted training trial")
if optimistic_lease and len(trials) < 2:
    raise RuntimeError("V16 fast-acquisition smoke did not open its UCB lease")
if not all(
    group.get("actor_signal", {}).get("precommitted_fixed_g4") is True
    and int(group.get("actor_signal", {}).get("dynamic_resample_rounds", -1)) == 0
    for group in trials
):
    raise RuntimeError("V16 smoke trial was outcome-selected or dynamically replaced")
route_edges = [
    edge
    for row in rows
    for group in row.get("groups", [])
    for edge in group.get("edges", [])
]
trained_route_edges = [edge for edge in route_edges if edge.get("trained")]
if not trained_route_edges:
    raise RuntimeError("V16 smoke produced no group-conditional route credit")
if not all(
    0.0 < float(edge.get("group_risk_coverage", 0.0)) <= 1.0
    and 0.0 < float(edge.get("group_balance", 0.0)) <= 1.0
    and int(edge.get("failure_horizon_turns", -1)) >= 0
    for edge in trained_route_edges
):
    raise RuntimeError("V16 smoke lacks support-aware/local-horizon route evidence")
print(
    "V16 risk-set smoke exercised:",
    json.dumps(
        {
            "steps": len(rows),
            "reference_edges": len(state["stats"]),
            "precommitted_trials": len(trials),
            "trained_route_edges": len(trained_route_edges),
            "truncated_failure_branches": sum(
                int(edge.get("truncated_failure_branches", 0))
                for edge in trained_route_edges
            ),
        },
        sort_keys=True,
    ),
)
PY
    fi
    if [[ "${STRUCTURAL_ADAPTIVE_PHASE_ENABLE}" == "1" ]]; then
      "${TRAIN_PYTHON}" - \
        "${smoke_dir}/checkpoints/global_step_${smoke_target}/length_frontier.pt" \
        "${smoke_dir}/checkpoints/structural_milestone_evidence.jsonl" \
        "${smoke_dir}/checkpoints/structural_gradient_evidence.jsonl" \
        "${STRUCTURAL_ADAPTIVE_PHASE_MODE}" <<'PY'
import json
import pathlib
import sys

import torch

frontier_path = pathlib.Path(sys.argv[1])
evidence_path = pathlib.Path(sys.argv[2])
projection_path = pathlib.Path(sys.argv[3])
mode = sys.argv[4]
state = torch.load(frontier_path, map_location="cpu", weights_only=False)
state_key = (
    "adaptive_structural_energy_state"
    if mode == "task_energy_deficit"
    else "adaptive_structural_phase_state"
)
phase = state.get(state_key) or {}
if phase.get("phase") != "acquire":
    raise RuntimeError(f"adaptive smoke did not preserve V6 acquisition: {phase}")
if projection_path.exists():
    raise RuntimeError(
        f"adaptive no-projection run unexpectedly wrote {projection_path}"
    )
if not evidence_path.is_file():
    raise RuntimeError(f"adaptive structural evidence is missing: {evidence_path}")
rows = [
    json.loads(line)
    for line in evidence_path.read_text().splitlines()
    if line.strip()
]
if not rows:
    raise RuntimeError("adaptive structural smoke produced no evidence rows")
for row in rows:
    metrics = row.get("metrics", {})
    if metrics.get("structural_milestone/adaptive_phase_enabled") != 1.0:
        raise RuntimeError(f"adaptive phase flag missing: {row}")
    if metrics.get("structural_milestone/adaptive_phase_active") != 0.0:
        raise RuntimeError(f"structural actor credit activated during smoke: {row}")
    if metrics.get("structural_milestone/adaptive_phase_scale") != 0.0:
        raise RuntimeError(f"nonzero early adaptive structural scale: {row}")
    if metrics.get("structural_milestone/effective_lambda") != 0.0:
        raise RuntimeError(f"nonzero early structural lambda: {row}")
    if metrics.get("structural_milestone/applied_actor_tokens") != 0.0:
        raise RuntimeError(f"early structural tokens entered actor loss: {row}")
print(
    "Adaptive V6 acquisition smoke exercised:",
    json.dumps(
        {
            "rows": len(rows),
            "phase": phase.get("phase"),
            "mode": mode,
            "projection_log": False,
        },
        sort_keys=True,
    ),
)
PY
    fi
    if [[ "${FRONTIER_GRADIENT_GUARD_ENABLE}" == "1" ]]; then
      "${TRAIN_PYTHON}" - \
        "${smoke_dir}/checkpoints/frontier_gradient_evidence.jsonl" <<'PY'
import json
import math
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file():
    raise RuntimeError(f"frontier gradient evidence is missing: {path}")
rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
active = [
    row for row in rows
    if row.get("metrics", {}).get("actor/frontier_guard_active", 0.0) > 0.0
]
if not active:
    raise RuntimeError("frontier gradient guard was never active in smoke")
if not any(
    row["metrics"].get("frontier_guard/intervention_tokens", 0.0) > 0.0
    for row in active
):
    raise RuntimeError("smoke produced no Frontier/AMR intervention tokens")
for row in active:
    metrics = row["metrics"]
    finite = metrics.get("actor/frontier_guard_grad_finite")
    if finite is not None and finite != 1.0:
        raise RuntimeError(f"non-finite frontier gradient evidence: {row}")
    for key, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise RuntimeError(f"non-finite {key}: {value}")
print(
    "Frontier gradient smoke guard exercised:",
    json.dumps(
        {
            "rows": len(rows),
            "active_rows": len(active),
            "projection_rows": sum(
                row["metrics"].get(
                    "actor/frontier_guard_grad_projection_applied", 0.0
                ) > 0.0
                for row in active
            ),
        },
        sort_keys=True,
    ),
)
PY
    fi
    if [[ "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" == "1" ]]; then
      "${TRAIN_PYTHON}" - \
        "${smoke_dir}/checkpoints/structural_gradient_evidence.jsonl" <<'PY'
import json
import math
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file():
    raise RuntimeError(f"structural gradient evidence is missing: {path}")
rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
active = [
    row for row in rows
    if row.get("metrics", {}).get("actor/structural_gradient_active", 0.0) > 0.0
]
if not active:
    raise RuntimeError("lifecycle structural gradient was never active in smoke")
if not any(
    row["metrics"].get("actor/structural_gradient_tokens", 0.0) > 0.0
    for row in active
):
    raise RuntimeError("structural smoke produced no credited actor tokens")
for row in active:
    metrics = row["metrics"]
    active_micro_batches = metrics.get(
        "actor/structural_gradient_active_micro_batches"
    )
    skipped_micro_batches = metrics.get(
        "actor/structural_gradient_skipped_micro_batches"
    )
    if active_micro_batches is None or skipped_micro_batches is None:
        raise RuntimeError(
            f"structural sparse-pass evidence is missing: {row}"
        )
    if active_micro_batches <= 0.0 or skipped_micro_batches < 0.0:
        raise RuntimeError(
            f"invalid structural sparse-pass counts: {row}"
        )
    if metrics.get("actor/structural_grad_finite") != 1.0:
        raise RuntimeError(f"non-finite structural gradient evidence: {row}")
    final_dot = metrics.get("actor/structural_grad_final_primary_dot")
    if final_dot is not None and final_dot < -1.0e-6:
        raise RuntimeError(
            f"structural update opposes the primary gradient after repair: {row}"
        )
    for key, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise RuntimeError(f"non-finite {key}: {value}")
print(
    "Lifecycle structural gradient smoke exercised:",
    json.dumps(
        {
            "rows": len(rows),
            "active_rows": len(active),
            "projection_rows": sum(
                row["metrics"].get(
                    "actor/structural_grad_projection_applied", 0.0
                ) > 0.0
                for row in active
            ),
            "active_micro_batches": sum(
                row["metrics"].get(
                    "actor/structural_gradient_active_micro_batches", 0.0
                )
                for row in active
            ),
            "skipped_micro_batches": sum(
                row["metrics"].get(
                    "actor/structural_gradient_skipped_micro_batches", 0.0
                )
                for row in active
            ),
        },
        sort_keys=True,
    ),
)
PY
    fi
  else
    if ! grep -aqE \
      '\[Counterfactual RBS\] eligible_initial_zero_groups=[1-9][0-9]*/' \
      "${smoke_log}"; then
      echo "Smoke did not exercise a C-RBS candidate." >&2
      exit 1
    fi
    if ! grep -aq '"strategy": "counterfactual_budget_preserving_rbs"' \
      "${smoke_dir}/checkpoints/rollout.jsonl"; then
      echo "Smoke rollout lacks C-RBS metadata." >&2
      exit 1
    fi
  fi
  if grep -aiqE \
    'Traceback|CUDA out of memory|DistBackendError|NCCL.*(WARN|error|timeout|failed|unhandled)|physical mismatch|model token context differs|entered policy loss' \
    "${smoke_log}"; then
    echo "Smoke log contains a safety failure." >&2
    exit 1
  fi
  echo "Smoke passed. Removing its exact temporary checkpoint/output tree:"
  du -sh "${smoke_dir}" || true
  echo "exact_path=${smoke_dir}"
  "${SERVER_PYTHON}" - "${smoke_dir}" <<'PY'
import pathlib
import shutil
import sys

path = pathlib.Path(sys.argv[1]).resolve()
allowed = pathlib.Path("/userdata/chenkq").resolve()
if allowed not in path.parents or "_smoke" not in path.name:
    raise RuntimeError(f"refusing unsafe smoke deletion: {path}")
shutil.rmtree(path)
print(f"deleted exact smoke tree: {path}")
PY
  write_phase smoke "${smoke_target}" complete
}

cd "${ROOT}"
mkdir -p \
  "${RUN_DIR}" \
  "${CHECKPOINT_ROOT}" \
  "${EVAL_RUN_ROOT}" \
  "${TMP_ROOT}" \
  "${TRAIN_SERVER_RAY_TMP}" \
  "${TRAIN_RAY_TMP}" \
  "${SMOKE_RAY_TMP}" \
  "${EVAL_RAY_TMP}"
# An exit-status file describes only a finished controller.  Remove a stale
# value before the new run publishes its first live phase, otherwise external
# monitors can falsely report that an active retry has already failed.
rm -f -- "${RUN_DIR}/controller_exit_status.txt"

for path in \
  "${TRAIN_PYTHON}" \
  "${SERVER_PYTHON}" \
  "${VLLM}" \
  "${MODEL_PATH}/config.json" \
  "${TRAIN_PARQUET}" \
  "${VAL_PARQUET}" \
  "${OFFICIAL_CONFIG}" \
  "${HABITAT_SIM_EXT}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required path: ${path}" >&2
    exit 1
  fi
done

resume=
resume_step=0
pending_resume_eval=0
if [[ -n "${CONTROLLER_RESUME_FROM_PATH}" ]]; then
  resume=$(readlink -f "${CONTROLLER_RESUME_FROM_PATH}")
  expected_checkpoint_root=$(readlink -f "${CHECKPOINT_ROOT}")
  if [[ "$(dirname "${resume}")" != "${expected_checkpoint_root}" ]]; then
    if [[ -z "${PROTECTED_EXTERNAL_RESUME_PATH}" ]] \
      || [[ "${resume}" != "$(readlink -f "${PROTECTED_EXTERNAL_RESUME_PATH}")" ]] \
      || [[ "${resume}" != /userdata/chenkq/* ]]; then
      echo "Controller resume checkpoint must belong to ${expected_checkpoint_root}, or exactly match the protected external fork path: ${resume}" >&2
      exit 1
    fi
    echo "Controller accepted protected external full-state fork: ${resume}"
  fi
  resume_step=${resume##*global_step_}
  if ! [[ "${resume_step}" =~ ^[0-9]+$ ]] \
    || (( resume_step <= 0 )) \
    || (( resume_step >= CONTROLLER_FINAL_STEP )) \
    || (( resume_step % SAVE_FREQ != 0 )); then
    echo "Controller resume step must be a non-final ${SAVE_FREQ}-step recovery checkpoint: ${resume_step}" >&2
    exit 1
  fi
  for path in \
    "${resume}/actor/model_world_size_2_rank_0.pt" \
    "${resume}/actor/model_world_size_2_rank_1.pt" \
    "${resume}/actor/optim_world_size_2_rank_0.pt" \
    "${resume}/actor/optim_world_size_2_rank_1.pt" \
    "${resume}/actor/extra_state_world_size_2_rank_0.pt" \
    "${resume}/actor/extra_state_world_size_2_rank_1.pt" \
    "${resume}/actor/huggingface/config.json" \
    "${resume}/data.pt"; do
    if [[ ! -f "${path}" ]]; then
      echo "Controller resume checkpoint is incomplete: ${path}" >&2
      exit 1
    fi
  done
  if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
    resume_method_paths=("${resume}/length_frontier.pt")
    if [[ "${RBS_TRAINING_ENABLE}" == "1" ]]; then
      resume_method_paths+=(
        "${resume}/method_state/amr_rank0.pt"
        "${resume}/method_state/amr_rank1.pt"
      )
    fi
    for path in "${resume_method_paths[@]}"; do
      if [[ ! -f "${path}" ]]; then
        echo "Controller resume method state is incomplete: ${path}" >&2
        exit 1
      fi
    done
    if [[ "${PAC_ANCHOR_ENABLE}" == "1" \
       && ( "${LENGTH_FRONTIER_MODE}" == "pac_v1" \
       || "${LENGTH_FRONTIER_MODE}" == "uplift_anchor_v5" \
       || "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ) \
       && ! -f "${resume}/pac_anchor.pt" ]]; then
      echo "Controller PAC resume state is incomplete: ${resume}/pac_anchor.pt" >&2
      exit 1
    fi
    if [[ "${RISK_SET_FLOW_ENABLE}" == "1" \
       && ! -f "${resume}/risk_set_flow.pt" ]]; then
      echo "Controller V16 resume state is incomplete: ${resume}/risk_set_flow.pt" >&2
      exit 1
    fi
  fi
  last_evaluated_step=${resume_step}
  while (( last_evaluated_step >= 0 )) \
    && [[ ! -f "${EVAL_RUN_ROOT}/step${last_evaluated_step}/metrics.json" ]]; do
    last_evaluated_step=$((last_evaluated_step - 50))
  done
  if [[ ! -f "${CHECKPOINT_ROOT}/best_official500.json" ]] \
    || (( last_evaluated_step < 0 )); then
    echo "Controller resume requires an earlier completed official evaluation and best-state record." >&2
    exit 1
  fi
  if (( last_evaluated_step < resume_step )); then
    if [[ "${CONTROLLER_RESUME_UNEVALUATED_STEP}" != "1" ]]; then
      echo "Resume step ${resume_step} has no completed official evaluation; set CONTROLLER_RESUME_UNEVALUATED_STEP=1 only to evaluate this intact checkpoint before further training." >&2
      exit 1
    fi
    pending_resume_eval=1
    echo "Validated intact unevaluated recovery step ${resume_step}; it will be evaluated before any further update. Latest completed official evaluation is step ${last_evaluated_step}."
  else
    echo "Validated controller recovery from step ${resume_step}; latest official evaluation is step ${last_evaluated_step}: ${resume}"
  fi
else
  if find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d \
    -name 'global_step_*' -print -quit | grep -q .; then
    echo "Formal run refuses an existing checkpoint tree: ${CHECKPOINT_ROOT}" >&2
    exit 1
  fi
  if [[ -e "${EVAL_RUN_ROOT}/step50/metrics.json" ]]; then
    echo "Formal run refuses existing evaluation results: ${EVAL_RUN_ROOT}" >&2
    exit 1
  fi
fi

"${TRAIN_PYTHON}" - "${VAL_PARQUET}" "${EPISODE_IDS}" "${resume_step}" "${EVAL_EPISODES}" <<'PY'
import json
import pathlib
import pyarrow.parquet as pq
import sys

table = pq.read_table(sys.argv[1], columns=["extra_info"])
ids = [int(row["episode_id"]) for row in table["extra_info"].to_pylist()]
expected = int(sys.argv[4])
if len(ids) != expected or len(set(ids)) != expected:
    raise RuntimeError(f"expected {expected} unique episode IDs, got {len(ids)}/{len(set(ids))}")
path = pathlib.Path(sys.argv[2])
resume_step = int(sys.argv[3])
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists():
    existing = json.loads(path.read_text())
    if existing != ids:
        raise RuntimeError(
            f"fixed official subset changed across controller recovery: {path}"
        )
    print(
        f"verified fixed official subset IDs for resume step {resume_step}: "
        f"{path} ({len(ids)} unique episodes)"
    )
else:
    if resume_step:
        raise RuntimeError(f"fixed official subset is missing during recovery: {path}")
    path.write_text(json.dumps(ids, indent=2) + "\n")
    print(f"fixed official subset IDs: {path} ({len(ids)} unique episodes)")
PY

# A controller may be interrupted after the immutable step-0 evaluation but
# before the first training stage starts.  Re-running the expensive smoke and
# the same 613 episodes adds no evidence.  Because this controller can only
# write step0 metrics after run_smoke has passed, the complete, mutually
# consistent step0 artifacts are a durable pre-training recovery boundary.
preflight_recovered=0
if [[ -z "${resume}" \
   && -f "${EVAL_RUN_ROOT}/step0/metrics.json" \
   && -f "${CHECKPOINT_ROOT}/best_official500.json" \
   && -L "${CHECKPOINT_ROOT}/best_checkpoint" ]]; then
  "${TRAIN_PYTHON}" - \
    "${EVAL_RUN_ROOT}/step0/metrics.json" \
    "${CHECKPOINT_ROOT}/best_official500.json" \
    "${EPISODE_IDS}" \
    "${MODEL_PATH}" \
    "${EVAL_EPISODES}" <<'PY'
import json
import pathlib
import sys

metrics_path = pathlib.Path(sys.argv[1])
best_path = pathlib.Path(sys.argv[2])
episode_ids_path = pathlib.Path(sys.argv[3])
model_path = pathlib.Path(sys.argv[4]).resolve()
expected_episodes = int(sys.argv[5])
metrics = json.loads(metrics_path.read_text())
best = json.loads(best_path.read_text())
episode_ids = json.loads(episode_ids_path.read_text())
if int(metrics.get("episodes", -1)) != expected_episodes:
    raise RuntimeError(
        f"step0 recovery episode count mismatch: {metrics.get('episodes')}"
    )
if len(episode_ids) != expected_episodes or len(set(episode_ids)) != expected_episodes:
    raise RuntimeError("step0 recovery episode IDs are incomplete or duplicated")
if int(best.get("step", -1)) != 0:
    raise RuntimeError(f"step0 recovery best-state mismatch: {best.get('step')}")
if pathlib.Path(best.get("checkpoint", "")).resolve() != model_path:
    raise RuntimeError("step0 recovery points at a different input model")
if best.get("metrics") != metrics:
    raise RuntimeError("step0 recovery metrics and best-state record differ")
print(
    f"validated completed step0 preflight recovery: "
    f"episodes={expected_episodes}, sr={metrics['sr']:.6f}"
)
PY
  preflight_recovered=1
fi

MANIFEST_PATH=${RUN_DIR}/run_manifest.txt
if [[ -n "${resume}" ]]; then
  MANIFEST_PATH=${RUN_DIR}/controller_resume_step${resume_step}_$(date -u +%Y%m%dT%H%M%SZ).txt
fi
{
  echo "created_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "controller_resume_from=${resume:-none}"
  if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
    if [[ "${LENGTH_FRONTIER_MODE}" == "constrained_v4" ]]; then
      echo "method=Capability-Constrained Dual-Frontier GRPO v4"
      echo "method_scope=capability-balanced reference plus cost-gated acquisition and actual-harm guard"
      echo "optimizer_initialization=official_SFT_schedule"
    elif [[ "${LENGTH_FRONTIER_MODE}" == "pac_v1" ]]; then
      echo "method=PAC-GRPO-v1 post-checkpoint intervention"
      echo "method_scope=mechanism study; tail-priority anchor surrogate, not final CVaR claim"
      echo "optimizer_initialization=fresh_from_model-only_official_RL350_checkpoint"
    elif [[ "${LENGTH_FRONTIER_MODE}" == "uplift_anchor_v5" ]]; then
      echo "method=Uniform-Uplift Navigation-RBS with Route-CVaR Anchors v5"
      echo "method_scope=uniform-relative adaptive acquisition plus delayed navigation recovery and cost-bounded route-regression protection"
      echo "pac_anchor_max_context_tokens=${PAC_ANCHOR_MAX_CONTEXT_TOKENS:-3200}"
      echo "optimizer_initialization=official_SFT_schedule"
    elif [[ "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ]]; then
      if [[ "${RESIDUAL_CREDIT_ENABLE}" == "1" ]]; then
        echo "method=Residual Credit Redistribution GRPO"
        echo "method_scope=V15 marginal sampler plus current-G4 sequential residual credit; no additive local loss"
        echo "residual_credit_mode=${RESIDUAL_CREDIT_MODE:-residual}"
        echo "residual_credit_shrinkage=${RESIDUAL_CREDIT_SHRINKAGE:-true}"
        echo "residual_credit_history_cap_enable=${RESIDUAL_CREDIT_HISTORY_CAP_ENABLE:-0}"
        echo "gradient_projection=disabled"
        echo "pac_anchor_actor=disabled"
      elif [[ "${RISK_SET_FLOW_ENABLE}" == "1" ]]; then
        echo "method=Residual Capability-Flow GRPO v16-GC"
        if [[ "${MOVING_OPTIMISTIC_LEASE:-0}" == "1" ]]; then
          echo "method_scope=current-G4 conditional transition credit plus residual UCB exploration leases and LCB deployment against displaced Uniform"
        else
          echo "method_scope=current-G4 conditional transition credit plus history-only residual acquisition, precommitted fixed-G4 trials, and conservative same-bin deployment"
        fi
        echo "actor_information=current episode fixed-G4 task advantage only"
        echo "sampling_information=historical P(R),P(T|R),P(S|R,T)"
        echo "terminal_edge=independent_goal_entry_to_correct_stop"
        echo "gradient_projection=disabled"
        echo "pac_anchor_actor=disabled"
      elif [[ "${STRUCTURAL_ADAPTIVE_PHASE_ENABLE}" == "1" ]]; then
        if [[ "${STRUCTURAL_ADAPTIVE_PHASE_MODE}" == "task_energy_deficit" ]]; then
          echo "method=Task-Signal-Deficit Moving-Frontier Structural GRPO v14"
          echo "method_scope=exact V6 acquisition followed by confidence-gated continuous V9 energy-complement credit; no parameter-gradient projection"
        else
          echo "method=Phase-Adaptive Moving-Frontier Structural GRPO v13"
          echo "method_scope=exact V6 task acquisition followed by reference-gated exact V9 single-pass structural refinement; no parameter-gradient projection"
        fi
      elif [[ "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" == "1" ]]; then
        echo "method=Task-Primary Capability-Lifecycle GRPO v11"
        echo "method_scope=task-only moving acquisition frontier plus K-gated physical-action consolidation and exact auxiliary-only gradient projection"
      elif [[ "${PAC_PROTECTION_MODE}" == "route_bottleneck" ]]; then
        if [[ "${ROUTE_BOTTLENECK_VARIANT:-closed_loop_v7}" == "causal_consolidation_v8_auto" ]]; then
          echo "method=Causal Consolidation Moving-Frontier GRPO v8-auto"
          echo "method_scope=V6 acquisition plus exact-prefix causal anchors, current-policy closed-loop sentinels, learned consolidation gating, and regression-only gradient projection"
        else
          echo "method=Closed-Loop Route-Bottleneck Moving-Frontier GRPO v7"
          echo "method_scope=V6 acquisition plus critical action-chunk CVaR, closed-loop training sentinels, and exact no-regression gradient projection"
        fi
      else
        echo "method=Reference-Gated Persistent Moving-Frontier GRPO with Stratified Route-CVaR v6.1"
        echo "method_scope=always-on Main plus reference-only adjacent transition and age-gated five-bin behavioral retention"
      fi
      if [[ "${PAC_ANCHOR_ENABLE}" == "1" ]]; then
        echo "pac_anchor_max_context_tokens=${PAC_ANCHOR_MAX_CONTEXT_TOKENS:-3200}"
        echo "pac_anchor_min_age_steps=${PAC_ANCHOR_MIN_AGE_STEPS:-5}"
        echo "pac_anchor_max_bin_check_gap_steps=${PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS:-5}"
        echo "pac_anchor_bin_drift_ema_decay=${PAC_ANCHOR_BIN_DRIFT_EMA_DECAY:-0.80}"
      fi
      echo "optimizer_initialization=official_SFT_schedule"
    else
      echo "method=Length-Calibrated Dual-Frontier GRPO"
    fi
  else
    echo "method=Counterfactual Budget-Preserving RBS (C)"
  fi
  echo "full_training_steps=${FULL_TRAINING_STEPS}"
  echo "controller_final_step=${CONTROLLER_FINAL_STEP}"
  echo "length_frontier_mode=${LENGTH_FRONTIER_MODE}"
  echo "dual_state_completion=${DUAL_STATE_COMPLETION_ENABLE}"
  echo "continuous_stage_mode=${CONTINUOUS_STAGE_MODE}"
  echo "gpu_phase_bridge_mode=${GPU_PHASE_BRIDGE_MODE}"
  echo "controller_train_only_mode=${CONTROLLER_TRAIN_ONLY_MODE}"
  echo "checkpoint_save_steps=${CHECKPOINT_SAVE_STEPS:-periodic_${SAVE_FREQ}}"
  echo "official_eval_steps=${OFFICIAL_EVAL_STEPS}"
  echo "best_min_step=${BEST_MIN_STEP}"
  echo "controller_resume_unevaluated_step=${CONTROLLER_RESUME_UNEVALUATED_STEP}"
  echo "frontier_gradient_guard_enable=${FRONTIER_GRADIENT_GUARD_ENABLE}"
  echo "frontier_gradient_guard_mode=${FRONTIER_GRADIENT_GUARD_MODE}"
  echo "frontier_gradient_guard_objective=${FRONTIER_GRADIENT_GUARD_OBJECTIVE}"
  echo "frontier_gradient_guard_start_step=${FRONTIER_GRADIENT_GUARD_START_STEP}"
  echo "frontier_gradient_guard_apply_after_step=${FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP}"
  echo "frontier_gradient_guard_max_correction_ratio=${FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO}"
  echo "structural_milestone_enable=${STRUCTURAL_MILESTONE_ENABLE:-0}"
  echo "structural_adaptive_phase_enable=${STRUCTURAL_ADAPTIVE_PHASE_ENABLE}"
  echo "structural_adaptive_phase_mode=${STRUCTURAL_ADAPTIVE_PHASE_MODE}"
  echo "structural_lifecycle_enable=${STRUCTURAL_LIFECYCLE_ENABLE:-0}"
  echo "structural_gradient_guard_enable=${STRUCTURAL_GRADIENT_GUARD_ENABLE}"
  echo "structural_gradient_guard_mode=${STRUCTURAL_GRADIENT_GUARD_MODE:-project}"
  echo "structural_gradient_max_norm_ratio=${STRUCTURAL_GRADIENT_MAX_NORM_RATIO:-1.0}"
  echo "moving_task_primary_signal=${MOVING_TASK_PRIMARY_SIGNAL:-0}"
  echo "moving_marginal_gate=${MOVING_MARGINAL_GATE:-0}"
  echo "moving_residual_flow_gate=${MOVING_RESIDUAL_FLOW_GATE:-0}"
  echo "moving_optimistic_lease=${MOVING_OPTIMISTIC_LEASE:-0}"
  echo "risk_set_flow_warmup_steps=${RISK_SET_FLOW_WARMUP_STEPS:-0}"
  echo "structural_downstream_consistency_enable=${STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE:-0}"
  echo "structural_terminal_bridge_enable=${STRUCTURAL_TERMINAL_BRIDGE_ENABLE:-0}"
  echo "pac_protection_mode=${PAC_PROTECTION_MODE}"
  echo "route_bottleneck_variant=${ROUTE_BOTTLENECK_VARIANT:-closed_loop_v7}"
  echo "pac_route_critical_chunks=${PAC_ROUTE_CRITICAL_CHUNKS:-4}"
  echo "pac_route_sentinel_period=${PAC_ROUTE_SENTINEL_PERIOD:-10}"
  echo "pac_route_retention_cooldown=${PAC_ROUTE_RETENTION_COOLDOWN:-10}"
  echo "pac_route_gradient_mode=${PAC_ROUTE_GRADIENT_MODE:-diagnostic}"
  echo "pac_route_gradient_apply_after_step=${PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP:-0}"
  echo "pac_route_cvar_fraction=${PAC_ROUTE_CVAR_FRACTION:-0.50}"
  echo "pac_route_closed_loop_max_gain_nats=${PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS:-0.0}"
  echo "pac_route_max_correction_ratio=${PAC_ROUTE_MAX_CORRECTION_RATIO:-1.0}"
  echo "pac_route_max_dual_update_ratio=${PAC_ROUTE_MAX_DUAL_UPDATE_RATIO:-1.0}"
  echo "rollout_gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.42}"
  echo "recovery_checkpoint_frequency=${SAVE_FREQ}"
  echo "max_actor_recovery_checkpoints=${MAX_ACTOR_CKPT_TO_KEEP}"
  echo "max_critic_recovery_checkpoints=${MAX_CRITIC_CKPT_TO_KEEP}"
  echo "official_eval_episodes=${EVAL_EPISODES}"
  echo "official_eval_temperature=0.2"
  echo "official_eval_top_p=0.8"
  echo "official_eval_max_turns=120"
  echo "official_eval_max_attempts=${EVAL_MAX_ATTEMPTS}"
  echo "official_eval_atomic_episode_results=true"
  echo "official_eval_requires_exact_fixed_id_set=true"
  echo "training_normal_budget=min(2*GT,120),turns=40,retries=2"
  echo "training_gpus=${TRAINER_GPUS}"
  echo "training_habitat_gpus=${TRAIN_SERVER_GPUS}"
  echo "model=${MODEL_PATH}"
  echo "train_parquet=${TRAIN_PARQUET}"
  echo "val_parquet=${VAL_PARQUET}"
  echo "episode_ids=${EPISODE_IDS}"
  echo "run_dir=${RUN_DIR}"
  echo "eval_root=${EVAL_RUN_ROOT}"
  git rev-parse HEAD
  git status --short
  sha256sum \
    scripts/run_activevln_counterfactual_rbs_grpo.sh \
    scripts/run_activevln_counterfactual_rbs350_controller.sh \
    scripts/run_activevln_residual_flow_v16_350_controller.sh \
    RESIDUAL_CAPABILITY_FLOW_V16_RUN_SPEC.md \
    scripts/run_activevln_length_dual_frontier_gradient350_controller.sh \
    LENGTH_DUAL_FRONTIER_GRADIENT_GUARD_RUN_SPEC.md \
    scripts/run_activevln_constrained_v4_350_controller.sh \
    CAPABILITY_CONSTRAINED_V4_RUN_SPEC.md \
    scripts/run_activevln_uplift_anchor_v5_350_controller.sh \
    UPLIFT_ANCHOR_V5_RUN_SPEC.md \
    scripts/run_activevln_moving_anchor_v6_350_controller.sh \
    scripts/run_activevln_route_bottleneck_v7_400_controller.sh \
    scripts/run_activevln_causal_consolidation_v8_400_controller.sh \
    scripts/run_activevln_causal_consolidation_v8_smoke.sh \
    scripts/run_activevln_structural_milestone_v9_400_controller.sh \
    scripts/run_activevln_task_primary_lifecycle_v11_350_controller.sh \
    scripts/run_activevln_evidence_adaptive_lifecycle_v12_350_controller.sh \
    scripts/run_activevln_phase_adaptive_v13_350_controller.sh \
    scripts/run_activevln_task_signal_deficit_v14_350_controller.sh \
    scripts/run_activevln_completion_aligned_v15_from300_350_controller.sh \
    MOVING_ANCHOR_V6_RUN_SPEC.md \
    ROUTE_BOTTLENECK_V7_RUN_SPEC.md \
    CAUSAL_CONSOLIDATION_V8_RUN_SPEC.md \
    STRUCTURAL_MILESTONE_V9_RUN_SPEC.md \
    TASK_PRIMARY_LIFECYCLE_V11_RUN_SPEC.md \
    EVIDENCE_ADAPTIVE_LIFECYCLE_V12_RUN_SPEC.md \
    PHASE_ADAPTIVE_V13_RUN_SPEC.md \
    TASK_SIGNAL_DEFICIT_V14_RUN_SPEC.md \
    COMPLETION_ALIGNED_V15_RUN_SPEC.md \
    tools/rbs/common.py \
    tools/rbs/length_frontier.py \
    tools/rbs/analyze_constrained_v4.py \
    tools/rbs/pac_anchor.py \
    tools/rbs/route_bottleneck.py \
    tools/rbs/build_stratified_eval_proxy.py \
    tools/rbs/migrate_progressive_frontier_v3.py \
    tools/rbs/rebase_completion_aligned_v15.py \
    tools/rbs/summarize_official_eval.py \
    verl/workers/agent/parallel_env_vlnce.py \
    verl/workers/actor/dp_actor.py \
    verl/trainer/ppo/ray_trainer.py \
    verl/trainer/ppo/structural_milestone.py \
    verl/trainer/ppo/risk_set_flow.py \
    vlnce_server/utils/structural_milestones.py \
    examples/vlnce/train_vlnce_official_2gpu_h800.yaml \
    eval/vlnce/eval_vlnce.py \
    scripts/run_activevln_pac_rl350_intervention100.sh \
    /userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.manifest.json \
    "${OFFICIAL_CONFIG}"
} > "${MANIFEST_PATH}"

nvidia-smi
echo "CUDA_VISIBLE_DEVICES will be explicit per phase: server/eval Habitat=${TRAIN_SERVER_GPUS}; trainer/eval vLLM=${TRAINER_GPUS}"
df -h /userdata
df -h /dev/shm
ulimit -n

if [[ -z "${resume}" && "${preflight_recovered}" != "1" ]]; then
  # Exercise the smallest meaningful end-to-end training path before spending
  # several GPU-hours on the fixed development evaluation.
  run_smoke
  sleep 10
  # A deterministic same-protocol pre-intervention measurement is required
  # for causal attribution. Historical evaluations used different chunk/seed
  # schedules and are diagnostics only.
  run_official_eval500 0
  # The untouched input model is a real candidate (SFT for full schedules,
  # official RL350 for continuation studies). Never label a degraded stage as
  # best merely because it is newer.
  update_best_step 0
elif [[ -n "${resume}" ]]; then
  echo "Controller recovery: smoke already passed; skipping it and completed stages through step ${resume_step}."
else
  echo "Controller recovery: completed step0 smoke/evaluation artifacts are consistent; starting at the first training stage."
fi

if [[ "${CONTINUOUS_STAGE_MODE}" == "1" ]]; then
  # Keep one learner process alive for the whole remaining schedule.  This
  # preserves optimizer/RNG continuity and removes the train/eval/train GPU
  # vacancy at every 50-step boundary.  Checkpoints are evaluated only after
  # the final learner update, while all full recovery states still exist.
  run_train_stage "${CONTROLLER_FINAL_STEP}" "${resume}"
  if [[ "${CONTROLLER_TRAIN_ONLY_MODE}" == "1" ]]; then
    echo "${CONTROLLER_FINAL_STEP}-step continuous training completed. Evaluation and checkpoint pruning were intentionally skipped."
    find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d \
      -name 'global_step_*' -print | sort -V
    exit 0
  fi
  for step in ${OFFICIAL_EVAL_STEPS}; do
    if (( step < resume_step || step > CONTROLLER_FINAL_STEP )); then
      continue
    fi
    if [[ -s "${EVAL_RUN_ROOT}/step${step}/metrics.json" ]]; then
      echo "Continuous controller: preserving completed official evaluation for step ${step}."
      update_best_step "${step}"
      continue
    fi
    run_official_eval500 "${step}"
    update_best_step "${step}"
  done
  prune_checkpoints "${CONTROLLER_FINAL_STEP}" true
  echo "${CONTROLLER_FINAL_STEP}-step continuous controller completed. Best checkpoint including untouched step0:"
  cat "${CHECKPOINT_ROOT}/best_official500.json"
  exit 0
fi

for step in 50 100 150 200 250 300 350 400 450; do
  if (( step > CONTROLLER_FINAL_STEP )); then
    continue
  fi
  if (( step <= resume_step )); then
    if (( step == resume_step && pending_resume_eval == 1 )); then
      echo "Controller recovery: evaluating intact pending step ${step} before any further training."
      if [[ "${GPU_PHASE_BRIDGE_MODE}" == "1" ]] && ! training_server_ready; then
        start_training_server "pending_eval_bridge_step${step}"
      fi
      run_official_eval500 "${step}"
      update_best_step "${step}"
      pending_resume_eval=0
      continue
    fi
    echo "Controller recovery: skipping completed step ${step}."
    continue
  fi
  run_train_stage "${step}" "${resume}"
  current_checkpoint="${CHECKPOINT_ROOT}/global_step_${step}"
  run_official_eval500 "${step}"
  update_best_step "${step}"
  if [[ "${step}" == "${CONTROLLER_FINAL_STEP}" ]]; then
    prune_checkpoints "${step}" true
  else
    prune_checkpoints "${step}" false
  fi
  resume="${current_checkpoint}"
  resume_step=${step}
done

echo "${CONTROLLER_FINAL_STEP}-step controller target completed. Best official-500 checkpoint:"
cat "${CHECKPOINT_ROOT}/best_official500.json"
