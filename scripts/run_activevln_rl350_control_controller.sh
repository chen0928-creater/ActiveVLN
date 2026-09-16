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

TRAIN_SERVER_PORT=5001
EVAL_VLLM_PORT=8003
TRAIN_SERVER_URL=http://127.0.0.1:${TRAIN_SERVER_PORT}
EVAL_API_BASE=http://127.0.0.1:${EVAL_VLLM_PORT}/v1
TRAIN_SERVER_GPUS=0,1
TRAINER_GPUS=2,3
EVAL_HABITAT_GPUS=0,1
EVAL_VLLM_GPUS=2,3
EVAL_CHUNKS=${EVAL_CHUNKS:-16}
EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}
CONTROLLER_RESUME_FROM_PATH=${CONTROLLER_RESUME_FROM_PATH:-}
CONTROLLER_FINAL_STEP=${CONTROLLER_FINAL_STEP:-350}
FULL_TRAINING_STEPS=${FULL_TRAINING_STEPS:-350}
EVAL_EPISODES=${EVAL_EPISODES:-500}
LENGTH_FRONTIER_MODE=${LENGTH_FRONTIER_MODE:-global_v1}
DUAL_STATE_COMPLETION_ENABLE=${DUAL_STATE_COMPLETION_ENABLE:-0}
CONTINUOUS_STAGE_MODE=${CONTINUOUS_STAGE_MODE:-0}
CONTROL_VARIANT=${CONTROL_VARIANT:-pac_sham}
TRAIN_STAGE_SCRIPT=${TRAIN_STAGE_SCRIPT:-scripts/run_activevln_counterfactual_rbs_grpo.sh}
PAC_REQUIRE_NONZERO_LAMBDA=${PAC_REQUIRE_NONZERO_LAMBDA:-1}
SKIP_SMOKE=${SKIP_SMOKE:-0}
SKIP_SMOKE_PROOF=${SKIP_SMOKE_PROOF:-}
STEP0_EVAL_SOURCE=${STEP0_EVAL_SOURCE:-}
KEEP_ALL_CHECKPOINTS=${KEEP_ALL_CHECKPOINTS:-0}

case "${CONTROL_VARIANT}" in
  pac_sham)
    if [[ "${TRAIN_STAGE_SCRIPT}" != "scripts/run_activevln_counterfactual_rbs_grpo.sh" ]] \
      || [[ "${DUAL_FRONTIER_ENABLE}" != "1" ]] \
      || [[ "${LENGTH_FRONTIER_MODE}" != "pac_v1" ]] \
      || [[ "${PAC_REQUIRE_NONZERO_LAMBDA}" != "0" ]]; then
      echo "PAC-sham requires the PAC stage, pac_v1 sampler, and zero-lambda smoke gate." >&2
      exit 2
    fi
    if [[ "${PAC_ANCHOR_DUAL_INIT:-unset}" != "0.0" ]] \
      || [[ "${PAC_ANCHOR_DUAL_LR:-unset}" != "0.0" ]] \
      || [[ "${PAC_ANCHOR_DUAL_MAX:-unset}" != "0.0" ]]; then
      echo "PAC-sham dual init/lr/max must all be exactly 0.0." >&2
      exit 2
    fi
    ;;
  vanilla)
    if [[ "${TRAIN_STAGE_SCRIPT}" != "scripts/run_activevln_rl350_vanilla_stage.sh" ]] \
      || [[ "${DUAL_FRONTIER_ENABLE}" != "0" ]] \
      || [[ "${DUAL_STATE_COMPLETION_ENABLE}" != "0" ]]; then
      echo "Vanilla control requires the frozen vanilla stage with Frontier/AMR disabled." >&2
      exit 2
    fi
    ;;
  v15)
    if [[ "${TRAIN_STAGE_SCRIPT}" != "scripts/run_activevln_counterfactual_rbs_grpo.sh" ]] \
      || [[ "${DUAL_FRONTIER_ENABLE}" != "1" ]] \
      || [[ "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" ]] \
      || [[ "${DUAL_STATE_COMPLETION_ENABLE}" != "0" ]] \
      || [[ "${STRUCTURAL_MILESTONE_ENABLE:-unset}" != "1" ]] \
      || [[ "${STRUCTURAL_ADAPTIVE_PHASE_ENABLE:-unset}" != "0" ]] \
      || [[ "${STRUCTURAL_LIFECYCLE_ENABLE:-unset}" != "0" ]] \
      || [[ "${STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE:-unset}" != "1" ]] \
      || [[ "${STRUCTURAL_TERMINAL_BRIDGE_ENABLE:-unset}" != "1" ]] \
      || [[ "${STRUCTURAL_GRADIENT_GUARD_ENABLE:-unset}" != "0" ]] \
      || [[ "${FRONTIER_GRADIENT_GUARD_ENABLE:-unset}" != "0" ]] \
      || [[ "${MOVING_MARGINAL_GATE:-unset}" != "1" ]] \
      || [[ "${MOVING_RESIDUAL_FLOW_GATE:-unset}" != "0" ]] \
      || [[ "${MOVING_OPTIMISTIC_LEASE:-unset}" != "0" ]] \
      || [[ "${RISK_SET_FLOW_ENABLE:-unset}" != "0" ]] \
      || [[ "${RESIDUAL_CREDIT_ENABLE:-unset}" != "0" ]] \
      || [[ "${RESIDUAL_CREDIT_HISTORY_CAP_ENABLE:-unset}" != "0" ]] \
      || [[ "${PAC_ANCHOR_ENABLE:-unset}" != "1" ]] \
      || [[ "${PAC_ROUTE_GRADIENT_MODE:-unset}" != "diagnostic" ]] \
      || [[ "${RBS_TRAINING_ENABLE:-unset}" != "1" ]]; then
      echo "V15 requires the audited moving-anchor, completion-aligned structural-credit configuration." >&2
      exit 2
    fi
    ;;
  *)
    echo "Unsupported CONTROL_VARIANT=${CONTROL_VARIANT}" >&2
    exit 2
    ;;
esac
if [[ "${SKIP_SMOKE}" != "0" && "${SKIP_SMOKE}" != "1" ]]; then
  echo "SKIP_SMOKE must be 0 or 1." >&2
  exit 2
fi
if [[ "${KEEP_ALL_CHECKPOINTS}" != "0" && "${KEEP_ALL_CHECKPOINTS}" != "1" ]]; then
  echo "KEEP_ALL_CHECKPOINTS must be 0 or 1." >&2
  exit 2
fi
if [[ "${SKIP_SMOKE}" == "1" ]]; then
  if [[ ! -f "${SKIP_SMOKE_PROOF}" ]] \
    || [[ "$(tr -d '[:space:]' < "${SKIP_SMOKE_PROOF}")" != "0" ]]; then
    echo "SKIP_SMOKE requires a successful frozen source-controller proof." >&2
    exit 2
  fi
fi

if [[ "${CONTINUOUS_STAGE_MODE}" != "0" \
   && "${CONTINUOUS_STAGE_MODE}" != "1" ]]; then
  echo "CONTINUOUS_STAGE_MODE must be 0 or 1." >&2
  exit 2
fi
if [[ "${CONTINUOUS_STAGE_MODE}" == "1" \
   && "${CONTROLLER_FINAL_STEP}" != "50" \
   && "${CONTROLLER_FINAL_STEP}" != "100" ]]; then
  echo "Continuous stage mode is restricted to an audited 50/100-step intervention." >&2
  exit 2
fi

if [[ "${CONTROLLER_FINAL_STEP}" != "50" \
   && "${CONTROLLER_FINAL_STEP}" != "100" \
   && "${CONTROLLER_FINAL_STEP}" != "300" \
   && "${CONTROLLER_FINAL_STEP}" != "350" ]]; then
  echo "CONTROLLER_FINAL_STEP must be 50, 100, 300, or 350." >&2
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
   && "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" ]]; then
  echo "Unsupported LENGTH_FRONTIER_MODE=${LENGTH_FRONTIER_MODE}" >&2
  exit 2
fi

# These roots intentionally stay short. Ray, datasets, and multiprocess append
# long session/manager names before creating AF_UNIX sockets (108-byte limit).
TMP_ROOT=/userdata/chenkq/t/c
TRAIN_SERVER_RAY_TMP=/userdata/chenkq/ray/s
TRAIN_RAY_TMP=/userdata/chenkq/ray/t
SMOKE_RAY_TMP=/userdata/chenkq/ray/m
EVAL_RAY_TMP=/userdata/chenkq/ray/e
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

start_training_server() {
  local tag=$1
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
  local attempt eval_status summary_status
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
    stop_vllm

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
    set -e

    if (( eval_status == 0 && summary_status == 0 )); then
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

reuse_step0_eval() {
  local source=$1
  local target=${EVAL_RUN_ROOT}/step0
  "${SERVER_PYTHON}" - \
    "${source}" "${target}" "${EPISODE_IDS}" "${EVAL_EPISODES}" <<'PY'
import json
import pathlib
import shutil
import sys

source = pathlib.Path(sys.argv[1]).resolve()
target = pathlib.Path(sys.argv[2]).resolve()
episode_ids_path = pathlib.Path(sys.argv[3]).resolve()
expected = int(sys.argv[4])
allowed = pathlib.Path("/userdata/chenkq").resolve()
if allowed not in source.parents or allowed not in target.parents:
    raise RuntimeError(f"unsafe step0 reuse path: source={source}, target={target}")
if target.exists():
    raise RuntimeError(f"refusing to overwrite reused step0 evaluation: {target}")
metrics_path = source / "metrics.json"
if not metrics_path.is_file():
    raise RuntimeError(f"source step0 metrics missing: {metrics_path}")
metrics = json.loads(metrics_path.read_text())
source_count = int(metrics.get("episodes", metrics.get("count", -1)))
if source_count != expected:
    raise RuntimeError(
        f"source step0 episode count mismatch: {source_count} != {expected}"
    )
ids = json.loads(episode_ids_path.read_text())
if len(ids) != expected or len(set(map(str, ids))) != expected:
    raise RuntimeError("target fixed episode-ID set is incomplete or duplicated")
source_ids_path = source.parent / "eval_episode_ids.json"
if not source_ids_path.is_file():
    raise RuntimeError(f"source fixed episode-ID set is missing: {source_ids_path}")
source_ids = json.loads(source_ids_path.read_text())
if list(map(str, source_ids)) != list(map(str, ids)):
    raise RuntimeError("source and target step0 episode IDs differ")
shutil.copytree(source, target, symlinks=False)
(target / "REUSED_FROM.txt").write_text(str(source) + "\n")
print(f"reused deterministic step0 evaluation: {source} -> {target}")
PY
  write_phase official_eval500 0 reused_deterministic_source
}

update_best_step() {
  local step=$1
  "${SERVER_PYTHON}" - \
    "${CHECKPOINT_ROOT}" \
    "${EVAL_RUN_ROOT}" \
    "$step" \
    "${MODEL_PATH}" <<'PY'
import json
import os
import pathlib
import sys

checkpoint_root = pathlib.Path(sys.argv[1])
eval_root = pathlib.Path(sys.argv[2])
step = int(sys.argv[3])
initial_model = pathlib.Path(sys.argv[4]).resolve()
metric_path = eval_root / f"step{step}" / "metrics.json"
metrics = json.loads(metric_path.read_text())
state_path = checkpoint_root / "best_official500.json"
old = json.loads(state_path.read_text()) if state_path.exists() else None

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
else:
    temporary_link.symlink_to(f"global_step_{best['step']}")
os.replace(temporary_link, link)
print(json.dumps({"current": current, "best": best}, sort_keys=True))
PY
}

prune_checkpoints() {
  local current_step=$1
  local final=$2
  if [[ "${KEEP_ALL_CHECKPOINTS}" == "1" ]]; then
    echo "Checkpoint pruning disabled for this run; preserving every completed checkpoint."
    return 0
  fi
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
  start_training_server "to${target}"
  export RAY_TMPDIR="${TRAIN_RAY_TMP}"
  CUDA_VISIBLE_DEVICES="${TRAINER_GPUS}" \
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
  RESUME_FROM_PATH="${resume}" \
  DUAL_FRONTIER_ENABLE="${DUAL_FRONTIER_ENABLE}" \
  LENGTH_FRONTIER_MODE="${LENGTH_FRONTIER_MODE}" \
  DUAL_STATE_COMPLETION_ENABLE="${DUAL_STATE_COMPLETION_ENABLE}" \
  COMPLETION_FRESH_AGE_MIN="${COMPLETION_FRESH_AGE_MIN:-1}" \
  COMPLETION_FRESH_AGE_MAX="${COMPLETION_FRESH_AGE_MAX:-3}" \
  CONTROL_VARIANT="${CONTROL_VARIANT}" bash "${TRAIN_STAGE_SCRIPT}"
  stop_training_server
  write_phase training "${target}" complete
  sleep 10
  nvidia-smi
}

run_smoke() {
  local smoke_name=${EXPERIMENT_NAME}_smoke
  local smoke_dir=${LOG_ROOT}/${smoke_name}
  local smoke_target=1
  local smoke_resume=
  if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
    # Candidate maturity, alternating rank ownership, and the requirement that
    # the current rank also contain a 0/4 target make one exact trigger step
    # data-dependent. Six steps provide two mature-rank opportunities.
    smoke_target=6
    # A deliberately stopped four-step preflight is resumable. Reusing it also
    # verifies restoration of model/optimizer/dataloader/frontier/AMR state.
    if [[ -f "${smoke_dir}/checkpoints/global_step_4/data.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_4/length_frontier.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_4/method_state/amr_rank0.pt" ]] \
      && [[ -f "${smoke_dir}/checkpoints/global_step_4/method_state/amr_rank1.pt" ]]; then
      smoke_resume=${smoke_dir}/checkpoints/global_step_4
      echo "Resuming dual-frontier smoke from exact step-4 preflight: ${smoke_resume}"
    fi
  fi
  write_phase smoke "${smoke_target}" starting
  start_training_server smoke
  CUDA_VISIBLE_DEVICES="${TRAINER_GPUS}" \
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
  RBS_MIN_PROGRESS_M=0.0 \
  RBS_SUCCESS_DISTANCE=0.0 \
  RBS_NEAR_BEST_TOLERANCE_M=1.0 \
  RBS_DISTANCE_TIE_TOLERANCE_M=1.0 \
  RBS_MIN_REMAINING_ACTIONS=1 \
  RBS_MIN_REMAINING_TURNS=1 \
  RAY_TMPDIR="${SMOKE_RAY_TMP}" \
  CONTROL_VARIANT="${CONTROL_VARIANT}" bash "${TRAIN_STAGE_SCRIPT}"
  stop_training_server

  local smoke_log=${smoke_dir}/train_step0_to${smoke_target}.log
  if [[ -n "${smoke_resume}" ]]; then
    smoke_log=${smoke_dir}/train_resume_step4_to${smoke_target}.log
  fi
  if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
    if ! grep -aqE '(\[AMR\]|\[Dual-State AMR\]) result .*K=[0-4]/4' "${smoke_log}"; then
      echo "Smoke did not exercise a delayed four-new AMR group." >&2
      exit 1
    fi
    "${TRAIN_PYTHON}" tools/rbs/validate_amr_smoke.py \
      --rollout "${smoke_dir}/checkpoints/rollout.jsonl" \
      --queue navigation \
      --rollout-n 4
    if [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/length_frontier.pt" ]] \
      || [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/method_state/amr_rank0.pt" ]] \
      || [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/method_state/amr_rank1.pt" ]]; then
      echo "Smoke checkpoint lacks resumable dual-frontier state." >&2
      exit 1
    fi
    if [[ "${LENGTH_FRONTIER_MODE}" == "pac_v1" ]] \
      && [[ ! -f "${smoke_dir}/checkpoints/global_step_${smoke_target}/pac_anchor.pt" ]]; then
      echo "PAC smoke checkpoint lacks anchor-memory state." >&2
      exit 1
    fi
    if [[ "${LENGTH_FRONTIER_MODE}" == "pac_v1" ]]; then
      "${TRAIN_PYTHON}" - \
        "${smoke_dir}/checkpoints/global_step_${smoke_target}/pac_anchor.pt" \
        "${smoke_dir}/checkpoints/pac_mechanism.jsonl" \
        "${PAC_REQUIRE_NONZERO_LAMBDA}" <<'PY'
import json
import pathlib
import sys

import torch

state_path = pathlib.Path(sys.argv[1])
log_path = pathlib.Path(sys.argv[2])
require_nonzero_lambda = sys.argv[3] == "1"
state = torch.load(state_path, map_location="cpu", weights_only=False)
if state.get("schema_version") != "activevln.pac_anchor.v1":
    raise RuntimeError(f"unexpected PAC schema: {state.get('schema_version')}")
if not state.get("anchors"):
    raise RuntimeError("PAC smoke never collected a stable 4/4 STOP anchor")
if require_nonzero_lambda and int(state.get("total_constraint_updates", 0)) <= 0:
    raise RuntimeError("PAC smoke never entered the rank-synchronous constraint forward")
if not log_path.is_file():
    raise RuntimeError(f"PAC mechanism evidence log is missing: {log_path}")
rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
if not rows or not any(row.get("attachment", {}).get("active") for row in rows):
    raise RuntimeError("PAC mechanism log contains no active anchor attachment")
print(
    "PAC smoke guard exercised:",
    json.dumps(
        {
            "anchors": len(state["anchors"]),
            "constraint_updates": state["total_constraint_updates"],
            "mechanism_rows": len(rows),
        },
        sort_keys=True,
    ),
)
PY
    fi
  elif [[ "${CONTROL_VARIANT}" != "vanilla" ]]; then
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
if [[ -n "${CONTROLLER_RESUME_FROM_PATH}" ]]; then
  resume=$(readlink -f "${CONTROLLER_RESUME_FROM_PATH}")
  expected_checkpoint_root=$(readlink -f "${CHECKPOINT_ROOT}")
  if [[ "$(dirname "${resume}")" != "${expected_checkpoint_root}" ]]; then
    echo "Controller resume checkpoint must belong to ${expected_checkpoint_root}: ${resume}" >&2
    exit 1
  fi
  resume_step=${resume##*global_step_}
  case "${resume_step}" in
    50|100|150|200|250|300) ;;
    *)
      echo "Controller resume step must be a completed non-final stage: ${resume_step}" >&2
      exit 1
      ;;
  esac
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
    for path in \
      "${resume}/length_frontier.pt" \
      "${resume}/method_state/amr_rank0.pt" \
      "${resume}/method_state/amr_rank1.pt"; do
      if [[ ! -f "${path}" ]]; then
        echo "Controller resume method state is incomplete: ${path}" >&2
        exit 1
      fi
    done
    if [[ "${LENGTH_FRONTIER_MODE}" == "pac_v1" \
       && ! -f "${resume}/pac_anchor.pt" ]]; then
      echo "Controller PAC resume state is incomplete: ${resume}/pac_anchor.pt" >&2
      exit 1
    fi
  fi
  if [[ ! -f "${EVAL_RUN_ROOT}/step${resume_step}/metrics.json" ]] \
    || [[ ! -f "${CHECKPOINT_ROOT}/best_official500.json" ]]; then
    echo "Controller resume requires the previous stage's completed official500 evaluation and best-state record." >&2
    exit 1
  fi
  echo "Validated controller recovery from completed step ${resume_step}: ${resume}"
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

MANIFEST_PATH=${RUN_DIR}/run_manifest.txt
if [[ -n "${resume}" ]]; then
  MANIFEST_PATH=${RUN_DIR}/controller_resume_step${resume_step}_$(date -u +%Y%m%dT%H%M%SZ).txt
fi
{
  echo "created_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "controller_resume_from=${resume:-none}"
  echo "control_variant=${CONTROL_VARIANT}"
  echo "train_stage_script=${TRAIN_STAGE_SCRIPT}"
  echo "step0_eval_source=${STEP0_EVAL_SOURCE:-fresh_eval}"
  echo "smoke_skipped=${SKIP_SMOKE}"
  echo "skip_smoke_proof=${SKIP_SMOKE_PROOF:-none}"
  echo "keep_all_checkpoints=${KEEP_ALL_CHECKPOINTS}"
  if [[ "${CONTROL_VARIANT}" == "pac_sham" ]]; then
    echo "method=PAC-Sham equal-forward control"
    echo "pac_constraint_gradient=disabled_lambda_identically_zero"
    echo "optimizer_initialization=fresh_from_model-only_official_RL350_checkpoint"
  elif [[ "${CONTROL_VARIANT}" == "vanilla" ]]; then
    echo "method=official-style vanilla GRPO continuation control"
    echo "frontier_amr_rbs_pac=disabled"
    echo "optimizer_initialization=fresh_from_model-only_official_RL350_checkpoint"
  elif [[ "${CONTROL_VARIANT}" == "v15" ]]; then
    echo "method=Completion-Aligned V15 from official RL350 model-only checkpoint"
    echo "method_scope=fresh-optimizer 50-step transfer test"
    echo "optimizer_initialization=fresh_from_model-only_official_RL350_checkpoint"
  elif [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
    if [[ "${LENGTH_FRONTIER_MODE}" == "pac_v1" ]]; then
      echo "method=PAC-GRPO-v1 post-checkpoint intervention"
      echo "method_scope=mechanism study; tail-priority anchor surrogate, not final CVaR claim"
      echo "optimizer_initialization=fresh_from_model-only_official_RL350_checkpoint"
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
  if [[ "${CONTROLLER_FINAL_STEP}" == "50" ]]; then
    echo "official_eval_steps=50"
  elif [[ "${CONTROLLER_FINAL_STEP}" == "100" ]]; then
    echo "official_eval_steps=50,100"
  elif [[ "${CONTROLLER_FINAL_STEP}" == "300" ]]; then
    echo "official_eval_steps=50,100,150,200,250,300"
  else
    echo "official_eval_steps=50,100,150,200,250,300,350"
  fi
  echo "official_eval_episodes=${EVAL_EPISODES}"
  echo "official_eval_temperature=0.2"
  echo "official_eval_top_p=0.8"
  echo "official_eval_max_turns=120"
  echo "official_eval_max_attempts=${EVAL_MAX_ATTEMPTS}"
  echo "official_eval_atomic_episode_results=true"
  echo "official_eval_requires_exact_fixed_id_set=true"
  echo "training_normal_budget=min(2*GT,120),turns=40,retries=2"
  echo "training_gpus=2,3"
  echo "training_habitat_gpus=0,1"
  echo "model=${MODEL_PATH}"
  echo "train_parquet=${TRAIN_PARQUET}"
  echo "val_parquet=${VAL_PARQUET}"
  echo "episode_ids=${EPISODE_IDS}"
  echo "run_dir=${RUN_DIR}"
  echo "eval_root=${EVAL_RUN_ROOT}"
  git rev-parse HEAD
  git status --short
  sha256sum \
    "${TRAIN_STAGE_SCRIPT}" \
    scripts/run_activevln_rl350_control_controller.sh \
    scripts/run_activevln_pac_sham_rl350_control100.sh \
    scripts/run_activevln_vanilla_rl350_control50.sh \
    scripts/run_activevln_vanilla_rl350_control100.sh \
    scripts/queue_activevln_pac_key_controls.sh \
    tools/rbs/gate_pac_after_current.py \
    tools/rbs/decide_pac_controls.py \
    scripts/run_activevln_counterfactual_rbs_grpo.sh \
    scripts/run_activevln_counterfactual_rbs350_controller.sh \
    tools/rbs/common.py \
    tools/rbs/length_frontier.py \
    tools/rbs/pac_anchor.py \
    tools/rbs/build_stratified_eval_proxy.py \
    tools/rbs/migrate_progressive_frontier_v3.py \
    tools/rbs/summarize_official_eval.py \
    verl/workers/agent/parallel_env_vlnce.py \
    verl/trainer/ppo/ray_trainer.py \
    examples/vlnce/train_vlnce_official_2gpu_h800.yaml \
    eval/vlnce/eval_vlnce.py \
    scripts/run_activevln_pac_rl350_intervention100.sh \
    scripts/run_activevln_completion_aligned_v15_official_rl350_50step.sh \
    scripts/queue_activevln_completion_aligned_v15_official_rl350_50step.sh \
    /userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.manifest.json \
    "${OFFICIAL_CONFIG}"
} > "${MANIFEST_PATH}"

nvidia-smi
echo "CUDA_VISIBLE_DEVICES will be explicit per phase: server/eval Habitat=0,1; trainer/eval vLLM=2,3"
df -h /userdata
df -h /dev/shm
ulimit -n

if [[ -z "${resume}" ]]; then
  # Exercise the smallest meaningful end-to-end training path before spending
  # several GPU-hours on the fixed development evaluation.
  if [[ "${SKIP_SMOKE}" == "1" ]]; then
    echo "Skipping redundant control smoke only because the queue requires a completed full-PAC source run."
    write_phase smoke 0 reused_full_pac_proof
  else
    run_smoke
    sleep 10
  fi
  # A deterministic same-protocol pre-intervention measurement is required
  # for causal attribution. Historical evaluations used different chunk/seed
  # schedules and are diagnostics only.
  if [[ -n "${STEP0_EVAL_SOURCE}" ]]; then
    reuse_step0_eval "${STEP0_EVAL_SOURCE}"
  else
    run_official_eval500 0
  fi
  # The untouched official RL350 checkpoint is a real candidate.  If neither
  # intervention stage beats it, best selection must remain at step0 rather
  # than falsely labeling a degraded PAC checkpoint as "best".
  update_best_step 0
else
  echo "Controller recovery: smoke already passed; skipping it and completed stages through step ${resume_step}."
fi

if [[ "${CONTINUOUS_STAGE_MODE}" == "1" && -z "${resume}" ]]; then
  # Checkpoints are written every 50 steps in one uninterrupted process.
  # Evaluate only completed checkpoints after training releases GPUs.
  run_train_stage "${CONTROLLER_FINAL_STEP}" ""
  for step in 50 100; do
    if (( step > CONTROLLER_FINAL_STEP )); then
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

for step in 50 100 150 200 250 300 350; do
  if (( step > CONTROLLER_FINAL_STEP )); then
    continue
  fi
  if (( step <= resume_step )); then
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
