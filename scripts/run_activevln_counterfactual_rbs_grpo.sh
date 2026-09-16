#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the authorized trainer GPU pair}"
EXPECTED_TRAINER_GPUS=${EXPECTED_TRAINER_GPUS:-2,3}
if [[ "${CUDA_VISIBLE_DEVICES}" != "${EXPECTED_TRAINER_GPUS}" ]]; then
  echo "C-RBS training requires trainer GPUs ${EXPECTED_TRAINER_GPUS}; got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi

PROJECT_ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
PYTHON=${PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python}
MODEL_PATH=${MODEL_PATH:-/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn}
TRAIN_PARQUET=${TRAIN_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet}
VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet}
SERVER_URL=${SERVER_URL:-http://127.0.0.1:5001}
SEED=${SEED:-2026}
FULL_TRAINING_STEPS=${FULL_TRAINING_STEPS:-350}
RUN_UNTIL_STEP=${RUN_UNTIL_STEP:-${FULL_TRAINING_STEPS}}
SAVE_FREQ=${SAVE_FREQ:-50}
CHECKPOINT_SAVE_STEPS=${CHECKPOINT_SAVE_STEPS:-}
MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-8}
MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-8}
RUN_TAG=${RUN_TAG:-20260728_c_v1}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_counterfactual_rbs_sft_seed${SEED}_step${FULL_TRAINING_STEPS}_official500_${RUN_TAG}}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_counterfactual_rbs_grpo350}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
# Keep both paths short: Hugging Face datasets/multiprocess and Ray create
# AF_UNIX sockets below these roots (Linux limits the full path to 108 bytes).
TMPDIR=${TMPDIR:-/userdata/chenkq/t/c}
RAY_TMPDIR=${RAY_TMPDIR:-/userdata/chenkq/ray/t}
RESUME_FROM_PATH=${RESUME_FROM_PATH:-}
# Exact opt-in escape hatch for a protected cross-experiment fork.  Generic
# stages still refuse external checkpoints; the V7 wrapper must name the one
# fully resumable source path byte-for-byte.
PROTECTED_EXTERNAL_RESUME_PATH=${PROTECTED_EXTERNAL_RESUME_PATH:-}
DUAL_FRONTIER_ENABLE=${DUAL_FRONTIER_ENABLE:-0}
LENGTH_FRONTIER_MODE=${LENGTH_FRONTIER_MODE:-global_v1}
DUAL_STATE_COMPLETION_ENABLE=${DUAL_STATE_COMPLETION_ENABLE:-0}
RAW_TRAIN_GT=${RAW_TRAIN_GT:-/userdata/chenkq/rae_vln/data/datasets/R2R_VLNCE_v1-3_preprocessed/train/train_gt.json.gz}
RAW_TRAIN_EPISODES=${RAW_TRAIN_EPISODES:-/userdata/chenkq/rae_vln/data/datasets/R2R_VLNCE_v1-3_preprocessed/train/train.json.gz}
METHOD_STATE_DIR=${METHOD_STATE_DIR:-${RUN_DIR}/method_state}
AMR_FRESH_AGE_MIN=${AMR_FRESH_AGE_MIN:-2}
COMPLETION_FRESH_AGE_MIN=${COMPLETION_FRESH_AGE_MIN:-1}
COMPLETION_FRESH_AGE_MAX=${COMPLETION_FRESH_AGE_MAX:-3}
COMPLETION_MIN_RETRY_COOLDOWN=${COMPLETION_MIN_RETRY_COOLDOWN:-3}
COMPLETION_RECYCLED_TTL=${COMPLETION_RECYCLED_TTL:-12}

RBS_MIN_PROGRESS_M=${RBS_MIN_PROGRESS_M:-1.0}
RBS_SUCCESS_DISTANCE=${RBS_SUCCESS_DISTANCE:-3.0}
RBS_NEAR_BEST_TOLERANCE_M=${RBS_NEAR_BEST_TOLERANCE_M:-0.5}
RBS_DISTANCE_TIE_TOLERANCE_M=${RBS_DISTANCE_TIE_TOLERANCE_M:-0.5}
RBS_MIN_REMAINING_ACTIONS=${RBS_MIN_REMAINING_ACTIONS:-20}
RBS_MIN_REMAINING_TURNS=${RBS_MIN_REMAINING_TURNS:-8}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.42}
FRONTIER_GRADIENT_GUARD_ENABLE=${FRONTIER_GRADIENT_GUARD_ENABLE:-0}
FRONTIER_GRADIENT_GUARD_MODE=${FRONTIER_GRADIENT_GUARD_MODE:-project}
FRONTIER_GRADIENT_GUARD_OBJECTIVE=${FRONTIER_GRADIENT_GUARD_OBJECTIVE:-official}
FRONTIER_GRADIENT_GUARD_START_STEP=${FRONTIER_GRADIENT_GUARD_START_STEP:-21}
FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP=${FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP:-21}
FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO=${FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO:-1.0}
PAC_PROTECTION_MODE=${PAC_PROTECTION_MODE:-route_token_cvar}
PAC_ANCHOR_ENABLE=${PAC_ANCHOR_ENABLE:-1}
PAC_ROUTE_CRITICAL_CHUNKS=${PAC_ROUTE_CRITICAL_CHUNKS:-4}
PAC_ROUTE_SENTINEL_PERIOD=${PAC_ROUTE_SENTINEL_PERIOD:-10}
PAC_ROUTE_RETENTION_COOLDOWN=${PAC_ROUTE_RETENTION_COOLDOWN:-10}
PAC_ROUTE_RETENTION_RISK_THRESHOLD=${PAC_ROUTE_RETENTION_RISK_THRESHOLD:-0.0}
PAC_ROUTE_CAUSAL_MIN_SIBLING_VOTES=${PAC_ROUTE_CAUSAL_MIN_SIBLING_VOTES:-2}
PAC_ROUTE_ONLINE_CAPACITY=${PAC_ROUTE_ONLINE_CAPACITY:-24}
PAC_ROUTE_GRADIENT_MODE=${PAC_ROUTE_GRADIENT_MODE:-diagnostic}
PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP=${PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP:-0}
PAC_ROUTE_CVAR_FRACTION=${PAC_ROUTE_CVAR_FRACTION:-0.50}
PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS=${PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS:-0.0}
PAC_ROUTE_MAX_CORRECTION_RATIO=${PAC_ROUTE_MAX_CORRECTION_RATIO:-1.0}
PAC_ROUTE_MAX_DUAL_UPDATE_RATIO=${PAC_ROUTE_MAX_DUAL_UPDATE_RATIO:-1.0}
STRUCTURAL_MILESTONE_ENABLE=${STRUCTURAL_MILESTONE_ENABLE:-0}
STRUCTURAL_ADAPTIVE_PHASE_ENABLE=${STRUCTURAL_ADAPTIVE_PHASE_ENABLE:-0}
STRUCTURAL_ADAPTIVE_PHASE_MODE=${STRUCTURAL_ADAPTIVE_PHASE_MODE:-maturity_balance}
STRUCTURAL_LIFECYCLE_ENABLE=${STRUCTURAL_LIFECYCLE_ENABLE:-0}
STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE=${STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE:-0}
STRUCTURAL_TERMINAL_BRIDGE_ENABLE=${STRUCTURAL_TERMINAL_BRIDGE_ENABLE:-0}
STRUCTURAL_MAX_RELATIVE_RMS=${STRUCTURAL_MAX_RELATIVE_RMS:-1.0}
STRUCTURAL_GRADIENT_GUARD_ENABLE=${STRUCTURAL_GRADIENT_GUARD_ENABLE:-0}
STRUCTURAL_GRADIENT_GUARD_MODE=${STRUCTURAL_GRADIENT_GUARD_MODE:-project}
STRUCTURAL_GRADIENT_MAX_NORM_RATIO=${STRUCTURAL_GRADIENT_MAX_NORM_RATIO:-1.0}
MOVING_STRUCTURAL_SIGNAL=${MOVING_STRUCTURAL_SIGNAL:-0}
MOVING_CHALLENGER_GATE=${MOVING_CHALLENGER_GATE:-0}
MOVING_TASK_PRIMARY_SIGNAL=${MOVING_TASK_PRIMARY_SIGNAL:-0}
MOVING_MARGINAL_GATE=${MOVING_MARGINAL_GATE:-0}
MOVING_RESIDUAL_FLOW_GATE=${MOVING_RESIDUAL_FLOW_GATE:-0}
MOVING_OPTIMISTIC_LEASE=${MOVING_OPTIMISTIC_LEASE:-0}
RISK_SET_FLOW_ENABLE=${RISK_SET_FLOW_ENABLE:-0}
RESIDUAL_CREDIT_ENABLE=${RESIDUAL_CREDIT_ENABLE:-0}
RESIDUAL_CREDIT_HISTORY_CAP_ENABLE=${RESIDUAL_CREDIT_HISTORY_CAP_ENABLE:-0}
RISK_SET_FLOW_WARMUP_STEPS=${RISK_SET_FLOW_WARMUP_STEPS:-0}
STRUCTURAL_INDEPENDENT_TERMINAL_EDGES=${STRUCTURAL_INDEPENDENT_TERMINAL_EDGES:-0}
RBS_TRAINING_ENABLE=${RBS_TRAINING_ENABLE:-1}
# Activation offload is an execution-only memory safety switch.  It does not
# alter rollout sampling, rewards, losses, batch composition, or optimizer
# semantics; it only stores checkpointed activations on host between uses.
ACTOR_ENABLE_ACTIVATION_OFFLOAD=${ACTOR_ENABLE_ACTIVATION_OFFLOAD:-0}

if [[ "${FULL_TRAINING_STEPS}" != "50" \
   && "${FULL_TRAINING_STEPS}" != "100" \
   && "${FULL_TRAINING_STEPS}" != "350" \
   && "${FULL_TRAINING_STEPS}" != "450" ]]; then
  echo "Formal runs support a 50/100-step post-RL intervention, the original 350-step SFT schedule, or an audited 450-step continuation." >&2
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
if [[ "${FRONTIER_GRADIENT_GUARD_ENABLE}" == "1" \
   && "${DUAL_FRONTIER_ENABLE}" != "1" ]]; then
  echo "Frontier gradient guard requires DUAL_FRONTIER_ENABLE=1." >&2
  exit 2
fi
for structural_flag in \
  STRUCTURAL_MILESTONE_ENABLE \
  STRUCTURAL_ADAPTIVE_PHASE_ENABLE \
  STRUCTURAL_LIFECYCLE_ENABLE \
  STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE \
  STRUCTURAL_TERMINAL_BRIDGE_ENABLE \
  STRUCTURAL_GRADIENT_GUARD_ENABLE \
  RISK_SET_FLOW_ENABLE \
  RESIDUAL_CREDIT_ENABLE \
  RESIDUAL_CREDIT_HISTORY_CAP_ENABLE \
  STRUCTURAL_INDEPENDENT_TERMINAL_EDGES; do
  structural_value=${!structural_flag}
  if [[ "${structural_value}" != "0" && "${structural_value}" != "1" ]]; then
    echo "${structural_flag} must be 0 or 1." >&2
    exit 2
  fi
done
if [[ "${RESIDUAL_CREDIT_HISTORY_CAP_ENABLE}" == "1" && "${RESIDUAL_CREDIT_ENABLE}" != "1" ]]; then
  echo "RCR historical cap requires RESIDUAL_CREDIT_ENABLE=1." >&2
  exit 2
fi
if [[ "${RESIDUAL_CREDIT_ENABLE}" == "1" ]]; then
  if [[ "${RISK_SET_FLOW_ENABLE}" != "0" || "${STRUCTURAL_MILESTONE_ENABLE}" != "0" \
     || "${STRUCTURAL_TERMINAL_BRIDGE_ENABLE}" != "0" || "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" != "0" \
     || "${FRONTIER_GRADIENT_GUARD_ENABLE}" != "0" || "${PAC_ANCHOR_ENABLE}" != "0" \
     || "${STRUCTURAL_INDEPENDENT_TERMINAL_EDGES}" != "1" ]]; then
    echo "RCR requires independent event recording and no additive/auxiliary gradient paths." >&2
    exit 2
  fi
fi
if [[ "${RISK_SET_FLOW_ENABLE}" == "1" ]]; then
  if [[ "${STRUCTURAL_MILESTONE_ENABLE}" == "1" \
     || "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" == "1" ]]; then
    echo "Risk-set flow is mutually exclusive with legacy structural credit/gradient paths." >&2
    exit 2
  fi
  if [[ "${STRUCTURAL_INDEPENDENT_TERMINAL_EDGES}" != "1" ]]; then
    echo "Risk-set flow requires independent terminal edges." >&2
    exit 2
  fi
  if [[ "${DUAL_FRONTIER_ENABLE}" != "1" \
     || "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" \
     || "${MOVING_MARGINAL_GATE}" != "1" \
     || "${MOVING_RESIDUAL_FLOW_GATE}" != "1" ]]; then
    echo "V16 requires moving_anchor_v6 + marginal gate + residual-flow candidate gate." >&2
    exit 2
  fi
  if [[ "${PAC_ANCHOR_ENABLE}" != "0" ]]; then
    echo "V16 keeps Route-CVaR/PAC diagnostic-only and disables its actor path." >&2
    exit 2
  fi
  if [[ "${RBS_TRAINING_ENABLE}" != "0" ]]; then
    echo "V16 first run disables legacy outcome-triggered AMR/RBS actor replacement." >&2
    exit 2
  fi
fi
if [[ "${PAC_ANCHOR_ENABLE}" != "0" && "${PAC_ANCHOR_ENABLE}" != "1" ]]; then
  echo "PAC_ANCHOR_ENABLE must be 0 or 1." >&2
  exit 2
fi
if [[ "${RBS_TRAINING_ENABLE}" != "0" && "${RBS_TRAINING_ENABLE}" != "1" ]]; then
  echo "RBS_TRAINING_ENABLE must be 0 or 1." >&2
  exit 2
fi
if [[ "${STRUCTURAL_ADAPTIVE_PHASE_ENABLE}" == "1" \
   && "${STRUCTURAL_MILESTONE_ENABLE}" != "1" ]]; then
  echo "STRUCTURAL_ADAPTIVE_PHASE_ENABLE requires structural milestones." >&2
  exit 2
fi
if [[ "${STRUCTURAL_ADAPTIVE_PHASE_MODE}" != "maturity_balance" \
   && "${STRUCTURAL_ADAPTIVE_PHASE_MODE}" != "task_energy_deficit" ]]; then
  echo "Unsupported STRUCTURAL_ADAPTIVE_PHASE_MODE=${STRUCTURAL_ADAPTIVE_PHASE_MODE}" >&2
  exit 2
fi
if [[ "${STRUCTURAL_ADAPTIVE_PHASE_ENABLE}" == "1" \
   && ( "${STRUCTURAL_LIFECYCLE_ENABLE}" == "1" \
     || "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" == "1" ) ]]; then
  echo "Adaptive structural phase uses the single-pass V9 objective and forbids lifecycle gradient projection." >&2
  exit 2
fi
if [[ "${STRUCTURAL_ADAPTIVE_PHASE_ENABLE}" == "1" \
   && ( "${DUAL_FRONTIER_ENABLE}" != "1" \
     || "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" ) ]]; then
  echo "Adaptive structural phase requires the moving_anchor_v6 reference sampler." >&2
  exit 2
fi
if [[ "${STRUCTURAL_LIFECYCLE_ENABLE}" == "1" \
   && "${STRUCTURAL_MILESTONE_ENABLE}" != "1" ]]; then
  echo "STRUCTURAL_LIFECYCLE_ENABLE requires structural milestones." >&2
  exit 2
fi
if [[ ( "${STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE}" == "1" \
     || "${STRUCTURAL_TERMINAL_BRIDGE_ENABLE}" == "1" ) \
   && ( "${STRUCTURAL_MILESTONE_ENABLE}" != "1" \
     || "${STRUCTURAL_LIFECYCLE_ENABLE}" == "1" ) ]]; then
  echo "Completion-aligned structural credit requires non-lifecycle structural milestones." >&2
  exit 2
fi
if [[ "${STRUCTURAL_LIFECYCLE_ENABLE}" == "1" \
   && "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" != "1" ]]; then
  echo "Lifecycle structural milestones require the exact structural gradient guard." >&2
  exit 2
fi
if [[ "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" == "1" \
   && ( "${STRUCTURAL_MILESTONE_ENABLE}" != "1" \
     || "${STRUCTURAL_LIFECYCLE_ENABLE}" != "1" ) ]]; then
  echo "Structural gradient guard requires lifecycle structural milestones." >&2
  exit 2
fi
if [[ "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" == "1" \
   && "${FRONTIER_GRADIENT_GUARD_ENABLE}" == "1" ]]; then
  echo "Structural and Frontier gradient guards are mutually exclusive." >&2
  exit 2
fi
if [[ "${STRUCTURAL_GRADIENT_GUARD_MODE}" != "diagnostic" \
   && "${STRUCTURAL_GRADIENT_GUARD_MODE}" != "project" \
   && "${STRUCTURAL_GRADIENT_GUARD_MODE}" != "evidence_adaptive" ]]; then
  echo "Unsupported STRUCTURAL_GRADIENT_GUARD_MODE=${STRUCTURAL_GRADIENT_GUARD_MODE}" >&2
  exit 2
fi
for moving_flag in \
  MOVING_STRUCTURAL_SIGNAL \
  MOVING_CHALLENGER_GATE \
  MOVING_TASK_PRIMARY_SIGNAL \
  MOVING_MARGINAL_GATE \
  MOVING_RESIDUAL_FLOW_GATE \
  MOVING_OPTIMISTIC_LEASE; do
  
  moving_value=${!moving_flag}
  if [[ "${moving_value}" != "0" && "${moving_value}" != "1" ]]; then
    echo "${moving_flag} must be 0 or 1." >&2
    exit 2
  fi
done
if [[ "${MOVING_MARGINAL_GATE}" != "0" && "${MOVING_MARGINAL_GATE}" != "1" ]]; then
  echo "MOVING_MARGINAL_GATE must be 0 or 1." >&2
  exit 2
fi
if [[ "${MOVING_MARGINAL_GATE}" == "1" \
   && "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" ]]; then
  echo "MOVING_MARGINAL_GATE requires moving_anchor_v6." >&2
  exit 2
fi
if [[ "${MOVING_OPTIMISTIC_LEASE}" == "1" ]] \
   && { [[ "${MOVING_MARGINAL_GATE}" != "1" ]] \
     || [[ "${MOVING_RESIDUAL_FLOW_GATE}" != "1" ]] \
     || [[ "${RISK_SET_FLOW_ENABLE}" != "1" ]]; }; then
  echo "MOVING_OPTIMISTIC_LEASE requires risk-set flow plus marginal and residual-flow gates." >&2
  exit 2
fi
if ! [[ "${RISK_SET_FLOW_WARMUP_STEPS}" =~ ^[0-9]+$ ]]; then
  echo "RISK_SET_FLOW_WARMUP_STEPS must be a non-negative integer." >&2
  exit 2
fi
if [[ "${MOVING_STRUCTURAL_SIGNAL}" == "1" \
   && ( "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" \
     || "${STRUCTURAL_MILESTONE_ENABLE}" != "1" ) ]]; then
  echo "MOVING_STRUCTURAL_SIGNAL requires moving_anchor_v6 with structural milestones." >&2
  exit 2
fi
if [[ "${MOVING_CHALLENGER_GATE}" == "1" \
   && "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" ]]; then
  echo "MOVING_CHALLENGER_GATE requires moving_anchor_v6." >&2
  exit 2
fi
if [[ "${MOVING_TASK_PRIMARY_SIGNAL}" == "1" \
   && "${LENGTH_FRONTIER_MODE}" != "moving_anchor_v6" ]]; then
  echo "MOVING_TASK_PRIMARY_SIGNAL requires moving_anchor_v6." >&2
  exit 2
fi
if [[ "${MOVING_TASK_PRIMARY_SIGNAL}" == "1" \
   && "${MOVING_STRUCTURAL_SIGNAL}" == "1" ]]; then
  echo "Moving structural and task-primary signals are mutually exclusive." >&2
  exit 2
fi
if [[ "${ACTOR_ENABLE_ACTIVATION_OFFLOAD}" != "0" \
   && "${ACTOR_ENABLE_ACTIVATION_OFFLOAD}" != "1" ]]; then
  echo "ACTOR_ENABLE_ACTIVATION_OFFLOAD must be 0 or 1." >&2
  exit 2
fi
if [[ "${FRONTIER_GRADIENT_GUARD_MODE}" != "diagnostic" \
   && "${FRONTIER_GRADIENT_GUARD_MODE}" != "project" ]]; then
  echo "Unsupported FRONTIER_GRADIENT_GUARD_MODE=${FRONTIER_GRADIENT_GUARD_MODE}" >&2
  exit 2
fi
if [[ "${FRONTIER_GRADIENT_GUARD_OBJECTIVE}" != "official" \
   && "${FRONTIER_GRADIENT_GUARD_OBJECTIVE}" != "capability_balanced" ]]; then
  echo "Unsupported FRONTIER_GRADIENT_GUARD_OBJECTIVE=${FRONTIER_GRADIENT_GUARD_OBJECTIVE}" >&2
  exit 2
fi
if ! [[ "${RUN_UNTIL_STEP}" =~ ^[0-9]+$ ]] \
  || (( RUN_UNTIL_STEP < 1 || RUN_UNTIL_STEP > FULL_TRAINING_STEPS )); then
  echo "RUN_UNTIL_STEP must be in [1, ${FULL_TRAINING_STEPS}]." >&2
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "Training interpreter is not executable: ${PYTHON}" >&2
  exit 1
fi
for path in \
  "${MODEL_PATH}/config.json" \
  "${TRAIN_PARQUET}" \
  "${VAL_PARQUET}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Required input is missing: ${path}" >&2
    exit 1
  fi
done
if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
  for path in "${RAW_TRAIN_GT}" "${RAW_TRAIN_EPISODES}"; do
    if [[ ! -f "${path}" ]]; then
      echo "Required length-frontier metadata is missing: ${path}" >&2
      exit 1
    fi
  done
fi

source /userdata/chenkq/rae_vln/rae_env.sh
cd "${PROJECT_ROOT}"
mkdir -p "${TMPDIR}" "${RAY_TMPDIR}" "${RUN_DIR}"
export TMPDIR RAY_TMPDIR
export PYTHONUNBUFFERED=1
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
unset RAY_ADDRESS || true

"${PYTHON}" -c \
  'import sys,urllib.request; urllib.request.urlopen(sys.argv[1] + "/health", timeout=5).read()' \
  "${SERVER_URL%/}"
"${PYTHON}" tools/rbs/check_vlnce_server_coverage.py \
  --server-url "${SERVER_URL}" \
  --parquet "${TRAIN_PARQUET}" \
  --parquet "${VAL_PARQUET}"
"${PYTHON}" - "${SERVER_URL%/}" <<'PY'
import json
import sys
import urllib.request

with urllib.request.urlopen(sys.argv[1] + "/capacity", timeout=10) as response:
    payload = json.load(response)
capacity = payload["capacity"]
r2r = capacity["r2r"]
if (
    int(capacity["active_envs"]) != 0
    or int(r2r["in_use"]) != 0
    or int(r2r["free"]) != int(r2r["total"])
    or int(r2r["total"]) < 32
):
    raise RuntimeError(
        "Habitat server is not fully idle or lacks 32 slots: "
        + json.dumps(capacity, sort_keys=True)
    )
print("Habitat capacity gate: ok", json.dumps(capacity, sort_keys=True))
PY

ROOT_OWNED=$(find /userdata/chenkq/rae_vln -user root -print -quit)
if [[ -n "${ROOT_OWNED}" ]]; then
  echo "Root-owned file detected; inspect before training: ${ROOT_OWNED}" >&2
  exit 1
fi

RESUME_OVERRIDES=("trainer.resume_mode=disable")
if [[ -n "${RESUME_FROM_PATH}" ]]; then
  RESUME_FROM_PATH=$(readlink -f "${RESUME_FROM_PATH}")
  for checkpoint_file in \
    "${RESUME_FROM_PATH}/actor/model_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/actor/model_world_size_2_rank_1.pt" \
    "${RESUME_FROM_PATH}/actor/optim_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/actor/optim_world_size_2_rank_1.pt" \
    "${RESUME_FROM_PATH}/actor/extra_state_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/actor/extra_state_world_size_2_rank_1.pt" \
    "${RESUME_FROM_PATH}/data.pt"; do
    if [[ ! -f "${checkpoint_file}" ]]; then
      echo "Incomplete resume checkpoint: ${checkpoint_file}" >&2
      exit 1
    fi
  done
  if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
    method_files=("${RESUME_FROM_PATH}/length_frontier.pt")
    if [[ "${RBS_TRAINING_ENABLE}" == "1" ]]; then
      method_files+=(
        "${RESUME_FROM_PATH}/method_state/amr_rank0.pt"
        "${RESUME_FROM_PATH}/method_state/amr_rank1.pt"
      )
    fi
    if [[ "${RISK_SET_FLOW_ENABLE}" == "1" ]]; then
      method_files+=("${RESUME_FROM_PATH}/risk_set_flow.pt")
    fi
    if [[ "${RESIDUAL_CREDIT_ENABLE}" == "1" ]]; then
      method_files+=("${RESUME_FROM_PATH}/residual_credit_stats.pt")
    fi
    for method_file in "${method_files[@]}"; do
      if [[ ! -f "${method_file}" ]]; then
        echo "Incomplete dual-frontier resume state: ${method_file}" >&2
        exit 1
      fi
    done
    if [[ "${PAC_ANCHOR_ENABLE}" == "1" \
       && ( "${LENGTH_FRONTIER_MODE}" == "pac_v1" \
       || "${LENGTH_FRONTIER_MODE}" == "uplift_anchor_v5" \
       || "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ) \
       && ! -f "${RESUME_FROM_PATH}/pac_anchor.pt" ]]; then
      echo "Incomplete PAC resume state: ${RESUME_FROM_PATH}/pac_anchor.pt" >&2
      exit 1
    fi
    if [[ "${RBS_TRAINING_ENABLE}" == "1" ]]; then
      mkdir -p "${METHOD_STATE_DIR}"
      "${PYTHON}" - \
        "${RESUME_FROM_PATH}/method_state" \
        "${METHOD_STATE_DIR}" \
        "${DUAL_STATE_COMPLETION_ENABLE}" \
        "${RESUME_STEP:-${RESUME_FROM_PATH##*global_step_}}" <<'PY'
import os
import pathlib
import shutil
import sys

source = pathlib.Path(sys.argv[1]).resolve()
target = pathlib.Path(sys.argv[2]).resolve()
completion_enabled = sys.argv[3] == "1"
resume_step = int(sys.argv[4])
allowed = pathlib.Path("/userdata/chenkq").resolve()
if allowed not in source.parents or allowed not in target.parents:
    raise RuntimeError(f"unsafe AMR state path: source={source}, target={target}")
target.mkdir(parents=True, exist_ok=True)
names = ["amr_rank0.pt", "amr_rank1.pt"]
completion_names = ["completion_amr_rank0.pt", "completion_amr_rank1.pt"]
if completion_enabled:
    existing = [(source / name).is_file() for name in completion_names]
    if any(existing) != all(existing):
        raise RuntimeError(
            f"partial completion AMR resume state under {source}: {existing}"
        )
    if all(existing):
        names.extend(completion_names)
    elif resume_step != 250:
        raise RuntimeError(
            "completion AMR may start empty only at the protected step250 fork"
        )
for name in names:
    temporary = target / f".{name}.restore.tmp"
    shutil.copy2(source / name, temporary)
    os.replace(temporary, target / name)
print(
    f"restored AMR rank states: {source} -> {target}; "
    f"completion_initialized_empty={completion_enabled and len(names) == 2}"
)
PY
    fi
  fi
  RESUME_STEP=${RESUME_FROM_PATH##*global_step_}
  if ! [[ "${RESUME_STEP}" =~ ^[0-9]+$ ]] \
    || (( RESUME_STEP >= RUN_UNTIL_STEP )); then
    echo "Resume step must be smaller than RUN_UNTIL_STEP: ${RESUME_STEP}" >&2
    exit 1
  fi
  EXPECTED_ROOT=$(readlink -f "${RUN_DIR}/checkpoints")
  if [[ "$(dirname "${RESUME_FROM_PATH}")" != "${EXPECTED_ROOT}" ]]; then
    if [[ -z "${PROTECTED_EXTERNAL_RESUME_PATH}" ]] \
      || [[ "${RESUME_FROM_PATH}" != "$(readlink -f "${PROTECTED_EXTERNAL_RESUME_PATH}")" ]] \
      || [[ "${RESUME_FROM_PATH}" != /userdata/chenkq/* ]]; then
      echo "Resume checkpoint must belong to ${EXPECTED_ROOT}, or exactly match the protected external fork path." >&2
      exit 1
    fi
    echo "Protected external full-state fork accepted: ${RESUME_FROM_PATH}"
  fi
  RESUME_OVERRIDES=(
    "trainer.resume_mode=resume_path"
    "trainer.resume_from_path=${RESUME_FROM_PATH}"
  )
  LOG_FILE=${RUN_DIR}/train_resume_step${RESUME_STEP}_to${RUN_UNTIL_STEP}.log
else
  if find "${RUN_DIR}/checkpoints" -maxdepth 1 -type d -name 'global_step_*' \
    -print -quit 2>/dev/null | grep -q .; then
    echo "Fresh stage refuses an existing checkpoint tree: ${RUN_DIR}" >&2
    exit 1
  fi
  LOG_FILE=${RUN_DIR}/train_step0_to${RUN_UNTIL_STEP}.log
  if [[ "${DUAL_FRONTIER_ENABLE}" == "1" \
     && "${RBS_TRAINING_ENABLE}" == "1" ]] \
    && find "${METHOD_STATE_DIR}" -maxdepth 1 -type f -name 'amr_rank*.pt' \
      -print -quit 2>/dev/null | grep -q .; then
    echo "Fresh dual-frontier stage refuses existing AMR state: ${METHOD_STATE_DIR}" >&2
    exit 1
  fi
fi
if [[ -e "${LOG_FILE}" ]]; then
  if [[ "${RESUME_RETRY_LOG:-0}" == "1" && -n "${RESUME_FROM_PATH}" ]]; then
    LOG_FILE=${LOG_FILE%.log}_retry_$(date -u +%Y%m%dT%H%M%SZ).log
    if [[ -e "${LOG_FILE}" ]]; then
      echo "Refusing existing timestamped retry log: ${LOG_FILE}" >&2
      exit 1
    fi
    echo "Preserving the previous failed resume log; retry log=${LOG_FILE}"
  else
    echo "Refusing to overwrite log: ${LOG_FILE}" >&2
    exit 1
  fi
fi

nvidia-smi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
df -h /userdata
df -h /dev/shm
ulimit -n

if [[ "${RESIDUAL_CREDIT_ENABLE}" == "1" ]]; then
  echo "method=Residual Credit Redistribution GRPO"
  echo "credit=sequential current-G4 residual decomposition; no additive credit"
  echo "sampling=unchanged V15 marginal gate + four-new AMR"
elif [[ "${RISK_SET_FLOW_ENABLE}" == "1" ]]; then
  echo "method=Residual Capability-Flow GRPO v16-GC"
  if [[ "${MOVING_OPTIMISTIC_LEASE}" == "1" ]]; then
    echo "sampling=residual-guided UCB lease, fixed-G4 trial, LCB deployment versus displaced Uniform"
  else
    echo "sampling=residual-guided, precommitted fixed-G4 trial, conservative same-bin deployment"
  fi
  echo "credit=current-G4 conditional task-advantage flow; independent terminal edge"
  echo "flow_warmup_steps=${RISK_SET_FLOW_WARMUP_STEPS}"
  echo "legacy_rbs_amr_actor=disabled"
elif [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
  echo "method=Length-Calibrated Dual-Frontier GRPO"
  echo "outer=raw-GT five-bin Direction-Aware Length Frontier"
  echo "inner=Adaptive Maturation 4-new suffix; max one first-retry replacement"
  echo "length_frontier_mode=${LENGTH_FRONTIER_MODE}"
  echo "dual_state_completion=${DUAL_STATE_COMPLETION_ENABLE}"
else
  echo "method=Counterfactual Budget-Preserving RBS (C)"
fi
echo "initial_model=${MODEL_PATH} (checkpoint weights; no SFT/expert loss)"
if [[ -n "${RESUME_FROM_PATH}" ]]; then
  echo "optimizer_initialization=restored_from_full_training_checkpoint"
else
  echo "optimizer_initialization=fresh_for_this_training_schedule"
fi
echo "official_normal_budget=min(2*GT,120),turns=40,retries=2"
if [[ "${RISK_SET_FLOW_ENABLE}" == "1" ]]; then
  echo "actor_group=fixed G4; trial/deployed intervention never outcome-resampled"
  echo "screening=historical passive Uniform/reference evidence; sampling only"
elif [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
  echo "AMR_group=4 current-policy new suffixes; no historical anchor"
  echo "AMR_replaces=max one first-retry slot globally; AMR_0of4 returns current initial episode to official second retry"
else
  echo "C_group=original_failed_suffix+3_resampled_suffixes"
  echo "C_replaces=first_retry_only; C_0of4_fallback=official_second_retry"
fi
echo "C_thresholds=progress${RBS_MIN_PROGRESS_M},success_distance${RBS_SUCCESS_DISTANCE},near_best${RBS_NEAR_BEST_TOLERANCE_M},distance_tie${RBS_DISTANCE_TIE_TOLERANCE_M},remaining_actions${RBS_MIN_REMAINING_ACTIONS},remaining_turns${RBS_MIN_REMAINING_TURNS}"
echo "prefix_policy_loss=masked; strict_physical_and_model_context_replay=true"
echo "full_schedule=${FULL_TRAINING_STEPS}; run_until=${RUN_UNTIL_STEP}"
echo "trainer_gpus=${CUDA_VISIBLE_DEVICES}; Habitat server GPUs=${TRAIN_SERVER_GPUS:-externally_assigned}"
echo "train_parquet=${TRAIN_PARQUET}"
echo "validation_parquet=${VAL_PARQUET} (external official evaluator)"
echo "run_dir=${RUN_DIR}"
echo "log_file=${LOG_FILE}"
echo "resume_from_path=${RESUME_FROM_PATH:-disabled}"
echo "frontier_gradient_guard_enable=${FRONTIER_GRADIENT_GUARD_ENABLE}"
echo "frontier_gradient_guard_mode=${FRONTIER_GRADIENT_GUARD_MODE}"
echo "frontier_gradient_guard_objective=${FRONTIER_GRADIENT_GUARD_OBJECTIVE}"
echo "frontier_gradient_guard_start_step=${FRONTIER_GRADIENT_GUARD_START_STEP}"
echo "frontier_gradient_guard_apply_after_step=${FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP}"
echo "frontier_gradient_guard_max_correction_ratio=${FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO}"
echo "pac_protection_mode=${PAC_PROTECTION_MODE}"
echo "pac_anchor_enable=${PAC_ANCHOR_ENABLE}"
echo "pac_route_gradient_mode=${PAC_ROUTE_GRADIENT_MODE}"
echo "pac_route_gradient_apply_after_step=${PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP}"
echo "pac_route_cvar_fraction=${PAC_ROUTE_CVAR_FRACTION}"
echo "pac_route_closed_loop_max_gain_nats=${PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS}"
echo "pac_route_max_correction_ratio=${PAC_ROUTE_MAX_CORRECTION_RATIO}"
echo "pac_route_max_dual_update_ratio=${PAC_ROUTE_MAX_DUAL_UPDATE_RATIO}"
echo "pac_route_causal_min_sibling_votes=${PAC_ROUTE_CAUSAL_MIN_SIBLING_VOTES}"
echo "pac_route_online_capacity=${PAC_ROUTE_ONLINE_CAPACITY}"
echo "structural_milestone_enable=${STRUCTURAL_MILESTONE_ENABLE}"
echo "structural_adaptive_phase_enable=${STRUCTURAL_ADAPTIVE_PHASE_ENABLE}"
echo "structural_adaptive_phase_mode=${STRUCTURAL_ADAPTIVE_PHASE_MODE}"
echo "structural_lifecycle_enable=${STRUCTURAL_LIFECYCLE_ENABLE}"
echo "structural_downstream_consistency_enable=${STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE}"
echo "structural_terminal_bridge_enable=${STRUCTURAL_TERMINAL_BRIDGE_ENABLE}"
echo "structural_gradient_guard_enable=${STRUCTURAL_GRADIENT_GUARD_ENABLE}"
echo "structural_gradient_guard_mode=${STRUCTURAL_GRADIENT_GUARD_MODE}"
echo "structural_gradient_max_norm_ratio=${STRUCTURAL_GRADIENT_MAX_NORM_RATIO}"
echo "moving_structural_signal=${MOVING_STRUCTURAL_SIGNAL}"
echo "moving_challenger_gate=${MOVING_CHALLENGER_GATE}"
echo "moving_task_primary_signal=${MOVING_TASK_PRIMARY_SIGNAL}"
echo "moving_marginal_gate=${MOVING_MARGINAL_GATE}"
echo "moving_residual_flow_gate=${MOVING_RESIDUAL_FLOW_GATE}"
echo "moving_optimistic_lease=${MOVING_OPTIMISTIC_LEASE}"
echo "risk_set_flow_enable=${RISK_SET_FLOW_ENABLE}"
echo "structural_independent_terminal_edges=${STRUCTURAL_INDEPENDENT_TERMINAL_EDGES}"
echo "rbs_training_enable=${RBS_TRAINING_ENABLE}"

DUAL_FRONTIER_OVERRIDES=()
if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
  LENGTH_FRONTIER_MAX_SLOTS=2
  if [[ "${LENGTH_FRONTIER_MODE}" == "progressive_v3" ]]; then
    LENGTH_FRONTIER_MAX_SLOTS=3
  fi
  LENGTH_FRONTIER_MIN_SLOTS=2
  LENGTH_FRONTIER_EXPLORATION_SLOTS=$([[ ${LENGTH_FRONTIER_MODE} == pac_v1 ]] && echo 0 || echo 1)
  LENGTH_FRONTIER_WARMUP_STEPS=$([[ ${LENGTH_FRONTIER_MODE} == pac_v1 ]] && echo 0 || echo 20)
  LENGTH_FRONTIER_CONTROLLER_PERIOD=20
  if [[ "${LENGTH_FRONTIER_MODE}" == "constrained_v4" ]]; then
    LENGTH_FRONTIER_MIN_SLOTS=0
    LENGTH_FRONTIER_MAX_SLOTS=2
    LENGTH_FRONTIER_EXPLORATION_SLOTS=0
    LENGTH_FRONTIER_WARMUP_STEPS=0
  fi
  if [[ "${LENGTH_FRONTIER_MODE}" == "uplift_anchor_v5" ]]; then
    LENGTH_FRONTIER_MIN_SLOTS=0
    LENGTH_FRONTIER_MAX_SLOTS=2
    LENGTH_FRONTIER_EXPLORATION_SLOTS=0
    LENGTH_FRONTIER_WARMUP_STEPS=20
  fi
  if [[ "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ]]; then
    LENGTH_FRONTIER_MIN_SLOTS=$([[ ${MOVING_MARGINAL_GATE} == 1 ]] && echo 0 || echo 1)
    LENGTH_FRONTIER_MAX_SLOTS=2
    LENGTH_FRONTIER_EXPLORATION_SLOTS=0
    LENGTH_FRONTIER_WARMUP_STEPS=${LENGTH_FRONTIER_WARMUP_STEPS_OVERRIDE:-20}
    LENGTH_FRONTIER_CONTROLLER_PERIOD=10
  fi
  DUAL_FRONTIER_OVERRIDES=(
    "data.length_frontier.enable=true"
    "data.length_frontier.raw_gt_path=${RAW_TRAIN_GT}"
    "data.length_frontier.train_episodes_path=${RAW_TRAIN_EPISODES}"
    "data.length_frontier.seed=${SEED}"
    "data.length_frontier.sampling_mode=${LENGTH_FRONTIER_MODE}"
    "data.length_frontier.min_frontier_slots=${LENGTH_FRONTIER_MIN_SLOTS}"
    "data.length_frontier.max_frontier_slots=${LENGTH_FRONTIER_MAX_SLOTS}"
    "data.length_frontier.exploration_slots=${LENGTH_FRONTIER_EXPLORATION_SLOTS}"
    "data.length_frontier.warmup_steps=${LENGTH_FRONTIER_WARMUP_STEPS}"
    "data.length_frontier.controller_period=${LENGTH_FRONTIER_CONTROLLER_PERIOD}"
    "data.length_frontier.progressive_history_steps=50"
    "data.length_frontier.progressive_min_groups=20"
    "data.length_frontier.progressive_min_mixed_groups=5"
    "data.length_frontier.progressive_bootstrap_samples=1000"
    "data.length_frontier.progressive_ci_lower=0.10"
    "data.length_frontier.progressive_ci_upper=0.90"
    "data.length_frontier.progressive_promotion_windows=${PROGRESSIVE_PROMOTION_WINDOWS:-2}"
    "data.length_frontier.progressive_rollback_windows=${PROGRESSIVE_ROLLBACK_WINDOWS:-3}"
    "data.length_frontier.progressive_cooldown_steps=${PROGRESSIVE_COOLDOWN_STEPS:-20}"
    "data.length_frontier.progressive_hard_slot_r_high=${PROGRESSIVE_HARD_SLOT_R_HIGH:-0.50}"
    "data.length_frontier.progressive_hard_slot_r_low=${PROGRESSIVE_HARD_SLOT_R_LOW:-0.45}"
    "data.length_frontier.progressive_hard_slot_tail_margin=${PROGRESSIVE_HARD_SLOT_TAIL_MARGIN:-0.03}"
    "data.length_frontier.progressive_hard_slot_windows=2"
    "data.length_frontier.progressive_probe_ratio=${PROGRESSIVE_PROBE_RATIO:-0.80}"
    "data.length_frontier.progressive_probe_probability=${PROGRESSIVE_PROBE_PROBABILITY:-0.80}"
    "data.length_frontier.progressive_probe_score_threshold=0.75"
    "data.length_frontier.progressive_transition_lcb_ratio=0.70"
    "data.length_frontier.progressive_rollback_ratio=0.70"
    "data.length_frontier.progressive_rollback_probability=0.20"
    "data.length_frontier.constrained_min_groups=${CONSTRAINED_MIN_GROUPS:-8}"
    "data.length_frontier.constrained_min_mixed_groups=${CONSTRAINED_MIN_MIXED_GROUPS:-2}"
    "data.length_frontier.constrained_max_sim_cost_ratio=${CONSTRAINED_MAX_SIM_COST_RATIO:-1.50}"
    "data.length_frontier.constrained_max_token_cost_ratio=${CONSTRAINED_MAX_TOKEN_COST_RATIO:-1.50}"
    "data.length_frontier.constrained_reserved_amr_slots=${CONSTRAINED_RESERVED_AMR_SLOTS:-1}"
    "data.length_frontier.uplift_min_relative_gain=${UPLIFT_MIN_RELATIVE_GAIN:-0.05}"
    "data.length_frontier.uplift_deploy_probability=${UPLIFT_DEPLOY_PROBABILITY:-0.80}"
    "data.length_frontier.moving_structural_signal=$([[ ${MOVING_STRUCTURAL_SIGNAL} == 1 ]] && echo true || echo false)"
    "data.length_frontier.moving_challenger_gate=$([[ ${MOVING_CHALLENGER_GATE} == 1 ]] && echo true || echo false)"
    "data.length_frontier.moving_task_primary_signal=$([[ ${MOVING_TASK_PRIMARY_SIGNAL} == 1 ]] && echo true || echo false)"
    "data.length_frontier.moving_marginal_gate=$([[ ${MOVING_MARGINAL_GATE} == 1 ]] && echo true || echo false)"
    "data.length_frontier.moving_residual_flow_gate=$([[ ${MOVING_RESIDUAL_FLOW_GATE} == 1 ]] && echo true || echo false)"
    "data.length_frontier.moving_optimistic_lease=$([[ ${MOVING_OPTIMISTIC_LEASE} == 1 ]] && echo true || echo false)"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.enable=true"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.state_dir=${METHOD_STATE_DIR}"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.seed=${SEED}"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.fresh_age_min=${AMR_FRESH_AGE_MIN}"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.enable=$([[ ${DUAL_STATE_COMPLETION_ENABLE} == 1 ]] && echo true || echo false)"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.state_dir=${METHOD_STATE_DIR}"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.seed=$((SEED + 100000))"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.fresh_age_min=${COMPLETION_FRESH_AGE_MIN}"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.fresh_age_max=${COMPLETION_FRESH_AGE_MAX}"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.min_retry_cooldown=${COMPLETION_MIN_RETRY_COOLDOWN}"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.recycled_absolute_ttl=${COMPLETION_RECYCLED_TTL}"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.max_attempts=2"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.goal_distance=3.0"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.min_remaining_actions=4"
    "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.maturation.completion.min_remaining_turns=2"
  )
  if [[ "${PAC_ANCHOR_ENABLE}" == "1" \
     && ( "${LENGTH_FRONTIER_MODE}" == "pac_v1" \
     || "${LENGTH_FRONTIER_MODE}" == "uplift_anchor_v5" \
     || "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ) ]]; then
    DUAL_FRONTIER_OVERRIDES+=(
      "algorithm.pac_anchor.enable=true"
      "algorithm.pac_anchor.protection_mode=${PAC_PROTECTION_MODE}"
      "algorithm.pac_anchor.seed=${SEED}"
      "algorithm.pac_anchor.capacity=${PAC_ANCHOR_CAPACITY:-16}"
      "algorithm.pac_anchor.margin_nats=${PAC_ANCHOR_MARGIN_NATS:-0.02}"
      "algorithm.pac_anchor.dual_init=${PAC_ANCHOR_DUAL_INIT:-0.05}"
      "algorithm.pac_anchor.dual_lr=${PAC_ANCHOR_DUAL_LR:-0.02}"
      "algorithm.pac_anchor.dual_max=${PAC_ANCHOR_DUAL_MAX:-0.50}"
      "algorithm.pac_anchor.target_violation=${PAC_ANCHOR_TARGET_VIOLATION:-0.005}"
      "algorithm.pac_anchor.warmup_steps=${PAC_ANCHOR_WARMUP_STEPS:-2}"
      "algorithm.pac_anchor.max_context_tokens=${PAC_ANCHOR_MAX_CONTEXT_TOKENS:-3200}"
      "algorithm.pac_anchor.prefer_length_bins=${PAC_ANCHOR_PREFER_LENGTH_BINS:-[4,3,2,1,0]}"
      "algorithm.pac_anchor.min_anchor_age_steps=${PAC_ANCHOR_MIN_AGE_STEPS:-5}"
      "algorithm.pac_anchor.max_bin_check_gap_steps=${PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS:-5}"
      "algorithm.pac_anchor.bin_drift_ema_decay=${PAC_ANCHOR_BIN_DRIFT_EMA_DECAY:-0.80}"
      "algorithm.pac_anchor.critical_chunks_per_route=${PAC_ROUTE_CRITICAL_CHUNKS}"
      "algorithm.pac_anchor.sentinel_period_steps=${PAC_ROUTE_SENTINEL_PERIOD}"
      "algorithm.pac_anchor.retention_cooldown_steps=${PAC_ROUTE_RETENTION_COOLDOWN}"
      "algorithm.pac_anchor.retention_risk_threshold=${PAC_ROUTE_RETENTION_RISK_THRESHOLD}"
      "algorithm.pac_anchor.causal_min_sibling_votes=${PAC_ROUTE_CAUSAL_MIN_SIBLING_VOTES}"
      "algorithm.pac_anchor.online_capacity=${PAC_ROUTE_ONLINE_CAPACITY}"
      "actor_rollout_ref.actor.pac_anchor_loss.enable=true"
      "actor_rollout_ref.actor.pac_anchor_loss.protection_mode=${PAC_PROTECTION_MODE}"
      "actor_rollout_ref.actor.pac_anchor_loss.tail_fraction=${PAC_ANCHOR_TAIL_FRACTION:-0.20}"
      "actor_rollout_ref.actor.pac_anchor_loss.gradient_mode=${PAC_ROUTE_GRADIENT_MODE}"
      "actor_rollout_ref.actor.pac_anchor_loss.snapshot_device=cpu"
      "actor_rollout_ref.actor.pac_anchor_loss.apply_after_step=${PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP}"
      "actor_rollout_ref.actor.pac_anchor_loss.critical_cvar_fraction=${PAC_ROUTE_CVAR_FRACTION}"
      "actor_rollout_ref.actor.pac_anchor_loss.closed_loop_max_gain_nats=${PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS}"
      "actor_rollout_ref.actor.pac_anchor_loss.max_correction_ratio=${PAC_ROUTE_MAX_CORRECTION_RATIO}"
      "actor_rollout_ref.actor.pac_anchor_loss.max_dual_update_ratio=${PAC_ROUTE_MAX_DUAL_UPDATE_RATIO}"
      "actor_rollout_ref.actor.pac_anchor_loss.per_block_every=5"
    )
  fi
fi

FRONTIER_GRADIENT_OVERRIDES=()
if [[ "${FRONTIER_GRADIENT_GUARD_ENABLE}" == "1" ]]; then
  FRONTIER_GRADIENT_OVERRIDES=(
    "actor_rollout_ref.actor.ract_gradient_repair.enable=false"
    "actor_rollout_ref.actor.frontier_gradient_guard.enable=true"
    "actor_rollout_ref.actor.frontier_gradient_guard.mode=${FRONTIER_GRADIENT_GUARD_MODE}"
    "actor_rollout_ref.actor.frontier_gradient_guard.objective_mode=${FRONTIER_GRADIENT_GUARD_OBJECTIVE}"
    "actor_rollout_ref.actor.frontier_gradient_guard.snapshot_device=cpu"
    "actor_rollout_ref.actor.frontier_gradient_guard.start_step=${FRONTIER_GRADIENT_GUARD_START_STEP}"
    "actor_rollout_ref.actor.frontier_gradient_guard.apply_after_step=${FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP}"
    "actor_rollout_ref.actor.frontier_gradient_guard.max_correction_ratio=${FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO}"
    "actor_rollout_ref.actor.frontier_gradient_guard.per_block_every=5"
  )
fi

STRUCTURAL_GRADIENT_OVERRIDES=()
if [[ "${STRUCTURAL_GRADIENT_GUARD_ENABLE}" == "1" ]]; then
  STRUCTURAL_GRADIENT_OVERRIDES=(
    "actor_rollout_ref.actor.ract_gradient_repair.enable=false"
    "actor_rollout_ref.actor.frontier_gradient_guard.enable=false"
    "actor_rollout_ref.actor.structural_gradient_guard.enable=true"
    "actor_rollout_ref.actor.structural_gradient_guard.mode=${STRUCTURAL_GRADIENT_GUARD_MODE}"
    "actor_rollout_ref.actor.structural_gradient_guard.snapshot_device=cpu"
    "actor_rollout_ref.actor.structural_gradient_guard.max_structural_norm_ratio=${STRUCTURAL_GRADIENT_MAX_NORM_RATIO}"
    "actor_rollout_ref.actor.structural_gradient_guard.per_block_every=5"
  )
fi

CHECKPOINT_SAVE_OVERRIDES=()
if [[ -n "${CHECKPOINT_SAVE_STEPS}" ]]; then
  if [[ ! "${CHECKPOINT_SAVE_STEPS}" =~ ^\[[0-9]+(,[0-9]+)*\]$ ]]; then
    echo "CHECKPOINT_SAVE_STEPS must look like [150,250,350]; got ${CHECKPOINT_SAVE_STEPS}" >&2
    exit 2
  fi
  CHECKPOINT_SAVE_OVERRIDES=("+trainer.save_steps=${CHECKPOINT_SAVE_STEPS}")
  echo "checkpoint_save_steps=${CHECKPOINT_SAVE_STEPS} (explicit sparse schedule)"
fi

METHOD_STATE_SNAPSHOT_DIR=
RESUME_LR_OVERRIDES=()
if [[ -n "${ACTOR_RESUME_LR:-}" ]]; then
  [[ -n "${RESUME_FROM_PATH}" ]] || { echo "ACTOR_RESUME_LR requires full-state resume" >&2; exit 2; }
  RESUME_LR_OVERRIDES=(
    "actor_rollout_ref.actor.optim.lr=${ACTOR_RESUME_LR}"
    "+actor_rollout_ref.actor.optim.resume_lr=${ACTOR_RESUME_LR}"
  )
fi
if [[ "${RBS_TRAINING_ENABLE}" == "1" ]]; then
  METHOD_STATE_SNAPSHOT_DIR=${METHOD_STATE_DIR}
fi

ACTIVEVLN_METHOD_STATE_DIR="${METHOD_STATE_SNAPSHOT_DIR}" \
ACTIVEVLN_COMPLETION_METHOD_STATE_ENABLED="${DUAL_STATE_COMPLETION_ENABLE}" \
"${PYTHON}" -m verl.trainer.main_ppo \
  --config-path "${PROJECT_ROOT}/examples/vlnce" \
  --config-name train_vlnce_official_2gpu_h800.yaml \
  "${RESUME_LR_OVERRIDES[@]}" \
  "data.train_files=[${TRAIN_PARQUET}]" \
  "data.val_files=[${VAL_PARQUET}]" \
  "data.train_batch_size=8" \
  "data.seed=${SEED}" \
  "data.shuffle=false" \
  "actor_rollout_ref.model.path=${MODEL_PATH}" \
  "actor_rollout_ref.model.enable_activation_offload=$([[ ${ACTOR_ENABLE_ACTIVATION_OFFLOAD} == 1 ]] && echo true || echo false)" \
  "actor_rollout_ref.rollout.seed=${SEED}" \
  "actor_rollout_ref.rollout.n=4" \
  "actor_rollout_ref.rollout.agent.base_url=${SERVER_URL}" \
  "actor_rollout_ref.rollout.agent.enable_dynamic_sampling=true" \
  "actor_rollout_ref.rollout.agent.max_sample_attempts=2" \
  "actor_rollout_ref.rollout.agent.dynamic_sampling_fixed_g4_roles=$([[ ${RISK_SET_FLOW_ENABLE} == 1 ]] && echo '[moving_frontier_trial,moving_frontier_marginal]' || echo '[]')" \
  "actor_rollout_ref.rollout.agent.enable_fallback=false" \
  "actor_rollout_ref.rollout.agent.unmask_gt_actions=false" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.enable=false" \
  "actor_rollout_ref.rollout.agent.rbs.enable=$([[ ${RBS_TRAINING_ENABLE} == 1 ]] && echo true || echo false)" \
  "actor_rollout_ref.rollout.agent.rbs.collect_trace=$([[ ${RBS_TRAINING_ENABLE} == 1 ]] && echo true || echo false)" \
  "actor_rollout_ref.rollout.agent.rbs.strict_replay_validation=true" \
  "actor_rollout_ref.rollout.agent.rbs.require_success_group=true" \
  "actor_rollout_ref.rollout.agent.rbs.mask_zero_success_groups=false" \
  "actor_rollout_ref.rollout.agent.rbs.mining.enable=false" \
  "actor_rollout_ref.rollout.agent.rbs.online.enable=$([[ ${RBS_TRAINING_ENABLE} == 1 ]] && echo true || echo false)" \
  "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.enable=$([[ ${RBS_TRAINING_ENABLE} == 1 ]] && echo true || echo false)" \
  "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.min_progress_m=${RBS_MIN_PROGRESS_M}" \
  "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.success_distance=${RBS_SUCCESS_DISTANCE}" \
  "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.near_best_tolerance_m=${RBS_NEAR_BEST_TOLERANCE_M}" \
  "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.distance_tie_tolerance_m=${RBS_DISTANCE_TIE_TOLERANCE_M}" \
  "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.min_remaining_actions=${RBS_MIN_REMAINING_ACTIONS}" \
  "actor_rollout_ref.rollout.agent.rbs.online.counterfactual.min_remaining_turns=${RBS_MIN_REMAINING_TURNS}" \
  "algorithm.structural_milestone.enable=$([[ ${STRUCTURAL_MILESTONE_ENABLE} == 1 ]] && echo true || echo false)" \
  "algorithm.structural_milestone.adaptive_phase_enable=$([[ ${STRUCTURAL_ADAPTIVE_PHASE_ENABLE} == 1 ]] && echo true || echo false)" \
  "algorithm.structural_milestone.adaptive_phase_mode=${STRUCTURAL_ADAPTIVE_PHASE_MODE}" \
  "algorithm.structural_milestone.lifecycle_enable=$([[ ${STRUCTURAL_LIFECYCLE_ENABLE} == 1 ]] && echo true || echo false)" \
  "algorithm.structural_milestone.downstream_consistency_enable=$([[ ${STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE} == 1 ]] && echo true || echo false)" \
  "algorithm.structural_milestone.terminal_bridge_enable=$([[ ${STRUCTURAL_TERMINAL_BRIDGE_ENABLE} == 1 ]] && echo true || echo false)" \
  "algorithm.structural_milestone.max_relative_rms=${STRUCTURAL_MAX_RELATIVE_RMS}" \
  "algorithm.risk_set_flow.enable=$([[ ${RISK_SET_FLOW_ENABLE} == 1 ]] && echo true || echo false)" \
  "algorithm.residual_credit.enable=$([[ ${RESIDUAL_CREDIT_ENABLE} == 1 ]] && echo true || echo false)" \
  "algorithm.residual_credit.mode=${RESIDUAL_CREDIT_MODE:-residual}" \
  "algorithm.residual_credit.shrinkage=${RESIDUAL_CREDIT_SHRINKAGE:-true}" \
  "algorithm.residual_credit.history_cap.enable=$([[ ${RESIDUAL_CREDIT_HISTORY_CAP_ENABLE} == 1 ]] && echo true || echo false)" \
  "algorithm.risk_set_flow.gamma=${RISK_SET_FLOW_GAMMA:-0.95}" \
  "algorithm.risk_set_flow.warmup_steps=${RISK_SET_FLOW_WARMUP_STEPS}" \
  "algorithm.risk_set_flow.allow_bootstrap_on_missing_state=$([[ ${RISK_SET_FLOW_ALLOW_BOOTSTRAP_ON_MISSING_STATE:-0} == 1 ]] && echo true || echo false)" \
  "actor_rollout_ref.rollout.agent.structural_milestone.enable=$([[ ${STRUCTURAL_MILESTONE_ENABLE} == 1 || ${RISK_SET_FLOW_ENABLE} == 1 || ${RESIDUAL_CREDIT_ENABLE} == 1 ]] && echo true || echo false)" \
  "actor_rollout_ref.rollout.agent.structural_milestone.independent_terminal_edges=$([[ ${STRUCTURAL_INDEPENDENT_TERMINAL_EDGES} == 1 ]] && echo true || echo false)" \
  "${DUAL_FRONTIER_OVERRIDES[@]}" \
  "${FRONTIER_GRADIENT_OVERRIDES[@]}" \
  "${STRUCTURAL_GRADIENT_OVERRIDES[@]}" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.enable=false" \
  "actor_rollout_ref.rollout.agent.sgca.use_clause_state=false" \
  "actor_rollout_ref.rollout.agent.reward.reward_type=weighted_success_ndtw" \
  "actor_rollout_ref.rollout.agent.reward.success_reward_base=15" \
  "actor_rollout_ref.rollout.agent.reward.ndtw_reward_base=0" \
  "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
  "trainer.n_gpus_per_node=2" \
  "trainer.total_training_steps=${FULL_TRAINING_STEPS}" \
  "trainer.run_until_step=${RUN_UNTIL_STEP}" \
  "trainer.total_epochs=1" \
  "trainer.save_freq=${SAVE_FREQ}" \
  "${CHECKPOINT_SAVE_OVERRIDES[@]}" \
  "trainer.test_freq=-1" \
  "trainer.save_best_only=false" \
  "trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP}" \
  "trainer.max_critic_ckpt_to_keep=${MAX_CRITIC_CKPT_TO_KEEP}" \
  "trainer.logger=['console']" \
  "trainer.project_name=activevln_counterfactual_rbs" \
  "trainer.experiment_name=${EXPERIMENT_NAME}" \
  "trainer.default_local_dir=${RUN_DIR}/checkpoints" \
  "${RESUME_OVERRIDES[@]}" \
  "ray_init.num_cpus=8" \
  "+ray_init._temp_dir=${RAY_TMPDIR}" 2>&1 | tee "${LOG_FILE}"

CHECKPOINT=${RUN_DIR}/checkpoints/global_step_${RUN_UNTIL_STEP}
if [[ ! -f "${CHECKPOINT}/data.pt" ]] \
  || [[ ! -f "${CHECKPOINT}/actor/huggingface/config.json" ]]; then
  echo "Stage ended without a complete step-${RUN_UNTIL_STEP} checkpoint." >&2
  exit 1
fi
if [[ "${DUAL_FRONTIER_ENABLE}" == "1" ]]; then
  if [[ ! -f "${CHECKPOINT}/length_frontier.pt" ]]; then
    echo "Dual-frontier checkpoint lacks length controller state." >&2
    exit 1
  fi
  if [[ "${PAC_ANCHOR_ENABLE}" == "1" \
     && ( "${LENGTH_FRONTIER_MODE}" == "pac_v1" \
     || "${LENGTH_FRONTIER_MODE}" == "uplift_anchor_v5" \
     || "${LENGTH_FRONTIER_MODE}" == "moving_anchor_v6" ) \
     && ! -f "${CHECKPOINT}/pac_anchor.pt" ]]; then
    echo "PAC checkpoint lacks anchor-memory state." >&2
    exit 1
  fi
  if [[ "${RBS_TRAINING_ENABLE}" == "1" ]]; then
    "${PYTHON}" - \
      "${METHOD_STATE_DIR}" \
      "${CHECKPOINT}/method_state" \
      "${RUN_UNTIL_STEP}" \
      "${DUAL_STATE_COMPLETION_ENABLE}" <<'PY'
import os
import pathlib
import shutil
import sys
import torch

source = pathlib.Path(sys.argv[1]).resolve()
target = pathlib.Path(sys.argv[2]).resolve()
expected_step = int(sys.argv[3])
completion_enabled = sys.argv[4] == "1"
allowed = pathlib.Path("/userdata/chenkq").resolve()
if allowed not in source.parents or allowed not in target.parents:
    raise RuntimeError(f"unsafe AMR checkpoint path: source={source}, target={target}")
target.mkdir(parents=True, exist_ok=True)
names = ["amr_rank0.pt", "amr_rank1.pt"]
if completion_enabled:
    names += ["completion_amr_rank0.pt", "completion_amr_rank1.pt"]
for name in names:
    source_file = source / name
    if not source_file.is_file():
        raise RuntimeError(f"missing AMR rank state: {source_file}")
    state = torch.load(source_file, map_location="cpu", weights_only=False)
    if int(state.get("persisted_optimizer_step", -1)) != expected_step:
        raise RuntimeError(
            f"AMR state/checkpoint step mismatch for {name}: "
            f"{state.get('persisted_optimizer_step')} != {expected_step}"
        )
    temporary = target / f".{name}.checkpoint.tmp"
    shutil.copy2(source_file, temporary)
    os.replace(temporary, target / name)
print(f"checkpointed AMR rank states at step {expected_step}: {target}")
PY
  fi
fi
echo "stage_checkpoint=${CHECKPOINT}"
