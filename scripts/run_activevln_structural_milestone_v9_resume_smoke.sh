#!/usr/bin/env bash
set -euo pipefail

# One real optimizer-step continuation smoke.  It intentionally resumes the
# exact protected V6.1 step350 state so token alignment, milestone tracking,
# optimizer restoration, AMR restoration, Route-CVaR, backward, and checkpoint
# serialization are all exercised together before the formal step400 run.

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
TRAIN_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python
SOURCE=/userdata/chenkq/rae_vln/logs/activevln_moving_anchor_v6/activevln_moving_anchor_v6_1_sft_seed2026_step350_official613_20260816_moving_anchor_v6_1/checkpoints/global_step_350
RUN_TAG=${RUN_TAG:-20260825_structural_milestone_v9_resume_smoke}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_structural_milestone_v9_from350_step351_${RUN_TAG}}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_structural_milestone_v9_smoke}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
SERVER_LOG=${RUN_DIR}/server.log
SERVER_URL=http://127.0.0.1:5001
SERVER_PID=

stop_server() {
  local pid=${SERVER_PID:-}
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    return
  fi
  echo "Stopping exact smoke Habitat process group PGID=${pid}"
  ps -o user,pid,ppid,pgid,stat,etime,args -g "${pid}" || true
  kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 "${pid}" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "${pid}" 2>/dev/null; then
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  fi
  wait "${pid}" 2>/dev/null || true
}
trap stop_server EXIT INT TERM HUP

if [[ -e "${RUN_DIR}" ]]; then
  echo "Refusing to overwrite structural smoke directory: ${RUN_DIR}" >&2
  exit 1
fi
for path in \
  "${SOURCE}/actor/model_world_size_2_rank_0.pt" \
  "${SOURCE}/actor/model_world_size_2_rank_1.pt" \
  "${SOURCE}/actor/optim_world_size_2_rank_0.pt" \
  "${SOURCE}/actor/optim_world_size_2_rank_1.pt" \
  "${SOURCE}/actor/extra_state_world_size_2_rank_0.pt" \
  "${SOURCE}/actor/extra_state_world_size_2_rank_1.pt" \
  "${SOURCE}/data.pt" \
  "${SOURCE}/length_frontier.pt" \
  "${SOURCE}/pac_anchor.pt" \
  "${SOURCE}/method_state/amr_rank0.pt" \
  "${SOURCE}/method_state/amr_rank1.pt"; do
  [[ -f "${path}" ]] || { echo "Missing smoke resume input: ${path}" >&2; exit 1; }
done
if curl --noproxy '*' -fsS --max-time 2 "${SERVER_URL}/health" >/dev/null 2>&1; then
  echo "Port 5001 already has a server; refusing unknown state." >&2
  exit 1
fi

mkdir -p "${RUN_DIR}" /userdata/chenkq/ray/s /userdata/chenkq/ray/t /userdata/chenkq/t/c
cd "${ROOT}"
CUDA_VISIBLE_DEVICES=1,2 \
SERVER_GPU_PLAN=16,16 \
SERVER_PORT=5001 \
RAY_TMPDIR=/userdata/chenkq/ray/s \
setsid nice -n 5 bash examples/vlnce/start_server_h800.sh \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
echo "${SERVER_PID}" > "${RUN_DIR}/server.pgid"
for _ in $(seq 1 180); do
  if curl --noproxy '*' -fsS --max-time 2 "${SERVER_URL}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Smoke Habitat server exited during startup." >&2
    tail -n 200 "${SERVER_LOG}" >&2 || true
    exit 1
  fi
  sleep 2
done
curl --noproxy '*' -fsS --max-time 2 "${SERVER_URL}/health" >/dev/null

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export DUAL_STATE_COMPLETION_ENABLE=0
export STRUCTURAL_MILESTONE_ENABLE=1
# The first live backward reached 81.0/81.1 GiB.  Re-run the exact step with
# activation offload before authorizing the 50-step job.
export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1
export CONSTRAINED_MIN_GROUPS=8
export CONSTRAINED_MIN_MIXED_GROUPS=2
export PROGRESSIVE_PROMOTION_WINDOWS=2
export PROGRESSIVE_ROLLBACK_WINDOWS=3
export PROGRESSIVE_COOLDOWN_STEPS=10
export PROGRESSIVE_PROBE_RATIO=0.75
export PROGRESSIVE_PROBE_PROBABILITY=0.70
export PROGRESSIVE_HARD_SLOT_R_HIGH=0.50
export PROGRESSIVE_HARD_SLOT_R_LOW=0.45
export PROGRESSIVE_HARD_SLOT_TAIL_MARGIN=0.03
export PAC_PROTECTION_MODE=route_token_cvar
export PAC_ANCHOR_CAPACITY=24
export PAC_ANCHOR_MARGIN_NATS=0.02
export PAC_ANCHOR_DUAL_INIT=0.04
export PAC_ANCHOR_DUAL_LR=0.01
export PAC_ANCHOR_DUAL_MAX=0.20
export PAC_ANCHOR_TARGET_VIOLATION=0.005
export PAC_ANCHOR_WARMUP_STEPS=20
export PAC_ANCHOR_MAX_CONTEXT_TOKENS=2400
export PAC_ANCHOR_TAIL_FRACTION=0.20
export PAC_ANCHOR_PREFER_LENGTH_BINS='[1,3,0,2,4]'
export PAC_ANCHOR_MIN_AGE_STEPS=5
export PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS=5
export PAC_ANCHOR_BIN_DRIFT_EMA_DECAY=0.80
export FRONTIER_GRADIENT_GUARD_ENABLE=0
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40
export SEED=2026
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet
export FULL_TRAINING_STEPS=450
export RUN_UNTIL_STEP=351
export SAVE_FREQ=1
export MAX_ACTOR_CKPT_TO_KEEP=1
export MAX_CRITIC_CKPT_TO_KEEP=1
export RESUME_FROM_PATH="${SOURCE}"
export PROTECTED_EXTERNAL_RESUME_PATH="${SOURCE}"
export METHOD_STATE_DIR="${RUN_DIR}/method_state"
export EXPECTED_TRAINER_GPUS=3,4
export TRAIN_SERVER_GPUS=1,2
export SERVER_URL RUN_TAG EXPERIMENT_NAME LOG_ROOT RUN_DIR

CUDA_VISIBLE_DEVICES=3,4 \
RAY_TMPDIR=/userdata/chenkq/ray/t \
"${ROOT}/scripts/run_activevln_counterfactual_rbs_grpo.sh"

CHECKPOINT=${RUN_DIR}/checkpoints/global_step_351
for path in \
  "${CHECKPOINT}/data.pt" \
  "${CHECKPOINT}/length_frontier.pt" \
  "${CHECKPOINT}/pac_anchor.pt" \
  "${CHECKPOINT}/method_state/amr_rank0.pt" \
  "${CHECKPOINT}/method_state/amr_rank1.pt" \
  "${CHECKPOINT}/actor/model_world_size_2_rank_0.pt" \
  "${CHECKPOINT}/actor/model_world_size_2_rank_1.pt" \
  "${CHECKPOINT}/actor/optim_world_size_2_rank_0.pt" \
  "${CHECKPOINT}/actor/optim_world_size_2_rank_1.pt" \
  "${CHECKPOINT}/actor/huggingface/config.json" \
  "${RUN_DIR}/checkpoints/structural_milestone_evidence.jsonl"; do
  [[ -f "${path}" ]] || { echo "Structural smoke output is incomplete: ${path}" >&2; exit 1; }
done

"${TRAIN_PYTHON}" - "${RUN_DIR}" <<'PY'
import json
import math
import pathlib
import sys

run = pathlib.Path(sys.argv[1])
evidence_path = run / "checkpoints" / "structural_milestone_evidence.jsonl"
rows = [json.loads(line) for line in evidence_path.read_text().splitlines() if line.strip()]
if len(rows) != 1 or int(rows[0]["step"]) != 351:
    raise RuntimeError(f"expected one structural evidence row at step351, got {len(rows)}")
metrics = rows[0]["metrics"]
if metrics.get("structural_milestone/enabled") != 1.0:
    raise RuntimeError("structural milestone path was not enabled")
if metrics.get("structural_milestone/groups") != 8.0:
    raise RuntimeError(f"unexpected group count: {metrics}")
if metrics.get("structural_milestone/avg_planned_per_rollout", 0.0) <= 0.0:
    raise RuntimeError("the live Habitat rollout produced no milestone plan")
if metrics.get("structural_milestone/invalid_rows") != 0.0:
    raise RuntimeError(f"invalid token/event alignment in live smoke: {metrics}")
for key, value in metrics.items():
    if isinstance(value, (int, float)) and not math.isfinite(float(value)):
        raise RuntimeError(f"non-finite structural smoke metric {key}={value}")
log = next(run.glob("train_resume_step350_to351.log"))
text = log.read_text(errors="replace")
for marker in (
    "Traceback (most recent call last)",
    "CUDA out of memory",
    "physical mismatch",
    "model token context differs",
    "replay prefix enters actor loss",
):
    if marker.lower() in text.lower():
        raise RuntimeError(f"smoke log contains safety failure: {marker}")
print(json.dumps({"status": "passed", "step": 351, "metrics": metrics}, sort_keys=True))
PY

echo "Structural milestone resume smoke passed: ${RUN_DIR}"
