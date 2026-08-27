#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SOURCE=${SOURCE:-/userdata/chenkq/rae_vln/logs/activevln_moving_anchor_v6/activevln_moving_anchor_v6_1_sft_seed2026_step350_official613_20260816_moving_anchor_v6_1/checkpoints/global_step_350}
TARGET_STEP=${TARGET_STEP:-351}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-route_bottleneck_v7_from350_step351_smoke_20260819}
RUN_DIR=${RUN_DIR:-/userdata/chenkq/rae_vln/logs/activevln_route_bottleneck_v7/${EXPERIMENT_NAME}}
SOURCE_STEP=$(basename "${SOURCE}" | sed -E 's/^global_step_//')
TRAIN_LOG=${RUN_DIR}/train_resume_step${SOURCE_STEP}_to${TARGET_STEP}.log
SERVER_ENV=/userdata/chenkq/rae_vln/envs/activevln_server_017
TRAIN_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python
SERVER_URL=http://127.0.0.1:5001
SERVER_LOG=${RUN_DIR}/server.log
SERVER_PID=

if [[ -e "${RUN_DIR}" ]]; then
  echo "Smoke refuses existing output: ${RUN_DIR}" >&2
  exit 1
fi
mkdir -p "${RUN_DIR}" /userdata/chenkq/ray/v7s /userdata/chenkq/t/v7s

stop_server() {
  local status=$?
  trap - EXIT INT TERM HUP
  set +e
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Stopping exact smoke Habitat process group PGID=${SERVER_PID}"
    ps -o user,pid,ppid,pgid,stat,etime,args -g "${SERVER_PID}" || true
    kill -TERM -- "-${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "${SERVER_PID}" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "${SERVER_PID}" 2>/dev/null; then
      kill -KILL -- "-${SERVER_PID}" 2>/dev/null || true
    fi
  fi
  nvidia-smi || true
  exit "${status}"
}
trap stop_server EXIT INT TERM HUP

export HF_HOME=/userdata/chenkq/rae_vln/hf_cache
export TRANSFORMERS_CACHE=${HF_HOME}
export XDG_CACHE_HOME=/userdata/chenkq/rae_vln/cache
export TMPDIR=/userdata/chenkq/t/v7s
export PYTHONPATH="${ROOT}:${ROOT}/vlnce_server:${PYTHONPATH:-}"
HABITAT_SIM_EXT=${SERVER_ENV}/lib/python3.10/site-packages/habitat_sim/_ext
export LD_LIBRARY_PATH="${HABITAT_SIM_EXT}:${SERVER_ENV}/lib:${LD_LIBRARY_PATH:-}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy RAY_ADDRESS || true

if curl --noproxy '*' -fsS --max-time 2 "${SERVER_URL}/health" >/dev/null 2>&1; then
  echo "Port 5001 already has an unknown server; refusing smoke." >&2
  exit 1
fi

echo "Smoke command: ${SOURCE} -> step${TARGET_STEP}"
echo "Habitat GPUs: 0,1; trainer GPUs: 2,3"
echo "Smoke log: ${TRAIN_LOG}"
echo "Output: ${RUN_DIR} (preserved for inspection; caller deletes only after validation)"

cd "${ROOT}"
CUDA_VISIBLE_DEVICES=0,1 \
SERVER_GPU_PLAN=16,16 \
SERVER_PORT=5001 \
RAY_TMPDIR=/userdata/chenkq/ray/v7s \
setsid nice -n 5 bash examples/vlnce/start_server_h800.sh \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 180); do
  if curl --noproxy '*' -fsS --max-time 2 "${SERVER_URL}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    tail -n 180 "${SERVER_LOG}" >&2 || true
    exit 1
  fi
  sleep 2
done
curl --noproxy '*' -fsS --max-time 2 "${SERVER_URL}/health" >/dev/null

CUDA_VISIBLE_DEVICES=2,3 \
RUN_TAG=20260819_v7_smoke \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
LOG_ROOT=/userdata/chenkq/rae_vln/logs/activevln_route_bottleneck_v7 \
RUN_DIR="${RUN_DIR}" \
VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet \
SERVER_URL="${SERVER_URL}" \
FULL_TRAINING_STEPS=450 \
RUN_UNTIL_STEP="${TARGET_STEP}" \
SAVE_FREQ=1 \
MAX_ACTOR_CKPT_TO_KEEP=1 \
MAX_CRITIC_CKPT_TO_KEEP=1 \
RESUME_FROM_PATH="${SOURCE}" \
PROTECTED_EXTERNAL_RESUME_PATH="${SOURCE}" \
DUAL_FRONTIER_ENABLE=1 \
LENGTH_FRONTIER_MODE=moving_anchor_v6 \
DUAL_STATE_COMPLETION_ENABLE=0 \
CONSTRAINED_MIN_GROUPS=8 \
CONSTRAINED_MIN_MIXED_GROUPS=2 \
PROGRESSIVE_PROMOTION_WINDOWS=2 \
PROGRESSIVE_ROLLBACK_WINDOWS=3 \
PROGRESSIVE_COOLDOWN_STEPS=10 \
PROGRESSIVE_PROBE_RATIO=0.75 \
PROGRESSIVE_PROBE_PROBABILITY=0.70 \
PAC_ANCHOR_CAPACITY=24 \
PAC_ANCHOR_MARGIN_NATS=0.02 \
PAC_ANCHOR_DUAL_INIT=0.04 \
PAC_ANCHOR_DUAL_LR=0.01 \
PAC_ANCHOR_DUAL_MAX=0.20 \
PAC_ANCHOR_TARGET_VIOLATION=0.005 \
PAC_ANCHOR_WARMUP_STEPS=20 \
PAC_ANCHOR_MAX_CONTEXT_TOKENS=2400 \
PAC_ANCHOR_TAIL_FRACTION=0.20 \
PAC_ANCHOR_PREFER_LENGTH_BINS='[1,3,0,2,4]' \
PAC_ANCHOR_MIN_AGE_STEPS=5 \
PAC_ANCHOR_MAX_BIN_CHECK_GAP_STEPS=5 \
PAC_ANCHOR_BIN_DRIFT_EMA_DECAY=0.80 \
PAC_PROTECTION_MODE=route_bottleneck \
PAC_ROUTE_CRITICAL_CHUNKS=${PAC_ROUTE_CRITICAL_CHUNKS:-4} \
PAC_ROUTE_SENTINEL_PERIOD=${PAC_ROUTE_SENTINEL_PERIOD:-10} \
PAC_ROUTE_RETENTION_COOLDOWN=${PAC_ROUTE_RETENTION_COOLDOWN:-10} \
PAC_ROUTE_RETENTION_RISK_THRESHOLD=${PAC_ROUTE_RETENTION_RISK_THRESHOLD:-0.0} \
PAC_ROUTE_GRADIENT_MODE=${PAC_ROUTE_GRADIENT_MODE:-project} \
PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP=351 \
PAC_ROUTE_CVAR_FRACTION=0.50 \
PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS=${PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS:-0.10} \
PAC_ROUTE_MAX_CORRECTION_RATIO=1.0 \
PAC_ROUTE_MAX_DUAL_UPDATE_RATIO=${PAC_ROUTE_MAX_DUAL_UPDATE_RATIO:-0.10} \
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.40} \
FRONTIER_GRADIENT_GUARD_ENABLE=0 \
RAY_TMPDIR=/userdata/chenkq/ray/v7s \
bash scripts/run_activevln_counterfactual_rbs_grpo.sh

"${TRAIN_PYTHON}" - \
  "${RUN_DIR}/checkpoints/global_step_${TARGET_STEP}/pac_anchor.pt" \
  "${RUN_DIR}/checkpoints/route_bottleneck_mechanism.jsonl" \
  "${EXPECT_NONZERO_ROUTE_GRADIENT:-0}" \
  "${EXPECTED_ROUTE_SCHEMA:-activevln.route_bottleneck.closed_loop_capability_v1}" <<'PY'
import json
import math
import pathlib
import sys
import torch

state_path = pathlib.Path(sys.argv[1])
log_path = pathlib.Path(sys.argv[2])
state = torch.load(state_path, map_location='cpu', weights_only=False)
expected = sys.argv[4] if len(sys.argv) > 4 else 'activevln.route_bottleneck.closed_loop_capability_v1'
if state.get('schema_version') != expected:
    raise RuntimeError(f'route state schema mismatch: {state.get("schema_version")}')
if len(state.get('anchors', [])) < 24:
    raise RuntimeError(f'migrated anchor count fell below frozen core: {len(state.get("anchors", []))}')
if not log_path.is_file():
    raise RuntimeError(f'route evidence log missing: {log_path}')
rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
if not rows:
    raise RuntimeError('route evidence log is empty')
report = rows[-1]['anchor_report']
required = (
    'pac_route_grad_dot',
    'pac_route_grad_cosine',
    'pac_route_grad_correction_ratio',
    'pac_route_grad_post_margin',
)
eligible = sum(bool(anchor.get('metadata', {}).get('gradient_eligible', False)) for anchor in state.get('anchors', []))
present_keys = [key in report for key in required]
if any(present_keys) and not all(present_keys):
    raise RuntimeError(f'partial route-gradient metrics: {report}')
if all(present_keys):
    for key in required:
        value = float(report[key])
        if not math.isfinite(value):
            raise RuntimeError(f'non-finite {key}: {value}')
if int(sys.argv[3]):
    if not all(present_keys):
        raise RuntimeError(f'expected nonzero route gradient but no eligible mature anchor ran: {report}')
    if float(report.get('pac_route_closed_loop_risk', 0.0)) <= 0.0:
        raise RuntimeError(f'closed-loop risk did not reach actor: {report}')
    if float(report.get('pac_route_grad_retention_norm', 0.0)) <= 0.0:
        raise RuntimeError(f'closed-loop constraint produced zero gradient: {report}')
    if float(report.get('pac_route_grad_control_active', 0.0)) != 1.0:
        raise RuntimeError(f'route gradient control did not activate: {report}')
if expected == 'activevln.route_bottleneck.causal_consolidation_v2':
    anchors = state.get('anchors', [])
    panel = [
        anchor for anchor in anchors
        if anchor.get('metadata', {}).get('sentinel_panel', False)
    ]
    if len(panel) != math.ceil(math.sqrt(24)):
        raise RuntimeError(f'causal sentinel panel is not sqrt-stratified: {len(panel)}')
    if {int(anchor['metadata']['length_bin']) for anchor in panel} != set(range(5)):
        raise RuntimeError('causal sentinel panel does not cover B0-B4')
    calibrated = [
        anchor for anchor in panel
        if 'baseline_oracle_success_count' in anchor.get('closed_loop', {})
    ]
    if len(calibrated) != 1:
        raise RuntimeError(
            f'pre-update smoke must calibrate exactly one panel member: {len(calibrated)}'
        )
    if any(anchor.get('metadata', {}).get('gradient_eligible', False) for anchor in panel):
        raise RuntimeError('legacy sentinel was incorrectly admitted to gradient control')
    retention_groups = [
        group for group in rows[-1].get('initial_groups', [])
        if group.get('frontier_role') == 'moving_retention'
    ]
    if len(retention_groups) != 1:
        raise RuntimeError(f'pre-update sentinel was not sampled once: {retention_groups}')
    branches = retention_groups[0].get('closed_loop_branches', [])
    if len(branches) != 4 or not all(branch.get('trace') for branch in branches):
        raise RuntimeError('initial closed-loop branch traces were not frozen before retry')
    for branch in branches:
        for decision in branch['trace']:
            if not decision.get('signature_sha256'):
                raise RuntimeError(f'missing exact decision signature: {decision}')
    if len(rows[-1].get('retention_outcomes', [])) != 1:
        raise RuntimeError('closed-loop sentinel outcome was not consumed')
print(json.dumps({'schema': expected, 'anchors': len(state.get('anchors', [])), 'gradient_eligible': eligible, 'report': report}, sort_keys=True))
PY

if grep -aiqE 'Traceback|CUDA out of memory|DistBackendError|NCCL.*(WARN|error|timeout|failed|unhandled)|physical mismatch|model token context differs|entered policy loss' "${TRAIN_LOG}"; then
  echo "V7 smoke log contains a safety failure." >&2
  exit 1
fi
echo "V7 full-state smoke through step${TARGET_STEP} passed: ${RUN_DIR}"
