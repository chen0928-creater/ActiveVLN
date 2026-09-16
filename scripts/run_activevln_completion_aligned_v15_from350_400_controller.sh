#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set the explicitly authorized four GPUs}"
if [[ "${CUDA_VISIBLE_DEVICES}" != "4,5,6,7" && "${CUDA_VISIBLE_DEVICES}" != "0,1,2,3" ]]; then
  echo "V15 continuation accepts explicit 0,1,2,3 or 4,5,6,7; got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
TRAIN_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python
SOURCE_EXPERIMENT=activevln_completion_aligned_v15_seed2026_step350_official613_20260830_completion_aligned_v15_from_v9_step300
SOURCE_RUN=/userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15/${SOURCE_EXPERIMENT}
SOURCE_CHECKPOINT=${SOURCE_CHECKPOINT:-${SOURCE_RUN}/checkpoints/global_step_350}
SOURCE_EVAL=${SOURCE_EVAL:-/userdata/chenkq/rae_vln/eval_results/${SOURCE_EXPERIMENT}}

# Keep the exact V15 method switches active for another 50 optimizer steps.
export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export MOVING_MARGINAL_GATE=1
export DUAL_STATE_COMPLETION_ENABLE=0
export CONSTRAINED_MIN_GROUPS=8
export CONSTRAINED_MIN_MIXED_GROUPS=2
export LENGTH_FRONTIER_WARMUP_STEPS_OVERRIDE=20
export PROGRESSIVE_COOLDOWN_STEPS=10
export PROGRESSIVE_PROBE_RATIO=0.75
export PROGRESSIVE_PROBE_PROBABILITY=0.70

export STRUCTURAL_MILESTONE_ENABLE=1
export STRUCTURAL_ADAPTIVE_PHASE_ENABLE=0
export STRUCTURAL_LIFECYCLE_ENABLE=0
export STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE=1
export STRUCTURAL_TERMINAL_BRIDGE_ENABLE=1
export STRUCTURAL_MAX_RELATIVE_RMS=1.0
export STRUCTURAL_GRADIENT_GUARD_ENABLE=0
export FRONTIER_GRADIENT_GUARD_ENABLE=0
export MOVING_STRUCTURAL_SIGNAL=0
export MOVING_CHALLENGER_GATE=0
export MOVING_TASK_PRIMARY_SIGNAL=0
export MOVING_RESIDUAL_FLOW_GATE=0
export MOVING_OPTIMISTIC_LEASE=0
export RISK_SET_FLOW_ENABLE=0
export RESIDUAL_CREDIT_ENABLE=0
export RESIDUAL_CREDIT_HISTORY_CAP_ENABLE=0

# Preserve V15's diagnostic-only Route-CVaR state and configuration.
export PAC_PROTECTION_MODE=route_token_cvar
export PAC_ANCHOR_ENABLE=1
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
export PAC_ROUTE_GRADIENT_MODE=diagnostic
export PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP=0
export PAC_ROUTE_CVAR_FRACTION=0.50
export PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS=0.0
export PAC_ROUTE_MAX_CORRECTION_RATIO=1.0
export PAC_ROUTE_MAX_DUAL_UPDATE_RATIO=1.0

export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40
export RBS_TRAINING_ENABLE=1
export SEED=2026
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet
export EVAL_EPISODES=613
export EVAL_CHUNKS=16
export EVAL_MAX_ATTEMPTS=3
export SAVE_FREQ=${SAVE_FREQ:-50}
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-1}
export MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-1}

# The trainer's accepted continuation horizon is 450; this controller stops
# after and evaluates the single requested boundary at step 400.
export FULL_TRAINING_STEPS=450
export CONTROLLER_FINAL_STEP=400
export CONTINUOUS_STAGE_MODE=${CONTINUOUS_STAGE_MODE:-0}
export GPU_PHASE_BRIDGE_MODE=1

# Physical 4,5 host Habitat; physical 6,7 host learner/vLLM.  Ports and Ray
# roots are independent of the concurrent 0-3 RCR experiment.
IFS=',' read -r g0 g1 g2 g3 <<< "${CUDA_VISIBLE_DEVICES}"
export TRAIN_SERVER_GPUS=${g0},${g1}
export TRAINER_GPUS=${g2},${g3}
export EVAL_HABITAT_GPUS=${TRAIN_SERVER_GPUS}
export EVAL_VLLM_GPUS=${TRAINER_GPUS}
export EXPECTED_TRAINER_GPUS=${TRAINER_GPUS}
export TRAIN_SERVER_PORT=${TRAIN_SERVER_PORT:-5002}
export EVAL_VLLM_PORT=${EVAL_VLLM_PORT:-8004}
export TMP_ROOT=${TMP_ROOT:-/userdata/chenkq/t/v15c}
export TRAIN_SERVER_RAY_TMP=${TRAIN_SERVER_RAY_TMP:-/userdata/chenkq/ray/v15cs}
export TRAIN_RAY_TMP=${TRAIN_RAY_TMP:-/userdata/chenkq/ray/v15ct}
export SMOKE_RAY_TMP=${SMOKE_RAY_TMP:-/userdata/chenkq/ray/v15cm}
export EVAL_RAY_TMP=${EVAL_RAY_TMP:-/userdata/chenkq/ray/v15ce}

export RUN_TAG=${RUN_TAG:-20260910_completion_aligned_v15_from350_to400}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_completion_aligned_v15_from350_seed2026_step400_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
export CONTROLLER_RESUME_FROM_PATH=${CONTROLLER_RESUME_FROM_PATH:-${SOURCE_CHECKPOINT}}
export PROTECTED_EXTERNAL_RESUME_PATH=${PROTECTED_EXTERNAL_RESUME_PATH:-${SOURCE_CHECKPOINT}}

for path in \
  "${SOURCE_CHECKPOINT}/actor/model_world_size_2_rank_0.pt" \
  "${SOURCE_CHECKPOINT}/actor/model_world_size_2_rank_1.pt" \
  "${SOURCE_CHECKPOINT}/actor/optim_world_size_2_rank_0.pt" \
  "${SOURCE_CHECKPOINT}/actor/optim_world_size_2_rank_1.pt" \
  "${SOURCE_CHECKPOINT}/actor/extra_state_world_size_2_rank_0.pt" \
  "${SOURCE_CHECKPOINT}/actor/extra_state_world_size_2_rank_1.pt" \
  "${SOURCE_CHECKPOINT}/actor/huggingface/config.json" \
  "${SOURCE_CHECKPOINT}/data.pt" \
  "${SOURCE_CHECKPOINT}/length_frontier.pt" \
  "${SOURCE_CHECKPOINT}/pac_anchor.pt" \
  "${SOURCE_CHECKPOINT}/method_state/amr_rank0.pt" \
  "${SOURCE_CHECKPOINT}/method_state/amr_rank1.pt" \
  "${SOURCE_EVAL}/step350/metrics.json" \
  "${SOURCE_EVAL}/eval_episode_ids.json"; do
  [[ -f "${path}" ]] || { echo "Missing protected V15 continuation input: ${path}" >&2; exit 1; }
done

mkdir -p "${RUN_DIR}/checkpoints" "${C_RBS_EVAL_ROOT}/step350"
"${TRAIN_PYTHON}" - \
  "${SOURCE_CHECKPOINT}" "${SOURCE_EVAL}" "${RUN_DIR}" "${C_RBS_EVAL_ROOT}" <<'PY'
import json
import os
import pathlib
import shutil
import sys

source_checkpoint = pathlib.Path(sys.argv[1]).resolve()
source_eval = pathlib.Path(sys.argv[2]).resolve()
run_dir = pathlib.Path(sys.argv[3]).resolve()
eval_root = pathlib.Path(sys.argv[4]).resolve()
allowed = pathlib.Path("/userdata/chenkq").resolve()
for path in (source_checkpoint, source_eval, run_dir, eval_root):
    if allowed not in path.parents:
        raise RuntimeError(f"unsafe V15 continuation path: {path}")

target_ids = eval_root / "eval_episode_ids.json"
target_metrics = eval_root / "step350" / "metrics.json"
for source, target in (
    (source_eval / "eval_episode_ids.json", target_ids),
    (source_eval / "step350" / "metrics.json", target_metrics),
):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_bytes() != source.read_bytes():
        raise RuntimeError(f"seeded V15 baseline artifact changed: {target}")
    if not target.exists():
        temporary = target.with_name("." + target.name + ".seed.tmp")
        shutil.copy2(source, temporary)
        os.replace(temporary, target)

metrics = json.loads(target_metrics.read_text())
best = {
    "step": 350,
    "protocol": "official ActiveVLN eval_vlnce.py",
    "episode_ids": str(target_ids),
    "checkpoint": str(source_checkpoint / "actor" / "huggingface"),
    "training_checkpoint": str(source_checkpoint),
    "metrics": metrics,
}
best_path = run_dir / "checkpoints" / "best_official500.json"
if best_path.exists() and json.loads(best_path.read_text()) != best:
    raise RuntimeError(f"seeded V15 best metadata changed: {best_path}")
if not best_path.exists():
    temporary = best_path.with_name(".best_official500.json.seed.tmp")
    temporary.write_text(json.dumps(best, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, best_path)

link = run_dir / "checkpoints" / "best_checkpoint"
if link.exists() or link.is_symlink():
    if link.resolve() != source_checkpoint:
        raise RuntimeError(f"seeded V15 best link changed: {link}")
else:
    temporary = link.with_name(".best_checkpoint.seed.tmp")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(source_checkpoint)
    os.replace(temporary, link)
print(json.dumps({"seeded_v15_step350": best}, sort_keys=True))
PY

cd "${ROOT}"
exec bash scripts/run_activevln_counterfactual_rbs350_controller.sh
