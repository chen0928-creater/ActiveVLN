#!/usr/bin/env bash
set -euo pipefail

# Exact fixed-strength Structural-Milestone V9 continuation from the protected
# Task-Signal-Deficit V14 step200 state.  V14's adaptive phase controller,
# lifecycle objective, gradient projection, and task-primary Frontier variant
# are explicitly disabled; the original single-pass V9 segment advantage is
# added with lambda=1 while every restored training/runtime state is preserved.

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=1,2,3,4 for this run}"
if [[ "${CUDA_VISIBLE_DEVICES}" != "1,2,3,4" ]]; then
  echo "V9-from200 requires the authorized physical GPUs 1,2,3,4; got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SOURCE_RUN=/userdata/chenkq/rae_vln/logs/activevln_task_signal_deficit_v14/activevln_task_signal_deficit_v14_sft_seed2026_step350_official613_20260827_task_signal_deficit_v14_task_sensor_fix1
SOURCE_CHECKPOINT=${SOURCE_CHECKPOINT:-${SOURCE_RUN}/checkpoints/global_step_200}
SOURCE_EVAL=${SOURCE_EVAL:-/userdata/chenkq/rae_vln/eval_results/activevln_task_signal_deficit_v14_sft_seed2026_step350_official613_20260827_task_signal_deficit_v14_task_sensor_fix1}
BASELINE_STEP=200

# Preserve the exact Moving-Anchor V6/V9 acquisition and Navigation-AMR path.
export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export DUAL_STATE_COMPLETION_ENABLE=0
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

# Exact V9 objective: fixed single-pass milestone credit, no adaptive scale,
# lifecycle controller, task-primary sampling feedback, or gradient projection.
export STRUCTURAL_MILESTONE_ENABLE=1
export STRUCTURAL_ADAPTIVE_PHASE_ENABLE=0
export STRUCTURAL_ADAPTIVE_PHASE_MODE=maturity_balance
export STRUCTURAL_LIFECYCLE_ENABLE=0
export STRUCTURAL_MAX_RELATIVE_RMS=1.0
export STRUCTURAL_GRADIENT_GUARD_ENABLE=0
export MOVING_STRUCTURAL_SIGNAL=0
export MOVING_CHALLENGER_GATE=0
export MOVING_TASK_PRIMARY_SIGNAL=0
export FRONTIER_GRADIENT_GUARD_ENABLE=0

# Restore the same diagnostic Route-CVaR memory/settings used by V9.  It is
# retained as checkpoint state but does not project or modify the actor update.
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
export PAC_ROUTE_GRADIENT_MODE=diagnostic
export PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP=0
export PAC_ROUTE_CVAR_FRACTION=0.50
export PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS=0.0
export PAC_ROUTE_MAX_CORRECTION_RATIO=1.0
export PAC_ROUTE_MAX_DUAL_UPDATE_RATIO=1.0

# Execution-only memory protection used by the successful V9 run.
export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40

export SEED=2026
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet
export EVAL_EPISODES=613
export EVAL_CHUNKS=16
export EVAL_MAX_ATTEMPTS=3

export SAVE_FREQ=50
# The staged 200->250->300->350 controller may briefly hold the previous best,
# current resume, and newly written checkpoint.  Three prevents the trainer's
# internal retention from deleting a best checkpoint before official eval;
# controller pruning leaves only best+resume, and only best at final completion.
export MAX_ACTOR_CKPT_TO_KEEP=3
export MAX_CRITIC_CKPT_TO_KEEP=3
export FULL_TRAINING_STEPS=350
export CONTROLLER_FINAL_STEP=350

export TRAIN_SERVER_GPUS=1,2
export TRAINER_GPUS=3,4
export EVAL_HABITAT_GPUS=1,2
export EVAL_VLLM_GPUS=3,4
export EXPECTED_TRAINER_GPUS=3,4

export RUN_TAG=${RUN_TAG:-20260829_v9_exact_from_v14_step200}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_structural_milestone_v9_from200_seed2026_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_structural_milestone_v9_from200}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
FORK_CHECKPOINT=${FORK_CHECKPOINT:-${RUN_DIR}/checkpoints/global_step_200}
export CONTROLLER_RESUME_FROM_PATH=${CONTROLLER_RESUME_FROM_PATH:-${FORK_CHECKPOINT}}
# The fork lives inside this run's checkpoint root. The untouched source is
# still the seeded best candidate, but it is never handed to checkpoint-prune.
export PROTECTED_EXTERNAL_RESUME_PATH=${PROTECTED_EXTERNAL_RESUME_PATH:-${SOURCE_CHECKPOINT}}

TRAIN_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python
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
  "${SOURCE_EVAL}/step${BASELINE_STEP}/metrics.json" \
  "${SOURCE_EVAL}/eval_episode_ids.json"; do
  if [[ ! -f "${path}" ]]; then
    echo "Protected V9-from200 fork input is missing: ${path}" >&2
    exit 1
  fi
done

mkdir -p "${RUN_DIR}/checkpoints" "${C_RBS_EVAL_ROOT}/step${BASELINE_STEP}"
"${TRAIN_PYTHON}" - \
  "${SOURCE_CHECKPOINT}" \
  "${SOURCE_EVAL}" \
  "${RUN_DIR}" \
  "${C_RBS_EVAL_ROOT}" \
  "${BASELINE_STEP}" \
  "${FORK_CHECKPOINT}" <<'PY'
import json
import os
import pathlib
import shutil
import sys

source_checkpoint = pathlib.Path(sys.argv[1]).resolve()
source_eval = pathlib.Path(sys.argv[2]).resolve()
run_dir = pathlib.Path(sys.argv[3]).resolve()
eval_root = pathlib.Path(sys.argv[4]).resolve()
baseline_step = int(sys.argv[5])
fork_checkpoint = pathlib.Path(sys.argv[6]).resolve()
allowed = pathlib.Path("/userdata/chenkq").resolve()
for path in (source_checkpoint, source_eval, run_dir, eval_root, fork_checkpoint):
    if allowed not in path.parents:
        raise RuntimeError(f"unsafe V9-from200 fork path: {path}")
if fork_checkpoint.parent != run_dir / "checkpoints":
    raise RuntimeError(
        f"fork checkpoint must belong to this run: {fork_checkpoint}"
    )

target_ids = eval_root / "eval_episode_ids.json"
target_metrics = eval_root / f"step{baseline_step}" / "metrics.json"
target_ids.parent.mkdir(parents=True, exist_ok=True)
target_metrics.parent.mkdir(parents=True, exist_ok=True)
for source, target in (
    (source_eval / "eval_episode_ids.json", target_ids),
    (source_eval / f"step{baseline_step}" / "metrics.json", target_metrics),
):
    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise RuntimeError(f"V9-from200 baseline artifact changed: {target}")
    else:
        temporary = target.with_name("." + target.name + ".seed.tmp")
        shutil.copy2(source, temporary)
        os.replace(temporary, target)

metrics = json.loads(target_metrics.read_text())
best = {
    "step": baseline_step,
    "protocol": "official ActiveVLN eval_vlnce.py",
    "episode_ids": str(target_ids),
    "checkpoint": str(source_checkpoint / "actor" / "huggingface"),
    "training_checkpoint": str(source_checkpoint),
    "metrics": metrics,
}
best_path = run_dir / "checkpoints" / "best_official500.json"
if best_path.exists():
    if json.loads(best_path.read_text()) != best:
        raise RuntimeError(f"V9-from200 seeded best state changed: {best_path}")
else:
    temporary = best_path.with_suffix(".json.seed.tmp")
    temporary.write_text(json.dumps(best, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, best_path)

link = run_dir / "checkpoints" / "best_checkpoint"
if link.exists() or link.is_symlink():
    if link.resolve() != source_checkpoint:
        raise RuntimeError(f"V9-from200 best checkpoint link changed: {link}")
else:
    temporary_link = run_dir / "checkpoints" / ".best_checkpoint.seed.tmp"
    try:
        temporary_link.unlink()
    except FileNotFoundError:
        pass
    temporary_link.symlink_to(source_checkpoint)
    os.replace(temporary_link, link)

print(json.dumps({"seeded_baseline": best}, sort_keys=True))

# Preserve every non-Frontier training artifact by reference. The original
# checkpoint remains immutable, the fork consumes only a few MB, and deleting
# a later non-best fork directory cannot traverse these links.
fork_checkpoint.mkdir(parents=True, exist_ok=True)
for name in ("actor", "data.pt", "pac_anchor.pt", "method_state"):
    source = source_checkpoint / name
    target = fork_checkpoint / name
    if target.exists() or target.is_symlink():
        if target.resolve() != source.resolve():
            raise RuntimeError(f"V9 fork link changed: {target}")
        continue
    temporary = target.with_name(f".{target.name}.fork.tmp")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(source, target_is_directory=source.is_dir())
    os.replace(temporary, target)
PY

"${TRAIN_PYTHON}" tools/rbs/rebase_moving_anchor_v9.py \
  --source "${SOURCE_CHECKPOINT}/length_frontier.pt" \
  --output "${FORK_CHECKPOINT}/length_frontier.pt" \
  --manifest "${FORK_CHECKPOINT}/V9_FORK_MANIFEST.json"

for path in \
  "${FORK_CHECKPOINT}/actor/model_world_size_2_rank_0.pt" \
  "${FORK_CHECKPOINT}/actor/model_world_size_2_rank_1.pt" \
  "${FORK_CHECKPOINT}/actor/optim_world_size_2_rank_0.pt" \
  "${FORK_CHECKPOINT}/actor/optim_world_size_2_rank_1.pt" \
  "${FORK_CHECKPOINT}/actor/extra_state_world_size_2_rank_0.pt" \
  "${FORK_CHECKPOINT}/actor/extra_state_world_size_2_rank_1.pt" \
  "${FORK_CHECKPOINT}/data.pt" \
  "${FORK_CHECKPOINT}/length_frontier.pt" \
  "${FORK_CHECKPOINT}/pac_anchor.pt" \
  "${FORK_CHECKPOINT}/method_state/amr_rank0.pt" \
  "${FORK_CHECKPOINT}/method_state/amr_rank1.pt" \
  "${FORK_CHECKPOINT}/V9_FORK_MANIFEST.json"; do
  if [[ ! -f "${path}" ]]; then
    echo "Explicit V9 fork is incomplete: ${path}" >&2
    exit 1
  fi
done

cd "${ROOT}"
exec bash scripts/run_activevln_counterfactual_rbs350_controller.sh
