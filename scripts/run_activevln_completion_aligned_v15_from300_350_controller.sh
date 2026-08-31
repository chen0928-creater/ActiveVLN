#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=0,1,2,3}"
if [[ "${CUDA_VISIBLE_DEVICES}" != "0,1,2,3" ]]; then
  echo "V15 requires the authorized physical GPUs 0,1,2,3; got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SOURCE_RUN=/userdata/chenkq/rae_vln/logs/activevln_structural_milestone_v9_from200/activevln_structural_milestone_v9_from200_seed2026_step350_official613_20260829_v9_exact_from_v14_step200
SOURCE_CHECKPOINT=${SOURCE_CHECKPOINT:-${SOURCE_RUN}/checkpoints/global_step_300}
SOURCE_EVAL=${SOURCE_EVAL:-/userdata/chenkq/rae_vln/eval_results/activevln_structural_milestone_v9_from200_seed2026_step350_official613_20260829_v9_exact_from_v14_step200}
BASELINE_STEP=300
TRAIN_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python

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

# Preserve V9 Route-CVaR memory for diagnostics only. It cannot alter actor
# gradients or request a retention rollout in this three-fix experiment.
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

export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40
export SEED=2026
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet
export EVAL_EPISODES=613
export EVAL_CHUNKS=16
export EVAL_MAX_ATTEMPTS=3
export SAVE_FREQ=50
export MAX_ACTOR_CKPT_TO_KEEP=3
export MAX_CRITIC_CKPT_TO_KEEP=3
# A failed pre-update attempt must remain auditable.  Explicit retries write a
# new timestamped log while restoring the same protected step300 state.
export RESUME_RETRY_LOG=1
export FULL_TRAINING_STEPS=350
export CONTROLLER_FINAL_STEP=350
export TRAIN_SERVER_GPUS=0,1
export TRAINER_GPUS=2,3
export EVAL_HABITAT_GPUS=0,1
export EVAL_VLLM_GPUS=2,3
export EXPECTED_TRAINER_GPUS=2,3

export RUN_TAG=${RUN_TAG:-20260830_completion_aligned_v15_from_v9_step300}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_completion_aligned_v15_seed2026_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
FORK_CHECKPOINT=${FORK_CHECKPOINT:-${RUN_DIR}/checkpoints/global_step_300}
export CONTROLLER_RESUME_FROM_PATH=${CONTROLLER_RESUME_FROM_PATH:-${FORK_CHECKPOINT}}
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
  "${SOURCE_EVAL}/step300/metrics.json" \
  "${SOURCE_EVAL}/eval_episode_ids.json"; do
  [[ -f "${path}" ]] || { echo "Missing protected V15 input: ${path}" >&2; exit 1; }
done

mkdir -p "${FORK_CHECKPOINT}" "${C_RBS_EVAL_ROOT}/step300"
"${TRAIN_PYTHON}" - \
  "${SOURCE_CHECKPOINT}" "${SOURCE_EVAL}" "${RUN_DIR}" \
  "${C_RBS_EVAL_ROOT}" "${FORK_CHECKPOINT}" <<'PY'
import json, os, pathlib, shutil, sys

source = pathlib.Path(sys.argv[1]).resolve()
source_eval = pathlib.Path(sys.argv[2]).resolve()
run = pathlib.Path(sys.argv[3]).resolve()
eval_root = pathlib.Path(sys.argv[4]).resolve()
fork = pathlib.Path(sys.argv[5]).resolve()
allowed = pathlib.Path("/userdata/chenkq").resolve()
for path in (source, source_eval, run, eval_root, fork):
    if allowed not in path.parents:
        raise RuntimeError(f"unsafe V15 fork path: {path}")
if fork.parent != run / "checkpoints":
    raise RuntimeError("V15 fork must live in its own checkpoint root")
for src, dst in (
    (source_eval / "eval_episode_ids.json", eval_root / "eval_episode_ids.json"),
    (source_eval / "step300" / "metrics.json", eval_root / "step300" / "metrics.json"),
):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.read_bytes() != src.read_bytes():
        raise RuntimeError(f"seeded V15 eval artifact changed: {dst}")
    if not dst.exists():
        tmp = dst.with_name("." + dst.name + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
metrics = json.loads((eval_root / "step300" / "metrics.json").read_text())
best = {
    "step": 300,
    "protocol": "official ActiveVLN eval_vlnce.py",
    "episode_ids": str(eval_root / "eval_episode_ids.json"),
    "checkpoint": str(source / "actor" / "huggingface"),
    "training_checkpoint": str(source),
    "metrics": metrics,
}
best_path = run / "checkpoints" / "best_official500.json"
best_path.parent.mkdir(parents=True, exist_ok=True)
if best_path.exists() and json.loads(best_path.read_text()) != best:
    raise RuntimeError("V15 seeded best metadata changed")
if not best_path.exists():
    tmp = best_path.with_name(".best_official500.json.tmp")
    tmp.write_text(json.dumps(best, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, best_path)
link = run / "checkpoints" / "best_checkpoint"
if link.exists() or link.is_symlink():
    if link.resolve() != source:
        raise RuntimeError("V15 seeded best link changed")
else:
    tmp = link.with_name(".best_checkpoint.tmp")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(source)
    os.replace(tmp, link)
fork.mkdir(parents=True, exist_ok=True)
for name in ("actor", "data.pt", "pac_anchor.pt", "method_state"):
    src = source / name
    dst = fork / name
    if dst.exists() or dst.is_symlink():
        if dst.resolve() != src.resolve():
            raise RuntimeError(f"V15 fork link changed: {dst}")
        continue
    tmp = dst.with_name("." + dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(src, target_is_directory=src.is_dir())
    os.replace(tmp, dst)
PY

"${TRAIN_PYTHON}" tools/rbs/rebase_completion_aligned_v15.py \
  --source "${SOURCE_CHECKPOINT}/length_frontier.pt" \
  --output "${FORK_CHECKPOINT}/length_frontier.pt" \
  --manifest "${FORK_CHECKPOINT}/V15_FORK_MANIFEST.json"

for path in \
  "${FORK_CHECKPOINT}/actor/optim_world_size_2_rank_0.pt" \
  "${FORK_CHECKPOINT}/actor/optim_world_size_2_rank_1.pt" \
  "${FORK_CHECKPOINT}/data.pt" \
  "${FORK_CHECKPOINT}/length_frontier.pt" \
  "${FORK_CHECKPOINT}/pac_anchor.pt" \
  "${FORK_CHECKPOINT}/method_state/amr_rank0.pt" \
  "${FORK_CHECKPOINT}/method_state/amr_rank1.pt" \
  "${FORK_CHECKPOINT}/V15_FORK_MANIFEST.json"; do
  [[ -f "${path}" ]] || { echo "Incomplete V15 fork: ${path}" >&2; exit 1; }
done

cd "${ROOT}"
exec bash scripts/run_activevln_counterfactual_rbs350_controller.sh
