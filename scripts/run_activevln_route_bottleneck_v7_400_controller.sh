#!/usr/bin/env bash
set -euo pipefail

# Closed-loop Route-Bottleneck V7 is a matched 50-step fork of the protected
# V6.1 step350 state.  Model, optimizer, scheduler, sampler queues/RNG, AMR,
# reward, rollout budgets, and official-613 protocol are restored unchanged.
# Only the successful-behavior retention unit and its gradient control change.

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
SOURCE_RUN=/userdata/chenkq/rae_vln/logs/activevln_moving_anchor_v6/activevln_moving_anchor_v6_1_sft_seed2026_step350_official613_20260816_moving_anchor_v6_1
SOURCE_CHECKPOINT=${SOURCE_CHECKPOINT:-${SOURCE_RUN}/checkpoints/global_step_350}
SOURCE_EVAL=/userdata/chenkq/rae_vln/eval_results/activevln_moving_anchor_v6_1_sft_seed2026_step350_official613_20260816_moving_anchor_v6_1

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=moving_anchor_v6
export DUAL_STATE_COMPLETION_ENABLE=0

# Preserve the empirically successful V6 acquisition path exactly.
export CONSTRAINED_MIN_GROUPS=${CONSTRAINED_MIN_GROUPS:-8}
export CONSTRAINED_MIN_MIXED_GROUPS=${CONSTRAINED_MIN_MIXED_GROUPS:-2}
export PROGRESSIVE_PROMOTION_WINDOWS=${PROGRESSIVE_PROMOTION_WINDOWS:-2}
export PROGRESSIVE_ROLLBACK_WINDOWS=${PROGRESSIVE_ROLLBACK_WINDOWS:-3}
export PROGRESSIVE_COOLDOWN_STEPS=${PROGRESSIVE_COOLDOWN_STEPS:-10}
export PROGRESSIVE_PROBE_RATIO=${PROGRESSIVE_PROBE_RATIO:-0.75}
export PROGRESSIVE_PROBE_PROBABILITY=${PROGRESSIVE_PROBE_PROBABILITY:-0.70}
export PROGRESSIVE_HARD_SLOT_R_HIGH=${PROGRESSIVE_HARD_SLOT_R_HIGH:-0.50}
export PROGRESSIVE_HARD_SLOT_R_LOW=${PROGRESSIVE_HARD_SLOT_R_LOW:-0.45}
export PROGRESSIVE_HARD_SLOT_TAIL_MARGIN=${PROGRESSIVE_HARD_SLOT_TAIL_MARGIN:-0.03}

# The base memory configuration must match the serialized V6.1 state exactly;
# the loader then deterministically compresses each route to four critical
# environment-action chunks.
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

export PAC_PROTECTION_MODE=route_bottleneck
export PAC_ROUTE_CRITICAL_CHUNKS=${PAC_ROUTE_CRITICAL_CHUNKS:-4}
export PAC_ROUTE_SENTINEL_PERIOD=${PAC_ROUTE_SENTINEL_PERIOD:-10}
export PAC_ROUTE_RETENTION_COOLDOWN=${PAC_ROUTE_RETENTION_COOLDOWN:-10}
export PAC_ROUTE_RETENTION_RISK_THRESHOLD=${PAC_ROUTE_RETENTION_RISK_THRESHOLD:-0.0}
export PAC_ROUTE_GRADIENT_MODE=${PAC_ROUTE_GRADIENT_MODE:-project}
export PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP=${PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP:-351}
export PAC_ROUTE_CVAR_FRACTION=${PAC_ROUTE_CVAR_FRACTION:-0.50}
export PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS=${PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS:-0.10}
export PAC_ROUTE_MAX_CORRECTION_RATIO=${PAC_ROUTE_MAX_CORRECTION_RATIO:-1.0}
export PAC_ROUTE_MAX_DUAL_UPDATE_RATIO=${PAC_ROUTE_MAX_DUAL_UPDATE_RATIO:-0.10}
# The exact second backward peaked within 0.6 GiB of the H800 limit at 0.42.
# Reserve another ~1.6 GiB without changing rollout or optimizer semantics.
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.40}
export FRONTIER_GRADIENT_GUARD_ENABLE=0

export SEED=2026
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet
export EVAL_EPISODES=613
export EVAL_CHUNKS=16
export EVAL_MAX_ATTEMPTS=3

export SAVE_FREQ=50
export MAX_ACTOR_CKPT_TO_KEEP=1
export MAX_CRITIC_CKPT_TO_KEEP=1
export FULL_TRAINING_STEPS=450
export CONTROLLER_FINAL_STEP=400

export RUN_TAG=${RUN_TAG:-20260819_route_bottleneck_v7_from350}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_route_bottleneck_v7_from350_seed2026_step400_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_route_bottleneck_v7}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
export CONTROLLER_RESUME_FROM_PATH=${CONTROLLER_RESUME_FROM_PATH:-${SOURCE_CHECKPOINT}}
export PROTECTED_EXTERNAL_RESUME_PATH=${PROTECTED_EXTERNAL_RESUME_PATH:-${SOURCE_CHECKPOINT}}

TRAIN_PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python
for path in \
  "${SOURCE_CHECKPOINT}/data.pt" \
  "${SOURCE_CHECKPOINT}/length_frontier.pt" \
  "${SOURCE_CHECKPOINT}/pac_anchor.pt" \
  "${SOURCE_CHECKPOINT}/method_state/amr_rank0.pt" \
  "${SOURCE_CHECKPOINT}/method_state/amr_rank1.pt" \
  "${SOURCE_EVAL}/step350/metrics.json" \
  "${SOURCE_EVAL}/eval_episode_ids.json"; do
  if [[ ! -f "${path}" ]]; then
    echo "Protected V7 fork input is missing: ${path}" >&2
    exit 1
  fi
done

mkdir -p "${RUN_DIR}/checkpoints" "${C_RBS_EVAL_ROOT}/step350"
"${TRAIN_PYTHON}" - \
  "${SOURCE_CHECKPOINT}" \
  "${SOURCE_EVAL}" \
  "${RUN_DIR}" \
  "${C_RBS_EVAL_ROOT}" <<'PY'
import json
import os
import pathlib
import shutil
import sys

source_checkpoint = pathlib.Path(sys.argv[1]).resolve()
source_eval = pathlib.Path(sys.argv[2]).resolve()
run_dir = pathlib.Path(sys.argv[3]).resolve()
eval_root = pathlib.Path(sys.argv[4]).resolve()
allowed = pathlib.Path('/userdata/chenkq').resolve()
for path in (source_checkpoint, source_eval, run_dir, eval_root):
    if allowed not in path.parents:
        raise RuntimeError(f'unsafe V7 fork path: {path}')

target_ids = eval_root / 'eval_episode_ids.json'
target_metrics = eval_root / 'step350' / 'metrics.json'
target_ids.parent.mkdir(parents=True, exist_ok=True)
target_metrics.parent.mkdir(parents=True, exist_ok=True)
for source, target in (
    (source_eval / 'eval_episode_ids.json', target_ids),
    (source_eval / 'step350' / 'metrics.json', target_metrics),
):
    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise RuntimeError(f'V7 baseline seed artifact changed: {target}')
    else:
        temporary = target.with_name('.' + target.name + '.seed.tmp')
        shutil.copy2(source, temporary)
        os.replace(temporary, target)

metrics = json.loads(target_metrics.read_text())
best = {
    'step': 350,
    'protocol': 'official ActiveVLN eval_vlnce.py',
    'episode_ids': str(target_ids),
    'checkpoint': str(source_checkpoint / 'actor' / 'huggingface'),
    'training_checkpoint': str(source_checkpoint),
    'metrics': metrics,
}
best_path = run_dir / 'checkpoints' / 'best_official500.json'
if best_path.exists():
    existing = json.loads(best_path.read_text())
    if existing != best:
        raise RuntimeError(f'V7 seeded best state changed: {best_path}')
else:
    temporary = best_path.with_suffix('.json.seed.tmp')
    temporary.write_text(json.dumps(best, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, best_path)

link = run_dir / 'checkpoints' / 'best_checkpoint'
if link.exists() or link.is_symlink():
    if link.resolve() != source_checkpoint:
        raise RuntimeError(f'V7 best checkpoint link changed: {link}')
else:
    temporary_link = run_dir / 'checkpoints' / '.best_checkpoint.seed.tmp'
    try:
        temporary_link.unlink()
    except FileNotFoundError:
        pass
    temporary_link.symlink_to(source_checkpoint)
    os.replace(temporary_link, link)
print(json.dumps({'seeded_baseline': best}, sort_keys=True))
PY

cd "${ROOT}"
exec bash scripts/run_activevln_counterfactual_rbs350_controller.sh
