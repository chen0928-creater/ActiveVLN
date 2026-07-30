#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
PYTHON=/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python
SEED=2026
FRONTIER_MODE=${FRONTIER_MODE:-local_v2}
if [[ "${FRONTIER_MODE}" != "local_v2" \
   && "${FRONTIER_MODE}" != "progressive_v3" \
   && "${FRONTIER_MODE}" != "progressive_v3_1" ]]; then
  echo "FRONTIER_MODE must be local_v2, progressive_v3, or progressive_v3_1." >&2
  exit 2
fi
if [[ "${FRONTIER_MODE}" == "progressive_v3_1" ]]; then
  DEFAULT_RUN_TAG=20260730_progressive_frontier_v3_1_completion_v1
elif [[ "${FRONTIER_MODE}" == "progressive_v3" ]]; then
  DEFAULT_RUN_TAG=20260730_progressive_frontier_v3_completion_v1
else
  DEFAULT_RUN_TAG=20260730_local_frontier_v2_completion_v1
fi
RUN_TAG=${RUN_TAG:-${DEFAULT_RUN_TAG}}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_local_completion_step250_to300_seed${SEED}_${RUN_TAG}}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_local_completion}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

SOURCE_EXPERIMENT=/userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_grpo350/activevln_length_dual_frontier_sft_seed2026_step350_official500_20260728_length_dual_v1
SOURCE_FORK=${SOURCE_EXPERIMENT}/fork_snapshots/global_step_250_fork
SOURCE_CHECKPOINT=${SOURCE_FORK}/checkpoint
SOURCE_ROLLOUT=${SOURCE_EXPERIMENT}/checkpoints/rollout.jsonl
SOURCE_METRICS=${SOURCE_FORK}/metrics_201_250.parquet
SOURCE_EVAL=/userdata/chenkq/rae_vln/eval_results/activevln_length_dual_frontier_sft_seed2026_step350_official500_20260728_length_dual_v1
DEST_CHECKPOINT=${RUN_DIR}/checkpoints/global_step_250

cd "${ROOT}"

for path in \
  "${PYTHON}" \
  "${SOURCE_FORK}/ARCHIVE_COMPLETE.json" \
  "${SOURCE_CHECKPOINT}/actor/model_world_size_2_rank_0.pt" \
  "${SOURCE_CHECKPOINT}/actor/model_world_size_2_rank_1.pt" \
  "${SOURCE_CHECKPOINT}/actor/optim_world_size_2_rank_0.pt" \
  "${SOURCE_CHECKPOINT}/actor/optim_world_size_2_rank_1.pt" \
  "${SOURCE_CHECKPOINT}/data.pt" \
  "${SOURCE_CHECKPOINT}/length_frontier.pt" \
  "${SOURCE_CHECKPOINT}/method_state/amr_rank0.pt" \
  "${SOURCE_CHECKPOINT}/method_state/amr_rank1.pt" \
  "${SOURCE_ROLLOUT}" \
  "${SOURCE_METRICS}" \
  "${SOURCE_EVAL}/step250/metrics.json" \
  "${SOURCE_EVAL}/r2r_val_unseen_seed2026_500_episode_ids.json"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing protected step250 input: ${path}" >&2
    exit 1
  fi
done

if [[ ! -d "${DEST_CHECKPOINT}" ]]; then
  if [[ -e "${RUN_DIR}" ]] || [[ -e "${EVAL_ROOT}" ]]; then
    echo "Refusing partial branch preparation: RUN_DIR or EVAL_ROOT already exists." >&2
    echo "RUN_DIR=${RUN_DIR}" >&2
    echo "EVAL_ROOT=${EVAL_ROOT}" >&2
    exit 1
  fi
  mkdir -p "${RUN_DIR}/checkpoints" "${EVAL_ROOT}/step250"
  # The 58 GiB model/optimizer tree is immutable at resume time. Hard links
  # provide an independent branch without duplicating it; the protected fork
  # remains valid even if this branch later prunes its own step250 directory.
  cp -al -- "${SOURCE_CHECKPOINT}" "${DEST_CHECKPOINT}"
  if [[ "${FRONTIER_MODE}" == "progressive_v3" \
     || "${FRONTIER_MODE}" == "progressive_v3_1" ]]; then
    "${PYTHON}" tools/rbs/migrate_progressive_frontier_v3.py \
      --source-state "${SOURCE_CHECKPOINT}/length_frontier.pt" \
      --rollout-jsonl "${SOURCE_ROLLOUT}" \
      --metrics-parquet "${SOURCE_METRICS}" \
      --output-state "${DEST_CHECKPOINT}/length_frontier.pt" \
      --history-start 201 \
      --history-end 250 \
      --window-start 231 \
      --sampling-mode "${FRONTIER_MODE}"
  else
    "${PYTHON}" tools/rbs/migrate_local_frontier_v2.py \
      --source-state "${SOURCE_CHECKPOINT}/length_frontier.pt" \
      --rollout-jsonl "${SOURCE_ROLLOUT}" \
      --output-state "${DEST_CHECKPOINT}/length_frontier.pt" \
      --history-start 201 \
      --history-end 250 \
      --window-start 231
  fi
  cp -- "${SOURCE_EVAL}/step250/metrics.json" \
    "${EVAL_ROOT}/step250/metrics.json"
  cp -- "${SOURCE_EVAL}/r2r_val_unseen_seed2026_500_episode_ids.json" \
    "${EVAL_ROOT}/r2r_val_unseen_seed2026_500_episode_ids.json"
  echo 250 > "${RUN_DIR}/checkpoints/latest_checkpointed_iteration.txt"
  "${PYTHON}" - \
    "${EVAL_ROOT}/step250/metrics.json" \
    "${EVAL_ROOT}/r2r_val_unseen_seed2026_500_episode_ids.json" \
    "${RUN_DIR}/checkpoints/best_official500.json" <<'PY'
import json
import os
import pathlib
import sys

metrics_path = pathlib.Path(sys.argv[1]).resolve()
episode_ids = pathlib.Path(sys.argv[2]).resolve()
output = pathlib.Path(sys.argv[3]).resolve()
payload = {
    "episode_ids": str(episode_ids),
    "metrics": json.loads(metrics_path.read_text()),
    "protocol": "official ActiveVLN eval_vlnce.py",
    "step": 250,
}
temporary = output.with_suffix(".json.tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
link = output.parent / "best_checkpoint"
temporary_link = output.parent / ".best_checkpoint.tmp"
try:
    temporary_link.unlink()
except FileNotFoundError:
    pass
temporary_link.symlink_to("global_step_250")
os.replace(temporary_link, link)
PY
  {
    echo "created_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "source_fork=${SOURCE_FORK}"
    echo "source_checkpoint=${SOURCE_CHECKPOINT}"
    echo "resume_step=250"
    echo "target_step=300"
    echo "full_optimizer_schedule=350"
    echo "length_frontier=${FRONTIER_MODE}"
    if [[ "${FRONTIER_MODE}" == "progressive_v3_1" ]]; then
      echo "layout=fixed:5_uniform+1_conservative_main+1_global_harder_probe+1_coverage"
      echo "progressive_signal=successful_positive_advantage_squared_over_actor_tokens"
      echo "progressive_history=50_steps"
      echo "progressive_control=20_steps,main_moves_one_bin,probe_scans_all_harder_bins"
      echo "progressive_bootstrap=1000,central80pct"
      echo "progressive_hysteresis=promote2,rollback3,cooldown20"
      echo "progressive_probe=ratio0.80,probability0.80,score0.75"
      echo "progressive_transition=lcb_ratio0.70"
      echo "progressive_rollback=ratio0.70,probability_below0.20"
      echo "progressive_dynamic_third_slot=disabled"
    elif [[ "${FRONTIER_MODE}" == "progressive_v3" ]]; then
      echo "layout=adaptive:5_uniform+2_progressive+1_coverage_or_4_uniform+3_progressive+1_coverage"
      echo "progressive_signal=K0:0,K1:1,K2:1,K3:0.5,K4:0"
      echo "progressive_history=50_steps"
      echo "progressive_control=20_steps,adjacent_only"
      echo "progressive_bootstrap=1000,central80pct"
      echo "progressive_hysteresis=promote2,rollback3,cooldown20"
      echo "progressive_hard_slots=base2,max3,promote2_easy_windows,rollback2_hard_windows"
      echo "progressive_hard_trigger=level_ge_B3,R_ge_0.50,q3+q4_ge_q0+q1+0.03"
      echo "progressive_hard_rollback=R_le_0.45_or_q0_ge_q4+0.03"
    else
      echo "layout=5_uniform+2_local_frontier+1_coverage"
    fi
    echo "maturation=navigation+goal_completion"
    echo "maturation_schedule=completion,completion,navigation_with_fallback"
    echo "completion_candidate=first_nonterminal_state_at_distance_le_3m"
    echo "completion_remaining_budget=actions_ge_4,turns_ge_2"
    echo "retry_budget=unchanged_official_two_rounds,max_one_maturation_group"
    echo "replay=strict_physical_and_model_context"
    echo "replay_prefix_actor_loss=zero"
    echo "official_eval=fixed_seed2026_500_at_step300"
    echo "gpus=0,1_habitat;2,3_trainer_or_eval_vllm"
  } > "${RUN_DIR}/BRANCH_CONTRACT.txt"
else
  for path in \
    "${DEST_CHECKPOINT}/actor/model_world_size_2_rank_0.pt" \
    "${DEST_CHECKPOINT}/data.pt" \
    "${DEST_CHECKPOINT}/length_frontier.pt" \
    "${DEST_CHECKPOINT}/method_state/amr_rank0.pt" \
    "${EVAL_ROOT}/step250/metrics.json" \
    "${RUN_DIR}/checkpoints/best_official500.json"; do
    if [[ ! -e "${path}" ]]; then
      echo "Prepared branch is incomplete: ${path}" >&2
      exit 1
    fi
  done
fi

if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then
  echo "Prepared and audited branch without starting GPU processes: ${RUN_DIR}"
  exit 0
fi

export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE="${FRONTIER_MODE}"
export DUAL_STATE_COMPLETION_ENABLE=1
export COMPLETION_FRESH_AGE_MIN=${COMPLETION_FRESH_AGE_MIN:-1}
export COMPLETION_FRESH_AGE_MAX=${COMPLETION_FRESH_AGE_MAX:-3}
export CONTROLLER_FINAL_STEP=300
export CONTROLLER_RESUME_FROM_PATH="${DEST_CHECKPOINT}"
export SEED RUN_TAG EXPERIMENT_NAME LOG_ROOT RUN_DIR
export C_RBS_EVAL_ROOT="${EVAL_ROOT}"

exec bash scripts/run_activevln_counterfactual_rbs350_controller.sh
