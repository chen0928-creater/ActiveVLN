#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
RUN_DIR=/userdata/chenkq/rae_vln/logs/activevln_progressive31_completion/activevln_progressive31_completion_step250_to300_seed2026_20260730_progressive_frontier_v3_1_completion_v1
EVAL_ROOT=/userdata/chenkq/rae_vln/eval_results/activevln_progressive31_completion_step250_to300_seed2026_20260730_progressive_frontier_v3_1_completion_v1
CHECKPOINT_ROOT=${RUN_DIR}/checkpoints
STEP300=${CHECKPOINT_ROOT}/global_step_300
SNAPSHOT_ROOT=${RUN_DIR}/fork_snapshots
STEP300_SNAPSHOT=${SNAPSHOT_ROOT}/global_step_300_continue
SOURCE_STEP250=/userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_grpo350/activevln_length_dual_frontier_sft_seed2026_step350_official500_20260728_length_dual_v1/checkpoints/global_step_250
PROTECTED_STEP250_ROOT=/userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_grpo350/activevln_length_dual_frontier_sft_seed2026_step350_official500_20260728_length_dual_v1/fork_snapshots/global_step_250_fork
PROTECTED_STEP250_CHECKPOINT=${PROTECTED_STEP250_ROOT}/checkpoint
STATE_FILE=${RUN_DIR}/controller_state.txt
EXIT_STATUS_FILE=${RUN_DIR}/controller_exit_status.txt
PRIOR_CONTROLLER_PID=${PRIOR_CONTROLLER_PID:-}
POLL_SECONDS=${POLL_SECONDS:-30}

required_base_checkpoint_files=(
  actor/model_world_size_2_rank_0.pt
  actor/model_world_size_2_rank_1.pt
  actor/optim_world_size_2_rank_0.pt
  actor/optim_world_size_2_rank_1.pt
  actor/extra_state_world_size_2_rank_0.pt
  actor/extra_state_world_size_2_rank_1.pt
  actor/huggingface/config.json
  data.pt
  length_frontier.pt
  method_state/amr_rank0.pt
  method_state/amr_rank1.pt
)
required_step300_files=(
  "${required_base_checkpoint_files[@]}"
  method_state/completion_amr_rank0.pt
  method_state/completion_amr_rank1.pt
)

state_value() {
  local key=$1
  if [[ -f "${STATE_FILE}" ]]; then
    sed -n "s/^${key}=//p" "${STATE_FILE}" | tail -1
  fi
}

validate_step300_tree() {
  local root=$1
  local relative
  for relative in "${required_step300_files[@]}"; do
    if [[ ! -f "${root}/${relative}" ]]; then
      echo "Incomplete step300 continuation state: ${root}/${relative}" >&2
      return 1
    fi
  done
}

validate_base_checkpoint_tree() {
  local root=$1
  local relative
  for relative in "${required_base_checkpoint_files[@]}"; do
    if [[ ! -f "${root}/${relative}" ]]; then
      echo "Incomplete checkpoint state: ${root}/${relative}" >&2
      return 1
    fi
  done
}

wait_for_training_checkpoint() {
  local phase step status exit_status
  while true; do
    phase=$(state_value phase)
    step=$(state_value step)
    status=$(state_value status)
    echo "Waiting for completed step300 checkpoint: phase=${phase:-unknown} step=${step:-unknown} status=${status:-unknown}"
    if [[ "${phase}" == "training" \
       && "${step}" == "300" \
       && "${status}" == "complete" ]]; then
      validate_step300_tree "${STEP300}"
      return
    fi
    if [[ -f "${EXIT_STATUS_FILE}" ]]; then
      read -r exit_status < "${EXIT_STATUS_FILE}"
      echo "The step250-to300 controller exited before a complete step300 checkpoint: status=${exit_status}" >&2
      exit 1
    fi
    sleep "${POLL_SECONDS}"
  done
}

snapshot_step300() {
  local temporary
  mkdir -p "${SNAPSHOT_ROOT}"
  if [[ -e "${STEP300_SNAPSHOT}" ]]; then
    validate_step300_tree "${STEP300_SNAPSHOT}"
    echo "Verified existing protected step300 continuation snapshot: ${STEP300_SNAPSHOT}"
    return
  fi
  temporary=${SNAPSHOT_ROOT}/.global_step_300_continue.tmp.$$
  if [[ -e "${temporary}" ]]; then
    echo "Refusing unexpected temporary snapshot path: ${temporary}" >&2
    exit 1
  fi
  cp -al -- "${STEP300}" "${temporary}"
  validate_step300_tree "${temporary}"
  mv -- "${temporary}" "${STEP300_SNAPSHOT}"
  {
    echo "created_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "source=${STEP300}"
    echo "snapshot=${STEP300_SNAPSHOT}"
    echo "purpose=protect_exact_step300_state_until_step350_continuation_completes"
    echo "copy_mode=hard_links_no_weight_duplication"
  } > "${SNAPSHOT_ROOT}/global_step_300_continue_manifest.txt"
  echo "Created protected step300 continuation snapshot: ${STEP300_SNAPSHOT}"
}

wait_for_prior_controller() {
  local exit_status command_line
  while [[ ! -f "${EXIT_STATUS_FILE}" ]]; do
    echo "Waiting for step300 official500 evaluation and controller exit."
    sleep "${POLL_SECONDS}"
  done
  read -r exit_status < "${EXIT_STATUS_FILE}"
  if [[ "${exit_status}" != "0" ]]; then
    echo "Step300 controller failed with status=${exit_status}; preserving snapshot and not starting step350." >&2
    exit 1
  fi
  if [[ -n "${PRIOR_CONTROLLER_PID}" ]]; then
    while kill -0 "${PRIOR_CONTROLLER_PID}" 2>/dev/null; do
      command_line=$(tr '\0' ' ' < "/proc/${PRIOR_CONTROLLER_PID}/cmdline" 2>/dev/null || true)
      if [[ "${command_line}" != *"run_activevln_counterfactual_rbs350_controller.sh"* ]]; then
        echo "PID ${PRIOR_CONTROLLER_PID} no longer identifies the prior controller; stopping rather than risking overlap." >&2
        exit 1
      fi
      echo "Waiting for prior controller cleanup: PID=${PRIOR_CONTROLLER_PID}"
      sleep "${POLL_SECONDS}"
    done
  fi
  if [[ ! -f "${EVAL_ROOT}/step300/metrics.json" ]]; then
    echo "Missing completed official500 metrics: ${EVAL_ROOT}/step300/metrics.json" >&2
    exit 1
  fi
  if [[ ! -f "${CHECKPOINT_ROOT}/best_official500.json" ]]; then
    echo "Missing best official500 state: ${CHECKPOINT_ROOT}/best_official500.json" >&2
    exit 1
  fi
}

restore_step300_if_pruned() {
  local temporary
  if [[ -e "${STEP300}" ]]; then
    validate_step300_tree "${STEP300}"
    echo "Formal step300 checkpoint was retained by best-checkpoint pruning."
    return
  fi
  temporary=${CHECKPOINT_ROOT}/.global_step_300.restore.tmp.$$
  if [[ -e "${temporary}" ]]; then
    echo "Refusing unexpected restore path: ${temporary}" >&2
    exit 1
  fi
  cp -al -- "${STEP300_SNAPSHOT}" "${temporary}"
  validate_step300_tree "${temporary}"
  mv -- "${temporary}" "${STEP300}"
  echo "Restored exact step300 checkpoint for continuation: ${STEP300}"
}

cleanup_nonbest_weights_after_success() {
  local best_step best_checkpoint
  best_step=$(
    /userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python \
      - "${CHECKPOINT_ROOT}/best_official500.json" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
state = json.loads(path.read_text())
print(int(state["step"]))
PY
  )
  best_checkpoint=${CHECKPOINT_ROOT}/global_step_${best_step}
  if (( best_step >= 300 )); then
    validate_step300_tree "${best_checkpoint}"
  else
    # The protected step250 predates the completion-AMR module. Its original
    # checkpoint is complete without the two later completion-AMR state files.
    validate_base_checkpoint_tree "${best_checkpoint}"
  fi

  echo "Verified final best official500 checkpoint before continuation cleanup:"
  echo "best_step=${best_step}"
  echo "best_checkpoint=${best_checkpoint}"
  echo "Deleting temporary step300 continuation snapshot after successful step350 controller completion:"
  du -sh "${STEP300_SNAPSHOT}" 2>/dev/null || true
  echo "exact_path=${STEP300_SNAPSHOT}"
  /userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python \
    - \
    "${STEP300_SNAPSHOT}" \
    "${SNAPSHOT_ROOT}" \
    "${SOURCE_STEP250}" \
    "${PROTECTED_STEP250_ROOT}" \
    "${PROTECTED_STEP250_CHECKPOINT}" \
    "${CHECKPOINT_ROOT}" \
    "${best_step}" <<'PY'
import pathlib
import shutil
import sys

path = pathlib.Path(sys.argv[1]).resolve()
root = pathlib.Path(sys.argv[2]).resolve()
source_step250 = pathlib.Path(sys.argv[3]).resolve()
protected_step250_root = pathlib.Path(sys.argv[4]).resolve()
protected_step250_checkpoint = pathlib.Path(sys.argv[5]).resolve()
checkpoint_root = pathlib.Path(sys.argv[6]).resolve()
best_step = int(sys.argv[7])
allowed = pathlib.Path("/userdata/chenkq").resolve()
formal = sorted(
    item for item in checkpoint_root.glob("global_step_*")
    if item.is_dir() and item.name.removeprefix("global_step_").isdigit()
)
expected_best = checkpoint_root / f"global_step_{best_step}"
if formal != [expected_best]:
    raise RuntimeError(
        "refusing cleanup before the controller has retained exactly one best "
        f"checkpoint, best={expected_best}, found={formal}"
    )
if (
    allowed not in path.parents
    or path.parent != root
    or path.name != "global_step_300_continue"
):
    raise RuntimeError(f"refusing unsafe continuation snapshot deletion: {path}")
if path.exists():
    shutil.rmtree(path)
manifest = root / "global_step_300_continue_manifest.txt"
if manifest.exists():
    manifest.unlink()
print(f"deleted exact temporary continuation snapshot: {path}")

expected_source = pathlib.Path(
    "/userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_grpo350/"
    "activevln_length_dual_frontier_sft_seed2026_step350_official500_"
    "20260728_length_dual_v1/checkpoints/global_step_250"
).resolve()
expected_protected_root = pathlib.Path(
    "/userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_grpo350/"
    "activevln_length_dual_frontier_sft_seed2026_step350_official500_"
    "20260728_length_dual_v1/fork_snapshots/global_step_250_fork"
).resolve()
if source_step250 != expected_source:
    raise RuntimeError(f"refusing unexpected source step250 deletion: {source_step250}")
if protected_step250_root != expected_protected_root:
    raise RuntimeError(
        f"refusing unexpected protected step250 root: {protected_step250_root}"
    )
if (
    protected_step250_checkpoint.parent != protected_step250_root
    or protected_step250_checkpoint.name != "checkpoint"
):
    raise RuntimeError(
        "refusing unexpected protected step250 checkpoint deletion: "
        f"{protected_step250_checkpoint}"
    )
if source_step250.exists():
    shutil.rmtree(source_step250)
    print(f"deleted exact old source step250 weight tree: {source_step250}")

if best_step == 250:
    # Keep the current run's formal global_step_250 as the sole weight tree.
    # Preserve the small archived RNG/sampler/config metadata, but remove its
    # duplicate hard-linked checkpoint payload and model_optimizer symlink.
    if protected_step250_checkpoint.exists():
        shutil.rmtree(protected_step250_checkpoint)
        print(
            "deleted duplicate protected step250 weight tree while preserving "
            f"metadata: {protected_step250_checkpoint}"
        )
    model_optimizer = protected_step250_root / "model_optimizer"
    if model_optimizer.is_symlink():
        model_optimizer.unlink()
    for stale_name in (
        "ARCHIVE_COMPLETE.json",
        "checksums.sha256",
        "checkpoint_inventory.json",
    ):
        stale = protected_step250_root / stale_name
        if stale.exists():
            stale.unlink()
    (protected_step250_root / "WEIGHT_LOCATION.txt").write_text(
        "The sole retained step250 weight tree is:\\n"
        f"{expected_best}\\n"
        "This directory retains only the step250 RNG, sampler, configuration, "
        "source, and diagnostic metadata.\\n"
    )
else:
    # The official500-selected best is step300 or step350, so no step250
    # recovery state or weight payload remains useful.
    if protected_step250_root.exists():
        shutil.rmtree(protected_step250_root)
        print(f"deleted non-best protected step250 archive: {protected_step250_root}")

formal_after = sorted(
    item for item in checkpoint_root.glob("global_step_*")
    if item.is_dir() and item.name.removeprefix("global_step_").isdigit()
)
if formal_after != [expected_best]:
    raise RuntimeError(
        "expected exactly one formal best checkpoint after cleanup, "
        f"best={expected_best}, found={formal_after}"
    )
print(f"verified sole formal checkpoint: {expected_best}")
PY
}

cd "${ROOT}"
wait_for_training_checkpoint
snapshot_step300
wait_for_prior_controller
restore_step300_if_pruned

if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:5001/health >/dev/null 2>&1; then
  echo "Training server port 5001 remains occupied after prior controller exit." >&2
  exit 1
fi
if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:8003/v1/models >/dev/null 2>&1; then
  echo "Evaluation vLLM port 8003 remains occupied after prior controller exit." >&2
  exit 1
fi

export SEED=2026
export RUN_TAG=20260730_progressive_frontier_v3_1_completion_v1
export EXPERIMENT_NAME=activevln_progressive31_completion_step250_to300_seed2026_${RUN_TAG}
export LOG_ROOT=/userdata/chenkq/rae_vln/logs/activevln_progressive31_completion
export RUN_DIR
export C_RBS_EVAL_ROOT="${EVAL_ROOT}"
export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=progressive_v3_1
export DUAL_STATE_COMPLETION_ENABLE=1
export COMPLETION_FRESH_AGE_MIN=1
export COMPLETION_FRESH_AGE_MAX=3
export CONTROLLER_FINAL_STEP=350
export CONTROLLER_RESUME_FROM_PATH="${STEP300}"

{
  echo "continuation_started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "resume=${STEP300}"
  echo "target=350"
  echo "gpus=0,1_habitat;2,3_trainer_or_eval_vllm"
  echo "method=progressive_v3_1_unchanged"
  echo "official_eval=fixed_seed2026_same_500_at_step350"
} > "${RUN_DIR}/CONTINUATION_STEP300_TO350.txt"

echo "Starting exact step300-to350 continuation with unchanged Progressive v3.1 configuration."
if bash scripts/run_activevln_counterfactual_rbs350_controller.sh; then
  controller_status=0
else
  controller_status=$?
fi
if (( controller_status != 0 )); then
  echo "Step300-to350 controller failed with status=${controller_status}; preserving the step300 continuation snapshot for recovery." >&2
  exit "${controller_status}"
fi
cleanup_nonbest_weights_after_success
echo "Step300-to350 continuation completed; only the official500-selected best weight remains across steps 250, 300, and 350."
