#!/usr/bin/env bash
set -euo pipefail

MODE=${1:-}
if [[ "${MODE}" != "baseline" && "${MODE}" != "rbs" ]]; then
  echo "Usage: $0 {baseline|rbs}"
  exit 2
fi

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=2,3; Habitat uses physical GPUs 0,1}"
if [[ "${CUDA_VISIBLE_DEVICES}" != "2,3" ]]; then
  echo "This run requires trainer GPUs 2,3; got ${CUDA_VISIBLE_DEVICES}"
  exit 2
fi

PROJECT_ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
PYTHON=${PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python}
MODEL_PATH=${MODEL_PATH:-/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn}
TRAIN_PARQUET=${TRAIN_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet}
VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet}
SERVER_URL=${SERVER_URL:-http://127.0.0.1:5001}
SEED=${SEED:-2026}
TRAIN_STEPS=${TRAIN_STEPS:-350}
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:-50}
RUN_TAG=${RUN_TAG:-20260721_buffer_v1}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo350}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_online_${MODE}_sft_seed${SEED}_step${TRAIN_STEPS}_unseen500_${RUN_TAG}}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
TMPDIR=${TMPDIR:-/userdata/chenkq/t/o350}
RAY_TMPDIR=${RAY_TMPDIR:-/userdata/chenkq/ray/o350}
RESUME_FROM_PATH=${RESUME_FROM_PATH:-}
RESUME_LOG_FILE=${RESUME_LOG_FILE:-}

# These values are deliberately shared and fixed across the paired runs.
TRAIN_BATCH_SIZE=8
ROLLOUT_N=4
FIXED_STEP_BUDGET=60
FIXED_TURN_BUDGET=20
DYNAMIC_SAMPLING_ATTEMPTS=1
RBS_MIN_PROGRESS_M=${RBS_MIN_PROGRESS_M:-1.0}
RBS_MIN_REGRESSION_M=${RBS_MIN_REGRESSION_M:-0.5}
RBS_MIN_STEPS_AFTER_BEST=${RBS_MIN_STEPS_AFTER_BEST:-6}
RBS_SUCCESS_DISTANCE=${RBS_SUCCESS_DISTANCE:-3.0}
RBS_MAX_BEST_DISTANCE=${RBS_MAX_BEST_DISTANCE:-6.0}
RBS_NEAR_BEST_TOLERANCE_M=${RBS_NEAR_BEST_TOLERANCE_M:-0.5}
RBS_MAX_PREFIX_ACTIONS=${RBS_MAX_PREFIX_ACTIONS:-30}
RBS_TARGET_FRACTION=${RBS_TARGET_FRACTION:-0.25}
RBS_BUFFER_CAPACITY=${RBS_BUFFER_CAPACITY:-256}
RBS_BUFFER_TTL_STEPS=${RBS_BUFFER_TTL_STEPS:-50}
RBS_WARMUP_STEPS=${RBS_WARMUP_STEPS:-0}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.42}
ONLINE_RBS=false
if [[ "${MODE}" == "rbs" ]]; then
  ONLINE_RBS=true
fi

if [[ ! -x "${PYTHON}" ]]; then
  echo "Training interpreter is not executable: ${PYTHON}"
  exit 1
fi
for path in "${MODEL_PATH}/config.json" "${TRAIN_PARQUET}" "${VAL_PARQUET}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Required input is missing: ${path}"
    exit 1
  fi
done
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
      echo "Incomplete resume checkpoint: ${checkpoint_file}"
      exit 1
    fi
  done
  RESUME_STEP=${RESUME_FROM_PATH##*global_step_}
  if [[ ! "${RESUME_STEP}" =~ ^[0-9]+$ ]] || (( RESUME_STEP >= TRAIN_STEPS )); then
    echo "Resume step must be an integer smaller than TRAIN_STEPS=${TRAIN_STEPS}: ${RESUME_FROM_PATH}"
    exit 1
  fi
  EXPECTED_CHECKPOINT_ROOT=$(readlink -f "${RUN_DIR}/checkpoints")
  if [[ "$(dirname "${RESUME_FROM_PATH}")" != "${EXPECTED_CHECKPOINT_ROOT}" ]]; then
    echo "Resume checkpoint must belong to this run: ${EXPECTED_CHECKPOINT_ROOT}"
    exit 1
  fi
  RESUME_OVERRIDES=(
    "trainer.resume_mode=resume_path"
    "trainer.resume_from_path=${RESUME_FROM_PATH}"
  )
elif [[ -e "${RUN_DIR}" ]]; then
  echo "Refusing to overwrite an existing fresh run: ${RUN_DIR}"
  exit 1
fi

source /userdata/chenkq/rae_vln/rae_env.sh
cd "${PROJECT_ROOT}"
mkdir -p "${TMPDIR}" "${RAY_TMPDIR}" "${RUN_DIR}"
export TMPDIR
export RAY_TMPDIR
export PYTHONUNBUFFERED=1
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"
unset RAY_ADDRESS || true

"${PYTHON}" -c 'import sys,urllib.request; urllib.request.urlopen(sys.argv[1] + "/health", timeout=5).read()' "${SERVER_URL%/}"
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
  echo "Root-owned file detected; inspect before training: ${ROOT_OWNED}"
  exit 1
fi

nvidia-smi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
df -h /userdata
df -h /dev/shm
ulimit -n

if [[ -n "${RESUME_FROM_PATH}" ]]; then
  LOG_FILE=${RESUME_LOG_FILE:-${RUN_DIR}/train_resume_step${RESUME_STEP}_to${TRAIN_STEPS}.log}
  if [[ -e "${LOG_FILE}" ]]; then
    echo "Refusing to overwrite an existing resume log: ${LOG_FILE}"
    exit 1
  fi
else
  LOG_FILE=${RUN_DIR}/train.log
fi
echo "mode=${MODE} online_rbs=${ONLINE_RBS}"
echo "initial_model=${MODEL_PATH} (post-SFT; no SFT loss in this run)"
echo "paired_budget=batch${TRAIN_BATCH_SIZE},n${ROLLOUT_N},retry${DYNAMIC_SAMPLING_ATTEMPTS},steps${FIXED_STEP_BUDGET},turns${FIXED_TURN_BUDGET}"
echo "rbs_thresholds=progress${RBS_MIN_PROGRESS_M},regression${RBS_MIN_REGRESSION_M},suffix${RBS_MIN_STEPS_AFTER_BEST},success${RBS_SUCCESS_DISTANCE},maxbest${RBS_MAX_BEST_DISTANCE},nearbest${RBS_NEAR_BEST_TOLERANCE_M},maxprefix${RBS_MAX_PREFIX_ACTIONS}"
echo "online_buffer=fraction${RBS_TARGET_FRACTION},capacity${RBS_BUFFER_CAPACITY},ttl${RBS_BUFFER_TTL_STEPS},warmup${RBS_WARMUP_STEPS}"
echo "trainer_gpus=${CUDA_VISIBLE_DEVICES}; Habitat server uses physical GPUs 0,1"
echo "train_steps=${TRAIN_STEPS} seed=${SEED}"
echo "train_parquet=${TRAIN_PARQUET}"
echo "val_parquet=${VAL_PARQUET}"
echo "run_dir=${RUN_DIR}"
echo "log_file=${LOG_FILE}"
echo "resume_from_path=${RESUME_FROM_PATH:-disabled}"

"${PYTHON}" -m verl.trainer.main_ppo \
  --config-path "${PROJECT_ROOT}/examples/vlnce" \
  --config-name train_vlnce_official_2gpu_h800.yaml \
  "data.train_files=[${TRAIN_PARQUET}]" \
  "data.val_files=[${VAL_PARQUET}]" \
  "data.train_batch_size=${TRAIN_BATCH_SIZE}" \
  "data.seed=${SEED}" \
  "data.shuffle=false" \
  "actor_rollout_ref.model.path=${MODEL_PATH}" \
  "actor_rollout_ref.rollout.seed=${SEED}" \
  "actor_rollout_ref.rollout.n=${ROLLOUT_N}" \
  "actor_rollout_ref.rollout.agent.base_url=${SERVER_URL}" \
  "actor_rollout_ref.rollout.agent.enable_dynamic_sampling=true" \
  "actor_rollout_ref.rollout.agent.max_sample_attempts=${DYNAMIC_SAMPLING_ATTEMPTS}" \
  "actor_rollout_ref.rollout.agent.enable_fallback=false" \
  "actor_rollout_ref.rollout.agent.unmask_gt_actions=false" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.enable=false" \
  "actor_rollout_ref.rollout.agent.rbs.enable=true" \
  "actor_rollout_ref.rollout.agent.rbs.collect_trace=true" \
  "actor_rollout_ref.rollout.agent.rbs.fixed_step_budget=${FIXED_STEP_BUDGET}" \
  "actor_rollout_ref.rollout.agent.rbs.fixed_turn_budget=${FIXED_TURN_BUDGET}" \
  "actor_rollout_ref.rollout.agent.rbs.strict_replay_validation=true" \
  "actor_rollout_ref.rollout.agent.rbs.require_success_group=true" \
  "actor_rollout_ref.rollout.agent.rbs.mask_zero_success_groups=true" \
  "actor_rollout_ref.rollout.agent.rbs.mining.enable=false" \
  "actor_rollout_ref.rollout.agent.rbs.online.enable=${ONLINE_RBS}" \
  "actor_rollout_ref.rollout.agent.rbs.online.target_fraction=${RBS_TARGET_FRACTION}" \
  "actor_rollout_ref.rollout.agent.rbs.online.buffer_capacity=${RBS_BUFFER_CAPACITY}" \
  "actor_rollout_ref.rollout.agent.rbs.online.buffer_ttl_steps=${RBS_BUFFER_TTL_STEPS}" \
  "actor_rollout_ref.rollout.agent.rbs.online.warmup_steps=${RBS_WARMUP_STEPS}" \
  "actor_rollout_ref.rollout.agent.rbs.online.min_progress_m=${RBS_MIN_PROGRESS_M}" \
  "actor_rollout_ref.rollout.agent.rbs.online.min_regression_m=${RBS_MIN_REGRESSION_M}" \
  "actor_rollout_ref.rollout.agent.rbs.online.min_steps_after_best=${RBS_MIN_STEPS_AFTER_BEST}" \
  "actor_rollout_ref.rollout.agent.rbs.online.success_distance=${RBS_SUCCESS_DISTANCE}" \
  "actor_rollout_ref.rollout.agent.rbs.online.max_best_distance=${RBS_MAX_BEST_DISTANCE}" \
  "actor_rollout_ref.rollout.agent.rbs.online.near_best_tolerance_m=${RBS_NEAR_BEST_TOLERANCE_M}" \
  "actor_rollout_ref.rollout.agent.rbs.online.max_prefix_actions=${RBS_MAX_PREFIX_ACTIONS}" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.enable=false" \
  "actor_rollout_ref.rollout.agent.sgca.use_clause_state=false" \
  "actor_rollout_ref.rollout.agent.reward.reward_type=weighted_success_ndtw" \
  "actor_rollout_ref.rollout.agent.reward.success_reward_base=15" \
  "actor_rollout_ref.rollout.agent.reward.ndtw_reward_base=0" \
  "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
  "trainer.n_gpus_per_node=2" \
  "trainer.total_training_steps=${TRAIN_STEPS}" \
  "trainer.total_epochs=1" \
  "trainer.save_freq=${SAVE_FREQ}" \
  "trainer.test_freq=${TEST_FREQ}" \
  "trainer.save_best_only=true" \
  "trainer.best_metric_key=val/nav/sr" \
  "trainer.best_metric_mode=max" \
  "trainer.best_metric_tie_break_key=val/nav/distance_to_goal/mean" \
  "trainer.best_metric_tie_break_mode=min" \
  "trainer.max_actor_ckpt_to_keep=1" \
  "trainer.max_critic_ckpt_to_keep=1" \
  "trainer.logger=['console']" \
  "trainer.project_name=activevln_online_rbs_pair" \
  "trainer.experiment_name=${EXPERIMENT_NAME}" \
  "trainer.default_local_dir=${RUN_DIR}/checkpoints" \
  "${RESUME_OVERRIDES[@]}" \
  "ray_init.num_cpus=8" \
  "+ray_init._temp_dir=${RAY_TMPDIR}" 2>&1 | tee "${LOG_FILE}"
