#!/usr/bin/env bash
set -euo pipefail

MODE=${1:-}
if [[ "${MODE}" != "baseline" && "${MODE}" != "rbs" ]]; then
  echo "Usage: $0 {baseline|rbs}"
  exit 2
fi

: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES=2,3; Habitat uses physical GPUs 0,1}"
if [[ "${CUDA_VISIBLE_DEVICES}" != "2,3" ]]; then
  echo "This paired run requires trainer GPUs 2,3; got ${CUDA_VISIBLE_DEVICES}"
  exit 2
fi

PROJECT_ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
PYTHON=${PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python}
MODEL_PATH=${MODEL_PATH:-/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn}
TRAIN_PARQUET=${TRAIN_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet}
VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet}
SERVER_URL=${SERVER_URL:-http://127.0.0.1:5001}
SEED=${SEED:-2026}
TRAIN_STEPS=${TRAIN_STEPS:-100}
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:-50}
RUN_TAG=${RUN_TAG:-20260716_v1}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_online_rbs_grpo100}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_online_${MODE}_sft_seed${SEED}_step${TRAIN_STEPS}_unseen500_${RUN_TAG}}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
TMPDIR=${TMPDIR:-/userdata/chenkq/tmp/activevln_online_${MODE}_${SEED}}

# These values are deliberately shared and fixed across the paired runs.
TRAIN_BATCH_SIZE=8
ROLLOUT_N=4
FIXED_STEP_BUDGET=60
FIXED_TURN_BUDGET=20
DYNAMIC_SAMPLING_ATTEMPTS=1
RBS_MIN_PROGRESS_M=${RBS_MIN_PROGRESS_M:-1.0}
RBS_MIN_REGRESSION_M=${RBS_MIN_REGRESSION_M:-0.5}
RBS_MIN_STEPS_AFTER_BEST=${RBS_MIN_STEPS_AFTER_BEST:-3}
RBS_SUCCESS_DISTANCE=${RBS_SUCCESS_DISTANCE:-3.0}
RBS_MAX_BEST_DISTANCE=${RBS_MAX_BEST_DISTANCE:-6.0}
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
if [[ -e "${RUN_DIR}" ]]; then
  echo "Refusing to overwrite an existing run: ${RUN_DIR}"
  exit 1
fi

source /userdata/chenkq/rae_vln/rae_env.sh
cd "${PROJECT_ROOT}"
mkdir -p "${TMPDIR}" "${RUN_DIR}"
export TMPDIR
export PYTHONUNBUFFERED=1
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"

"${PYTHON}" -c 'import sys,urllib.request; urllib.request.urlopen(sys.argv[1] + "/health", timeout=5).read()' "${SERVER_URL%/}"
"${PYTHON}" tools/rbs/check_vlnce_server_coverage.py \
  --server-url "${SERVER_URL}" \
  --parquet "${TRAIN_PARQUET}" \
  --parquet "${VAL_PARQUET}"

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

LOG_FILE=${RUN_DIR}/train.log
echo "mode=${MODE} online_rbs=${ONLINE_RBS}"
echo "initial_model=${MODEL_PATH} (post-SFT; no SFT loss in this run)"
echo "paired_budget=batch${TRAIN_BATCH_SIZE},n${ROLLOUT_N},retry${DYNAMIC_SAMPLING_ATTEMPTS},steps${FIXED_STEP_BUDGET},turns${FIXED_TURN_BUDGET}"
echo "rbs_thresholds=progress${RBS_MIN_PROGRESS_M},regression${RBS_MIN_REGRESSION_M},suffix${RBS_MIN_STEPS_AFTER_BEST},success${RBS_SUCCESS_DISTANCE},maxbest${RBS_MAX_BEST_DISTANCE}"
echo "gpus=${CUDA_VISIBLE_DEVICES} (Habitat server uses physical GPUs 0,1)"
echo "train_steps=${TRAIN_STEPS} seed=${SEED}"
echo "train_parquet=${TRAIN_PARQUET}"
echo "val_parquet=${VAL_PARQUET}"
echo "run_dir=${RUN_DIR}"
echo "log_file=${LOG_FILE}"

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
  "actor_rollout_ref.rollout.agent.rbs.mining.enable=false" \
  "actor_rollout_ref.rollout.agent.rbs.online.enable=${ONLINE_RBS}" \
  "actor_rollout_ref.rollout.agent.rbs.online.min_progress_m=${RBS_MIN_PROGRESS_M}" \
  "actor_rollout_ref.rollout.agent.rbs.online.min_regression_m=${RBS_MIN_REGRESSION_M}" \
  "actor_rollout_ref.rollout.agent.rbs.online.min_steps_after_best=${RBS_MIN_STEPS_AFTER_BEST}" \
  "actor_rollout_ref.rollout.agent.rbs.online.success_distance=${RBS_SUCCESS_DISTANCE}" \
  "actor_rollout_ref.rollout.agent.rbs.online.max_best_distance=${RBS_MAX_BEST_DISTANCE}" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.enable=false" \
  "actor_rollout_ref.rollout.agent.sgca.use_clause_state=false" \
  "actor_rollout_ref.rollout.agent.reward.reward_type=weighted_success_ndtw" \
  "actor_rollout_ref.rollout.agent.reward.success_reward_base=15" \
  "actor_rollout_ref.rollout.agent.reward.ndtw_reward_base=0" \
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
  "trainer.resume_mode=disable" 2>&1 | tee "${LOG_FILE}"
