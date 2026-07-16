#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set the explicit training GPU IDs (2,3 for this server)}"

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
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_official_r2r_seed2026_step100_unseen500_20260715}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_official_grpo100}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
RESUME_FROM_PATH=${RESUME_FROM_PATH:-}
TMPDIR=${TMPDIR:-/userdata/chenkq/tmp/aoff100}

if [[ "${CUDA_VISIBLE_DEVICES}" != "2,3" ]]; then
  echo "This 0/1-server + 2/3-trainer run requires CUDA_VISIBLE_DEVICES=2,3; got ${CUDA_VISIBLE_DEVICES}"
  exit 2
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

source /userdata/chenkq/rae_vln/rae_env.sh
cd "${PROJECT_ROOT}"
mkdir -p "${TMPDIR}" "${LOG_ROOT}"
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

RESUME_OVERRIDES=("trainer.resume_mode=disable")
if [[ -n "${RESUME_FROM_PATH}" ]]; then
  RESUME_FROM_PATH=$(readlink -f "${RESUME_FROM_PATH}")
  for pattern in \
    "${RESUME_FROM_PATH}/actor/model_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/actor/optim_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/actor/extra_state_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/data.pt"; do
    if [[ ! -f "${pattern}" ]]; then
      echo "Incomplete resume checkpoint: ${pattern}"
      exit 1
    fi
  done
  RESUME_STEP=${RESUME_FROM_PATH##*global_step_}
  if [[ ! "${RESUME_STEP}" =~ ^[0-9]+$ ]] || (( RESUME_STEP >= TRAIN_STEPS )); then
    echo "Resume step must be an integer smaller than TRAIN_STEPS=${TRAIN_STEPS}: ${RESUME_FROM_PATH}"
    exit 1
  fi
  EXPECTED_ROOT=$(readlink -f "${RUN_DIR}/checkpoints")
  if [[ "$(dirname "${RESUME_FROM_PATH}")" != "${EXPECTED_ROOT}" ]]; then
    echo "Resume checkpoint must belong to this run: ${EXPECTED_ROOT}"
    exit 1
  fi
  RESUME_OVERRIDES=(
    "trainer.resume_mode=resume_path"
    "trainer.resume_from_path=${RESUME_FROM_PATH}"
  )
  LOG_FILE=${RUN_DIR}/train_resume_step${RESUME_STEP}_to${TRAIN_STEPS}.log
else
  if [[ -e "${RUN_DIR}" ]]; then
    echo "Refusing to overwrite an existing fresh run: ${RUN_DIR}"
    exit 1
  fi
  mkdir -p "${RUN_DIR}"
  LOG_FILE=${RUN_DIR}/train.log
fi

nvidia-smi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
df -h /userdata
df -h /dev/shm
ulimit -n

echo "official_activevln_config=examples/vlnce/train_vlnce_official_2gpu_h800.yaml"
echo "gpus=${CUDA_VISIBLE_DEVICES} (Habitat server remains on physical GPUs 0,1)"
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
  "data.seed=${SEED}" \
  "actor_rollout_ref.model.path=${MODEL_PATH}" \
  "actor_rollout_ref.rollout.seed=${SEED}" \
  "actor_rollout_ref.rollout.agent.base_url=${SERVER_URL}" \
  "actor_rollout_ref.rollout.agent.enable_dynamic_sampling=true" \
  "actor_rollout_ref.rollout.agent.max_sample_attempts=2" \
  "actor_rollout_ref.rollout.agent.enable_fallback=false" \
  "actor_rollout_ref.rollout.agent.unmask_gt_actions=false" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.enable=false" \
  "actor_rollout_ref.rollout.agent.rbs.enable=false" \
  "actor_rollout_ref.rollout.agent.rbs.mining.enable=false" \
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
  "trainer.save_best_only=false" \
  "trainer.max_actor_ckpt_to_keep=1" \
  "trainer.max_critic_ckpt_to_keep=1" \
  "trainer.logger=['console']" \
  "trainer.project_name=activevln_official" \
  "trainer.experiment_name=${EXPERIMENT_NAME}" \
  "trainer.default_local_dir=${RUN_DIR}/checkpoints" \
  "${RESUME_OVERRIDES[@]}" 2>&1 | tee "${LOG_FILE}"
