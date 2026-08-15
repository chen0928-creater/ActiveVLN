#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set the explicit trainer GPU IDs (2,3)}"

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
PYTHON=${PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python}
MODEL_PATH=${MODEL_PATH:-/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn}
TRAIN_PARQUET=${TRAIN_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet}
VAL_PARQUET=${VAL_PARQUET:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet}
SERVER_URL=${SERVER_URL:-http://127.0.0.1:5001}
SEED=${SEED:-2026}
TRAIN_STEPS=${TRAIN_STEPS:-350}
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:-50}
SAVE_BEST_ONLY=${SAVE_BEST_ONLY:-true}
GRADIENT_MODE=${GRADIENT_MODE:-project}
GRADIENT_APPLY_AFTER_STEP=${GRADIENT_APPLY_AFTER_STEP:-6}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_causal_ract_cgr_sft350_seed${SEED}_official500_v2}
LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/causal_ract}
RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
RESUME_FROM_PATH=${RESUME_FROM_PATH:-}
TMPDIR=${TMPDIR:-/userdata/chenkq/tmp/causal_ract_${SEED}}

if [[ "${CUDA_VISIBLE_DEVICES}" != "2,3" ]]; then
  echo "Causal-RACT uses Habitat on physical 0,1 and trainers on 2,3; got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi
if [[ "${GRADIENT_MODE}" != "diagnostic" && "${GRADIENT_MODE}" != "project" ]]; then
  echo "GRADIENT_MODE must be diagnostic or project; got ${GRADIENT_MODE}" >&2
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing project interpreter: ${PYTHON}" >&2
  exit 1
fi
for path in "${MODEL_PATH}/config.json" "${TRAIN_PARQUET}" "${VAL_PARQUET}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 1
  fi
done

cd "${ROOT}"
source /userdata/chenkq/rae_vln/rae_env.sh
mkdir -p "${TMPDIR}" "${LOG_ROOT}"
export TMPDIR PYTHONUNBUFFERED=1
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost"

"${PYTHON}" -c 'import sys,urllib.request; urllib.request.urlopen(sys.argv[1] + "/health", timeout=5).read()' "${SERVER_URL%/}"
"${PYTHON}" tools/rbs/check_vlnce_server_coverage.py \
  --server-url "${SERVER_URL}" \
  --parquet "${TRAIN_PARQUET}" \
  --parquet "${VAL_PARQUET}"

ROOT_OWNED=$(find /userdata/chenkq/rae_vln -user root -print -quit)
if [[ -n "${ROOT_OWNED}" ]]; then
  echo "Root-owned file detected under the user project: ${ROOT_OWNED}" >&2
  exit 1
fi

RESUME_OVERRIDES=("trainer.resume_mode=disable")
if [[ -n "${RESUME_FROM_PATH}" ]]; then
  RESUME_FROM_PATH=$(readlink -f "${RESUME_FROM_PATH}")
  EXPECTED_ROOT=$(readlink -f "${RUN_DIR}/checkpoints")
  if [[ "$(dirname "${RESUME_FROM_PATH}")" != "${EXPECTED_ROOT}" ]]; then
    echo "Resume checkpoint must belong to this exact RACT run: ${EXPECTED_ROOT}" >&2
    exit 1
  fi
  for path in \
    "${RESUME_FROM_PATH}/actor/model_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/actor/optim_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/actor/extra_state_world_size_2_rank_0.pt" \
    "${RESUME_FROM_PATH}/data.pt" \
    "${RESUME_FROM_PATH}/causal_ract.pt"; do
    if [[ ! -f "${path}" ]]; then
      echo "Incomplete Causal-RACT resume state: ${path}" >&2
      exit 1
    fi
  done
  RESUME_OVERRIDES=(
    "trainer.resume_mode=resume_path"
    "trainer.resume_from_path=${RESUME_FROM_PATH}"
  )
  LOG_FILE=${RUN_DIR}/train_resume.log
else
  if [[ -e "${RUN_DIR}" ]]; then
    echo "Refusing to overwrite an existing run: ${RUN_DIR}" >&2
    exit 1
  fi
  mkdir -p "${RUN_DIR}"
  LOG_FILE=${RUN_DIR}/train.log
fi

# Freeze the exact implementation and inputs used by this run. The working
# tree intentionally contains ongoing research changes, so a commit hash by
# itself is not sufficient to reproduce the experiment.
REPRO_DIR=${RUN_DIR}/reproducibility
mkdir -p "${REPRO_DIR}/source"
date -u --iso-8601=seconds > "${REPRO_DIR}/started_at_utc.txt"
git rev-parse HEAD > "${REPRO_DIR}/git_commit.txt"
git status --short > "${REPRO_DIR}/git_status.txt"
git diff -- \
  verl/trainer/ppo/ray_trainer.py \
  verl/trainer/ppo/metric_utils.py \
  verl/workers/actor/dp_actor.py \
  verl/workers/agent/parallel_env_vlnce.py \
  vlnce_server/env.py \
  > "${REPRO_DIR}/selected_git_diff.patch"
for source in \
  CAUSAL_RACT_CGR_V2_RUN_SPEC.md \
  examples/vlnce/train_vlnce_official_2gpu_h800.yaml \
  scripts/run_activevln_causal_ract_grpo.sh \
  verl/trainer/ppo/causal_ract.py \
  verl/trainer/ppo/ray_trainer.py \
  verl/trainer/ppo/metric_utils.py \
  verl/workers/actor/dp_actor.py \
  verl/workers/agent/parallel_env_vlnce.py \
  vlnce_server/env.py; do
  mkdir -p "${REPRO_DIR}/source/$(dirname "${source}")"
  cp "${source}" "${REPRO_DIR}/source/${source}"
done
sha256sum \
  "${TRAIN_PARQUET}" \
  "${VAL_PARQUET}" \
  "${MODEL_PATH}/config.json" \
  > "${REPRO_DIR}/input_sha256.txt"
"${PYTHON}" --version > "${REPRO_DIR}/python_version.txt" 2>&1
"${PYTHON}" -m pip freeze > "${REPRO_DIR}/pip_freeze.txt"

nvidia-smi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
df -h /userdata
df -h /dev/shm
ulimit -n
echo "method=Causal-RACT-CGR-v2 (3 roots + 1 length-calibrated sibling; official retries)"
echo "trainer_gpus=${CUDA_VISIBLE_DEVICES}; Habitat must already be on physical GPUs 0,1"
echo "model=${MODEL_PATH}"
echo "train=${TRAIN_PARQUET}"
echo "official500=${VAL_PARQUET}"
echo "steps=${TRAIN_STEPS}; validation=${TEST_FREQ}; save_best_only=${SAVE_BEST_ONLY}"
echo "run_dir=${RUN_DIR}"
echo "log=${LOG_FILE}"

"${PYTHON}" -m verl.trainer.main_ppo \
  --config-path "${ROOT}/examples/vlnce" \
  --config-name train_vlnce_official_2gpu_h800.yaml \
  "data.train_files=[${TRAIN_PARQUET}]" \
  "data.val_files=[${VAL_PARQUET}]" \
  "data.seed=${SEED}" \
  "data.length_frontier.enable=false" \
  "algorithm.causal_ract.enable=true" \
  "algorithm.causal_ract.allow_bootstrap_on_missing_state=false" \
  "algorithm.pac_anchor.enable=false" \
  "actor_rollout_ref.model.path=${MODEL_PATH}" \
  "actor_rollout_ref.actor.pac_anchor_loss.enable=false" \
  "actor_rollout_ref.actor.ract_gradient_repair.enable=true" \
  "actor_rollout_ref.actor.ract_gradient_repair.mode=${GRADIENT_MODE}" \
  "actor_rollout_ref.actor.ract_gradient_repair.apply_after_step=${GRADIENT_APPLY_AFTER_STEP}" \
  "actor_rollout_ref.rollout.seed=${SEED}" \
  "actor_rollout_ref.rollout.n=4" \
  "actor_rollout_ref.rollout.agent.base_url=${SERVER_URL}" \
  "actor_rollout_ref.rollout.agent.causal_ract.enable=true" \
  "actor_rollout_ref.rollout.agent.causal_ract.seed=${SEED}" \
  "actor_rollout_ref.rollout.agent.causal_ract.num_independent_roots=3" \
  "actor_rollout_ref.rollout.agent.causal_ract.num_same_state_siblings=1" \
  "actor_rollout_ref.rollout.agent.causal_ract.reachable_fraction=0.5" \
  "actor_rollout_ref.rollout.agent.causal_ract.max_prebranch_turns=6" \
  "actor_rollout_ref.rollout.agent.enable_dynamic_sampling=true" \
  "actor_rollout_ref.rollout.agent.max_sample_attempts=2" \
  "actor_rollout_ref.rollout.agent.enable_fallback=false" \
  "actor_rollout_ref.rollout.agent.unmask_gt_actions=false" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.enable=false" \
  "actor_rollout_ref.rollout.agent.rbs.enable=false" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.enable=false" \
  "actor_rollout_ref.rollout.agent.reward.reward_type=weighted_success_ndtw" \
  "actor_rollout_ref.rollout.agent.reward.success_reward_base=15" \
  "actor_rollout_ref.rollout.agent.reward.ndtw_reward_base=0" \
  "trainer.n_gpus_per_node=2" \
  "trainer.total_training_steps=${TRAIN_STEPS}" \
  "trainer.run_until_step=${TRAIN_STEPS}" \
  "trainer.total_epochs=1" \
  "trainer.save_freq=${SAVE_FREQ}" \
  "trainer.test_freq=${TEST_FREQ}" \
  "trainer.save_best_only=${SAVE_BEST_ONLY}" \
  "trainer.max_actor_ckpt_to_keep=1" \
  "trainer.max_critic_ckpt_to_keep=1" \
  "trainer.best_metric_key=val/nav/sr" \
  "trainer.best_metric_mode=max" \
  "trainer.logger=['console']" \
  "trainer.project_name=activevln_causal_ract" \
  "trainer.experiment_name=${EXPERIMENT_NAME}" \
  "trainer.default_local_dir=${RUN_DIR}/checkpoints" \
  "${RESUME_OVERRIDES[@]}" 2>&1 | tee "${LOG_FILE}"
