#!/usr/bin/env bash
set -euo pipefail

ROOT=/userdata/chenkq/rae_vln/code/VLN/ActiveVLN
cd "${ROOT}"
: "${CUDA_VISIBLE_DEVICES:?Explicitly authorize GPUs 0,1,2,3}"
[[ "${CUDA_VISIBLE_DEVICES}" == "0,1,2,3" ]] || { echo "RCR run is authorized only on 0,1,2,3" >&2; exit 2; }

# Keep V15's 0/1/2 marginal allocation (not V16 residual UCB leases).
export DUAL_FRONTIER_ENABLE=1 LENGTH_FRONTIER_MODE=moving_anchor_v6
export MOVING_MARGINAL_GATE=1 MOVING_RESIDUAL_FLOW_GATE=0 MOVING_OPTIMISTIC_LEASE=0
export MOVING_TASK_PRIMARY_SIGNAL=0 MOVING_STRUCTURAL_SIGNAL=0 MOVING_CHALLENGER_GATE=0
export DUAL_STATE_COMPLETION_ENABLE=0 RBS_TRAINING_ENABLE=1
export CONSTRAINED_MIN_GROUPS=8 CONSTRAINED_MIN_MIXED_GROUPS=2
export LENGTH_FRONTIER_WARMUP_STEPS_OVERRIDE=20 PROGRESSIVE_COOLDOWN_STEPS=10
export PROGRESSIVE_PROBE_RATIO=0.75 PROGRESSIVE_PROBE_PROBABILITY=0.70

export RESIDUAL_CREDIT_ENABLE=1 RESIDUAL_CREDIT_MODE=residual RESIDUAL_CREDIT_SHRINKAGE=true
export RISK_SET_FLOW_ENABLE=0 STRUCTURAL_INDEPENDENT_TERMINAL_EDGES=1
export STRUCTURAL_MILESTONE_ENABLE=0 STRUCTURAL_ADAPTIVE_PHASE_ENABLE=0 STRUCTURAL_LIFECYCLE_ENABLE=0
export STRUCTURAL_DOWNSTREAM_CONSISTENCY_ENABLE=0 STRUCTURAL_TERMINAL_BRIDGE_ENABLE=0
export STRUCTURAL_GRADIENT_GUARD_ENABLE=0 FRONTIER_GRADIENT_GUARD_ENABLE=0
# Old V15 PAC was diagnostic only. Do not pay for its unused anchor forward.
export PAC_ANCHOR_ENABLE=0
export ACTOR_ENABLE_ACTIVATION_OFFLOAD=1 ROLLOUT_GPU_MEMORY_UTILIZATION=0.40

export SEED=2026
export MODEL_PATH=/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn
export TRAIN_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet
export VAL_PARQUET=/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_stratified613_seed5552.parquet
export EVAL_EPISODES=613 EVAL_CHUNKS=16 EVAL_MAX_ATTEMPTS=3
export FULL_TRAINING_STEPS=350 CONTROLLER_FINAL_STEP=350 SAVE_FREQ=50
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-3}
export MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-3}
export TRAIN_SERVER_GPUS=0,1 TRAINER_GPUS=2,3 EXPECTED_TRAINER_GPUS=2,3
export EVAL_HABITAT_GPUS=0,1 EVAL_VLLM_GPUS=2,3
export RUN_TAG=${RUN_TAG:-20260906_rcr_v1}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_residual_credit_sft_seed2026_step350_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_residual_credit}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

if [[ "${RCR_PRINT_CONFIG_ONLY:-0}" == "1" ]]; then
  declare -p MODEL_PATH TRAIN_PARQUET VAL_PARQUET RUN_DIR C_RBS_EVAL_ROOT \
    RESIDUAL_CREDIT_MODE FULL_TRAINING_STEPS SAVE_FREQ TRAIN_SERVER_GPUS TRAINER_GPUS
  exit 0
fi
exec 9>/userdata/chenkq/rae_vln/logs/activevln_rcr_gpu0123.lock
flock -n 9 || { echo "An RCR controller already owns this launch lock" >&2; exit 1; }
nvidia-smi
# Check all authorized devices. Do not infer ownership from nvidia-smi's
# sometimes-empty processes table, and never evict an existing process.
while IFS=',' read -r gpu memory; do
  gpu=${gpu// /}; memory=${memory// /}
  if [[ "${gpu}" =~ ^[0123]$ ]] && (( memory > 512 )); then
    echo "GPU ${gpu} is occupied (${memory} MiB); not starting or stopping anyone." >&2
    exit 1
  fi
done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
if [[ -n "$(nvidia-smi -i 0,1,2,3 --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
  echo "Authorized GPUs have compute processes; leaving them untouched." >&2
  exit 1
fi
SOURCE_SNAPSHOT_DIR=${SOURCE_SNAPSHOT_DIR:-${RUN_DIR}/source_snapshot}
mkdir -p "${SOURCE_SNAPSHOT_DIR}"
git rev-parse HEAD > "${SOURCE_SNAPSHOT_DIR}/git_commit.txt"
git diff -- verl/trainer/ppo/ray_trainer.py examples/vlnce/train_vlnce_official_2gpu_h800.yaml \
  scripts/run_activevln_counterfactual_rbs_grpo.sh scripts/run_activevln_counterfactual_rbs350_controller.sh \
  > "${SOURCE_SNAPSHOT_DIR}/tracked_diff.patch"
for source in verl/trainer/ppo/residual_credit.py tests/trainer/test_residual_credit.py \
  verl/trainer/ppo/residual_credit_history.py tests/trainer/test_residual_credit_history.py \
  scripts/run_activevln_residual_credit_history_350_controller.sh \
  scripts/resume_activevln_rcr_history_50_to350_continuous.sh \
  scripts/resume_activevln_rcr_history_step50_staged_bridge.sh \
  RESIDUAL_CREDIT_HISTORY_CAP_SPEC.md \
  tools/rbs/validate_residual_credit_smoke.py scripts/run_activevln_residual_credit_350_controller.sh \
  scripts/run_activevln_counterfactual_rbs_grpo.sh scripts/run_activevln_counterfactual_rbs350_controller.sh \
  examples/vlnce/train_vlnce_official_2gpu_h800.yaml verl/trainer/ppo/ray_trainer.py \
  verl/trainer/ppo/risk_set_flow.py tools/rbs/length_frontier.py \
  verl/workers/agent/parallel_env_vlnce.py verl/workers/actor/dp_actor.py \
  vlnce_server/env.py vlnce_server/utils/structural_milestones.py \
  RESIDUAL_CREDIT_REDISTRIBUTION_RUN_SPEC.md; do
  cp -- "${source}" "${SOURCE_SNAPSHOT_DIR}/$(basename "${source}")"
done
sha256sum "${TRAIN_PARQUET}" "${VAL_PARQUET}" \
  /userdata/chenkq/rae_vln/data/datasets/R2R_VLNCE_v1-3_preprocessed/train/train_gt.json.gz \
  > "${SOURCE_SNAPSHOT_DIR}/data_hashes.txt"
exec bash scripts/run_activevln_counterfactual_rbs350_controller.sh
