#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
TRAIN_PYTHON="${TRAIN_PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python}"
MODEL_PATH="${MODEL_PATH:-/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn}"
TRAIN_FILE="${TRAIN_FILE:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet}"
VAL_SOURCE="${VAL_SOURCE:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_tiny.parquet}"
VAL_ROWS="${VAL_ROWS:-80}"
EXPERIMENT_SEED="${EXPERIMENT_SEED:-2026}"
VAL_FILE="${VAL_FILE:-/userdata/chenkq/rae_vln/data/activevln_training/r2r_val_best_seed${EXPERIMENT_SEED}_${VAL_ROWS}.parquet}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/userdata/chenkq/rae_vln/outputs/activevln_recovery_runs}"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:5001}"

MODE="${MODE:-baseline}"
TRAIN_STEPS="${TRAIN_STEPS:-350}"
RUN_NAME="${RUN_NAME:-r2r_${MODE}_h800_seed${EXPERIMENT_SEED}_step${TRAIN_STEPS}}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
ROLLOUT_N="${ROLLOUT_N:-4}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
ACTOR_LR="${ACTOR_LR:-1.0e-6}"
SUCCESS_REWARD_BASE="${SUCCESS_REWARD_BASE:-15.0}"
NDTW_REWARD_BASE="${NDTW_REWARD_BASE:-0.0}"
MAX_SAMPLE_ATTEMPTS="${MAX_SAMPLE_ATTEMPTS:-2}"
VALIDATION_FREQ="${VALIDATION_FREQ:-50}"
ENABLE_DYNAMIC_SAMPLING="${ENABLE_DYNAMIC_SAMPLING:-true}"
ENABLE_FALLBACK="${ENABLE_FALLBACK:-false}"
PROB_FROM_SCRATH="${PROB_FROM_SCRATH:-0.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.0}"
RECOVERY_MAX_BRANCHES_PER_GROUP="${RECOVERY_MAX_BRANCHES_PER_GROUP:-2}"
RECOVERY_BRANCH_MAX_TURNS="${RECOVERY_BRANCH_MAX_TURNS:-5}"
RECOVERY_BRANCH_TEMPERATURE="${RECOVERY_BRANCH_TEMPERATURE:-0.7}"
RECOVERY_REGRET_SCALE="${RECOVERY_REGRET_SCALE:-0.5}"
RECOVERY_REGRET_NORMALIZATION_M="${RECOVERY_REGRET_NORMALIZATION_M:-2.0}"
RECOVERY_REGRET_MIN_IMPROVEMENT_M="${RECOVERY_REGRET_MIN_IMPROVEMENT_M:-0.5}"
RECOVERY_MAX_PREFIX_REGRESSION_M="${RECOVERY_MAX_PREFIX_REGRESSION_M:-1.0}"
RECOVERY_LOCAL_SCALE="${RECOVERY_LOCAL_SCALE:-0.5}"
SGCA_STATE_SOURCE="${SGCA_STATE_SOURCE:-oracle_label}"
SGCA_STATE_PROMPT_SOURCE="${SGCA_STATE_PROMPT_SOURCE:-none}"
SGCA_ORACLE_PROMPT_ENABLE="${SGCA_ORACLE_PROMPT_ENABLE:-0}"
SGCA_STATE_PROMPT_ENABLE="${SGCA_STATE_PROMPT_ENABLE:-false}"
SGCA_STATE_AUX_ENABLE="${SGCA_STATE_AUX_ENABLE:-false}"
SGCA_STATE_AUX_SCALE="${SGCA_STATE_AUX_SCALE:-0.2}"
SGCA_STATE_AUX_INVALID_PENALTY="${SGCA_STATE_AUX_INVALID_PENALTY:-0.05}"
SGCA_TARGET_LOOKAHEAD_M="${SGCA_TARGET_LOOKAHEAD_M:-1.5}"
SGCA_MIN_HARD_SCORE="${SGCA_MIN_HARD_SCORE:-1.0}"
SGCA_STAGNATION_EPSILON_M="${SGCA_STAGNATION_EPSILON_M:-0.25}"
SGCA_PREFERENCE_SCALE="${SGCA_PREFERENCE_SCALE:-0.5}"
SGCA_PREFERENCE_MIN_MARGIN="${SGCA_PREFERENCE_MIN_MARGIN:-0.1}"
SGCA_PREFERENCE_NEGATIVE_SCALE="${SGCA_PREFERENCE_NEGATIVE_SCALE:-0.5}"
SGCA_PAIR_RETENTION_ENABLE="${SGCA_PAIR_RETENTION_ENABLE:-true}"
SGCA_SUFFIX_CREDIT_ENABLE="${SGCA_SUFFIX_CREDIT_ENABLE:-false}"
SGCA_SUFFIX_CREDIT_DECAY="${SGCA_SUFFIX_CREDIT_DECAY:-0.9}"
SGCA_SUFFIX_CREDIT_NORMALIZE="${SGCA_SUFFIX_CREDIT_NORMALIZE:-true}"
SGCA_SUFFIX_CREDIT_MAX_TOKENS="${SGCA_SUFFIX_CREDIT_MAX_TOKENS:-256}"
SGCA_USE_CLAUSE_STATE="${SGCA_USE_CLAUSE_STATE:-false}"
SGCA_SUBGOAL_PROMPT_ENABLE="${SGCA_SUBGOAL_PROMPT_ENABLE:-false}"
SGCA_MAX_SUBGOALS="${SGCA_MAX_SUBGOALS:-8}"
SGCA_USE_STATE_CONSISTENCY="${SGCA_USE_STATE_CONSISTENCY:-false}"
SGCA_STATE_CONSISTENCY_SCALE="${SGCA_STATE_CONSISTENCY_SCALE:-0.05}"
SGCA_CLAUSE_MONO_SCALE="${SGCA_CLAUSE_MONO_SCALE:-0.05}"
SGCA_SEMANTIC_STAGNATION_WEIGHT="${SGCA_SEMANTIC_STAGNATION_WEIGHT:-0.0}"
SGCA_SEMANTIC_REGRESSION_WEIGHT="${SGCA_SEMANTIC_REGRESSION_WEIGHT:-0.0}"
SGCA_PREMATURE_STOP_CLAUSE_WEIGHT="${SGCA_PREMATURE_STOP_CLAUSE_WEIGHT:-0.0}"
SGCA_SEMANTIC_PROGRESS_WEIGHT="${SGCA_SEMANTIC_PROGRESS_WEIGHT:-0.0}"
ALGORITHM_ADV_ESTIMATOR="${ALGORITHM_ADV_ESTIMATOR:-grpo}"
STATE_ACTION_IL_ENABLE="${STATE_ACTION_IL_ENABLE:-false}"
STATE_ACTION_IL_TOKEN_REWARD="${STATE_ACTION_IL_TOKEN_REWARD:-0.0}"
STATE_ACTION_IL_INCLUDE_ENV_REWARD="${STATE_ACTION_IL_INCLUDE_ENV_REWARD:-false}"
STATE_ACTION_IL_BC_ENABLE="${STATE_ACTION_IL_BC_ENABLE:-false}"
STATE_ACTION_IL_BC_WEIGHT="${STATE_ACTION_IL_BC_WEIGHT:-1.0}"
STATE_ACTION_IL_DISABLE_POLICY_LOSS="${STATE_ACTION_IL_DISABLE_POLICY_LOSS:-true}"
STATE_ACTION_FREE_RUN_EVAL_ENABLE="${STATE_ACTION_FREE_RUN_EVAL_ENABLE:-false}"
STATE_ACTION_FREE_RUN_EVAL_INTERVAL="${STATE_ACTION_FREE_RUN_EVAL_INTERVAL:-8}"
STATE_ACTION_FREE_RUN_EVAL_MAX_ITEMS="${STATE_ACTION_FREE_RUN_EVAL_MAX_ITEMS:-2}"
MIN_FREE_GB="${MIN_FREE_GB:-80}"
COMPLETE_MARKER="$OUTPUT_ROOT/$RUN_NAME/TRAINING_COMPLETE"
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"
AUTO_ARCHIVE_INTERRUPTED="${AUTO_ARCHIVE_INTERRUPTED:-1}"

case "$MODE" in
  state_sft|state_il|state_action_il)
    ENABLE_RECOVERY=false
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=legacy
    SGCA_STATE_SOURCE=none
    ENABLE_SGCA_STATE_PROMPT=true
    SGCA_STATE_PROMPT_SOURCE=predicted
    SGCA_STATE_AUX_ENABLE=false
    SGCA_PAIR_RETENTION_ENABLE=false
    SGCA_SUFFIX_CREDIT_ENABLE=false
    STATE_ACTION_IL_ENABLE=true
    STATE_ACTION_IL_BC_ENABLE=true
    STATE_ACTION_IL_DISABLE_POLICY_LOSS=true
    ALGORITHM_ADV_ESTIMATOR=reinforce_plus_plus
    ROLLOUT_N=1
    MAX_SAMPLE_ATTEMPTS=1
    ENABLE_DYNAMIC_SAMPLING=false
    ENABLE_FALLBACK=false
    PROB_FROM_SCRATH=1.0
    WARMUP_RATIO=0.0
    ;;
  state_sft_clause|state_clause_sft|clause_state_sft)
    ENABLE_RECOVERY=false
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=legacy
    SGCA_STATE_SOURCE=none
    ENABLE_SGCA_STATE_PROMPT=true
    SGCA_STATE_PROMPT_SOURCE=predicted
    SGCA_STATE_AUX_ENABLE=false
    SGCA_PAIR_RETENTION_ENABLE=false
    SGCA_SUFFIX_CREDIT_ENABLE=false
    SGCA_USE_CLAUSE_STATE=true
    SGCA_SUBGOAL_PROMPT_ENABLE=true
    STATE_ACTION_IL_ENABLE=true
    STATE_ACTION_IL_BC_ENABLE=true
    STATE_ACTION_IL_DISABLE_POLICY_LOSS=true
    STATE_ACTION_FREE_RUN_EVAL_ENABLE=true
    ALGORITHM_ADV_ESTIMATOR=reinforce_plus_plus
    ROLLOUT_N=1
    MAX_SAMPLE_ATTEMPTS=1
    ENABLE_DYNAMIC_SAMPLING=false
    ENABLE_FALLBACK=false
    PROB_FROM_SCRATH=1.0
    WARMUP_RATIO=0.0
    ;;
  baseline)
    ENABLE_RECOVERY=false
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=legacy
    ENABLE_SGCA_STATE_PROMPT=false
    SGCA_STATE_SOURCE=none
    SGCA_STATE_PROMPT_SOURCE=none
    SGCA_PAIR_RETENTION_ENABLE=false
    SGCA_STATE_AUX_ENABLE=false
    SGCA_SUFFIX_CREDIT_ENABLE=false
    ;;
  sgca|sgca_grpo|v2)
    ENABLE_RECOVERY=true
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=sgca
    case "$SGCA_STATE_SOURCE" in
      oracle_label) ;;
      none)
        echo "SGCA_STATE_SOURCE=none cannot drive SGCA hard-state scoring. Use MODE=baseline for no-state baseline." >&2
        exit 2
        ;;
      *)
        echo "Unknown SGCA_STATE_SOURCE=$SGCA_STATE_SOURCE; expected oracle_label, predicted, or none." >&2
        exit 2
        ;;
    esac
    if [[ "$SGCA_ORACLE_PROMPT_ENABLE" == "1" ]]; then
      ENABLE_SGCA_STATE_PROMPT=true
      SGCA_STATE_PROMPT_SOURCE=oracle_label
      echo "WARNING: oracle navigation state will be injected into the action prompt."
      echo "Treat this run as an upper-bound diagnostic, not as the official main result."
    else
      ENABLE_SGCA_STATE_PROMPT=false
      SGCA_STATE_PROMPT_SOURCE=none
    fi
    SGCA_STATE_AUX_ENABLE=false
    SGCA_SUFFIX_CREDIT_ENABLE=false
    ;;
  v3_state|v3_state_action|v3b)
    ENABLE_RECOVERY=false
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=legacy
    SGCA_STATE_SOURCE=none
    ENABLE_SGCA_STATE_PROMPT=true
    SGCA_STATE_PROMPT_SOURCE=predicted
    SGCA_STATE_AUX_ENABLE=true
    SGCA_PAIR_RETENTION_ENABLE=false
    SGCA_SUFFIX_CREDIT_ENABLE=false
    ;;
  v3_clause_state_action|v3_1_state_action|clause_state_action)
    ENABLE_RECOVERY=false
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=legacy
    SGCA_STATE_SOURCE=none
    ENABLE_SGCA_STATE_PROMPT=true
    SGCA_STATE_PROMPT_SOURCE=predicted
    SGCA_STATE_AUX_ENABLE=true
    SGCA_PAIR_RETENTION_ENABLE=false
    SGCA_SUFFIX_CREDIT_ENABLE=false
    SGCA_USE_CLAUSE_STATE=true
    SGCA_SUBGOAL_PROMPT_ENABLE=true
    SGCA_USE_STATE_CONSISTENCY=true
    ;;
  v3_suffix|v3_suffix_only)
    ENABLE_RECOVERY=true
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=sgca
    SGCA_STATE_SOURCE=oracle_label
    ENABLE_SGCA_STATE_PROMPT=false
    SGCA_STATE_PROMPT_SOURCE=none
    SGCA_STATE_AUX_ENABLE=false
    SGCA_PAIR_RETENTION_ENABLE=true
    SGCA_SUFFIX_CREDIT_ENABLE=true
    ;;
  v3|v3_full|sgca_v3)
    ENABLE_RECOVERY=true
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=sgca
    SGCA_STATE_SOURCE=oracle_label
    ENABLE_SGCA_STATE_PROMPT=true
    SGCA_STATE_PROMPT_SOURCE=predicted
    SGCA_STATE_AUX_ENABLE=true
    SGCA_PAIR_RETENTION_ENABLE=true
    SGCA_SUFFIX_CREDIT_ENABLE=true
    ;;
  v3_clause_full|v3_1_full|clause_full)
    ENABLE_RECOVERY=true
    ENABLE_LOCAL_BONUS=false
    ENABLE_REGRET_BONUS=false
    RECOVERY_STRATEGY=sgca
    SGCA_STATE_SOURCE=oracle_label
    ENABLE_SGCA_STATE_PROMPT=true
    SGCA_STATE_PROMPT_SOURCE=predicted
    SGCA_STATE_AUX_ENABLE=true
    SGCA_PAIR_RETENTION_ENABLE=true
    SGCA_SUFFIX_CREDIT_ENABLE=true
    SGCA_USE_CLAUSE_STATE=true
    SGCA_SUBGOAL_PROMPT_ENABLE=true
    SGCA_USE_STATE_CONSISTENCY=true
    SGCA_SEMANTIC_STAGNATION_WEIGHT=0.2
    SGCA_SEMANTIC_REGRESSION_WEIGHT=0.3
    SGCA_PREMATURE_STOP_CLAUSE_WEIGHT=0.3
    SGCA_SEMANTIC_PROGRESS_WEIGHT=0.2
    ;;
  *)
    echo "MODE must be one of: state_sft/state_action_il, state_sft_clause, baseline, sgca/v2, v3_state_action, v3_clause_state_action, v3_suffix, v3_full, v3_clause_full." >&2
    exit 1
    ;;
esac

for value_name in TRAIN_STEPS TRAIN_BATCH_SIZE ROLLOUT_N PPO_MINI_BATCH_SIZE \
  MAX_SAMPLE_ATTEMPTS VALIDATION_FREQ VAL_ROWS RECOVERY_MAX_BRANCHES_PER_GROUP \
  RECOVERY_BRANCH_MAX_TURNS; do
  value="${!value_name}"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$value_name must be a positive integer; got: $value" >&2
    exit 1
  fi
done
if (( VALIDATION_FREQ > TRAIN_STEPS )); then
  echo "VALIDATION_FREQ must not exceed TRAIN_STEPS." >&2
  exit 1
fi
if (( TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE )); then
  echo "TRAIN_BATCH_SIZE must be >= PPO_MINI_BATCH_SIZE." >&2
  echo "Official R2R uses 8 for both values." >&2
  exit 1
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES to exactly two authorized training GPU IDs." >&2
  echo "Example: CUDA_VISIBLE_DEVICES=4,5 MODE=$MODE bash $0" >&2
  exit 1
fi
IFS=',' read -r -a gpu_ids <<<"$CUDA_VISIBLE_DEVICES"
if (( ${#gpu_ids[@]} != 2 )); then
  echo "Training requires exactly two explicit GPU IDs." >&2
  exit 1
fi

cd "$ROOT"
if [[ -f "$COMPLETE_MARKER" ]]; then
  echo "Training already completed for $RUN_NAME: $COMPLETE_MARKER"
  exit 0
fi
if [[ -e "$RUN_DIR" && ! -f "$COMPLETE_MARKER" ]]; then
  if [[ "$AUTO_ARCHIVE_INTERRUPTED" != "1" ]]; then
    echo "Run directory exists but is not marked complete: $RUN_DIR" >&2
    echo "Set AUTO_ARCHIVE_INTERRUPTED=1 to archive it automatically, or use a new RUN_NAME." >&2
    exit 1
  fi
  archive_root="$OUTPUT_ROOT/_interrupted_runs"
  archive_dir="$archive_root/${RUN_NAME}_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$archive_root"
  if [[ -e "$archive_dir" ]]; then
    archive_dir="${archive_dir}_$$"
  fi
  echo "Archiving interrupted run directory: $RUN_DIR -> $archive_dir"
  mv "$RUN_DIR" "$archive_dir"
fi
for path in \
  "$TRAIN_PYTHON" \
  "$MODEL_PATH/config.json" \
  "$TRAIN_FILE" \
  "$VAL_SOURCE"; do
  if [[ ! -e "$path" ]]; then
    echo "Required path is missing: $path" >&2
    exit 1
  fi
done
root_owned="$(find /userdata/chenkq/rae_vln -user root -print -quit)"
if [[ -n "$root_owned" ]]; then
  echo "Root-owned file detected; stop and inspect before running: $root_owned" >&2
  exit 1
fi

nvidia-smi
df -h /userdata
df -h /dev/shm

free_gb="$(df -Pk /userdata | awk 'NR==2 {print int($4 / 1024 / 1024)}')"
if (( free_gb < MIN_FREE_GB )); then
  echo "Only ${free_gb}GB free on /userdata; require ${MIN_FREE_GB}GB." >&2
  exit 1
fi
if pgrep -u "$(id -u)" -af '[v]erl.trainer.main_ppo' >/dev/null; then
  echo "Another trainer owned by this user is already running:" >&2
  pgrep -u "$(id -u)" -af '[v]erl.trainer.main_ppo' >&2
  exit 1
fi
if ! curl --noproxy '*' -fsS --max-time 5 "$SERVER_URL/health" >/dev/null; then
  echo "Habitat server is not healthy at $SERVER_URL" >&2
  exit 1
fi
curl --noproxy '*' -fsS --max-time 30 \
  -H 'Content-Type: application/json' \
  -X POST "$SERVER_URL/batch/close" \
  -d '{"env_ids": null}' >/dev/null || true

EXPECTED_ENV_SLOTS=$(( TRAIN_BATCH_SIZE * ROLLOUT_N ))
export SERVER_URL EXPECTED_ENV_SLOTS
"$TRAIN_PYTHON" - <<'PY'
import json
import os
import sys
import urllib.request

server_url = os.environ["SERVER_URL"].rstrip("/")
expected = int(os.environ["EXPECTED_ENV_SLOTS"])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(f"{server_url}/capacity", timeout=10) as response:
    payload = json.load(response)
capacity = payload.get("capacity", {})
r2r = capacity.get("r2r", {})
total = int(r2r.get("total", 0))
free = int(r2r.get("free", 0))
if total < expected or free < expected:
    print(
        f"Habitat server capacity is insufficient: expected free/total >= {expected}, "
        f"got free={free}, total={total}. Restart server with SERVER_GPU_PLAN=16,16 "
        "for official TRAIN_BATCH_SIZE=8 and ROLLOUT_N=4.",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"Habitat server capacity check: free={free}, total={total}, expected={expected}")
PY

if [[ ! -f "$VAL_FILE" ]]; then
  "$TRAIN_PYTHON" scripts/make_fixed_parquet_subset.py \
    --source "$VAL_SOURCE" \
    --destination "$VAL_FILE" \
    --rows "$VAL_ROWS" \
    --seed "$EXPERIMENT_SEED"
fi

mkdir -p \
  "$OUTPUT_ROOT/$RUN_NAME" \
  /userdata/chenkq/rae_vln/logs \
  /userdata/chenkq/rae_vln/cache/ray \
  /userdata/chenkq/rae_vln/cache/torch

export PYTHONPATH="$ROOT:$ROOT/vlnce_server:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/userdata/chenkq/rae_vln/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TORCH_HOME="${TORCH_HOME:-/userdata/chenkq/rae_vln/cache/torch}"
export RAY_TMPDIR="${RAY_TMPDIR:-/userdata/chenkq/ray/t}"
export RAY_DISABLE_DOCKER_CPU_WARNING=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export TOKENIZERS_PARALLELISM=false
export NCCL_CUMEM_ENABLE=0
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED="$EXPERIMENT_SEED"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"

"$TRAIN_PYTHON" - <<'PY'
import ray
import tensordict
import torch
import vllm
import verl
from verl.third_party.vllm import LLM, get_version, parallel_state

assert torch.cuda.device_count() == 2, torch.cuda.device_count()
assert get_version("vllm") == vllm.__version__
assert LLM is not None
assert parallel_state is not None
print("H800 two-GPU training dependency check: ok")
PY

echo "Starting $MODE as $RUN_NAME"
echo "Best checkpoint metric: val/nav/sr; tie-break: lower distance-to-goal"
echo "Training validation file: $VAL_FILE (screening proxy, not official val_unseen)"
echo "SGCA state label source: $SGCA_STATE_SOURCE"
echo "SGCA action-prompt state source: $SGCA_STATE_PROMPT_SOURCE (enable=$ENABLE_SGCA_STATE_PROMPT)"
echo "SGCA predicted-state auxiliary reward: $SGCA_STATE_AUX_ENABLE scale=$SGCA_STATE_AUX_SCALE invalid_penalty=$SGCA_STATE_AUX_INVALID_PENALTY"
echo "Clause-State SGCA: use_clause=$SGCA_USE_CLAUSE_STATE subgoals=$SGCA_SUBGOAL_PROMPT_ENABLE max_subgoals=$SGCA_MAX_SUBGOALS"
echo "State-action consistency: $SGCA_USE_STATE_CONSISTENCY scale=$SGCA_STATE_CONSISTENCY_SCALE clause_mono=$SGCA_CLAUSE_MONO_SCALE"
echo "Semantic SGCA weights: stagnation=$SGCA_SEMANTIC_STAGNATION_WEIGHT regression=$SGCA_SEMANTIC_REGRESSION_WEIGHT premature_stop=$SGCA_PREMATURE_STOP_CLAUSE_WEIGHT semantic_progress=$SGCA_SEMANTIC_PROGRESS_WEIGHT"
echo "SGCA pair-retention: $SGCA_PAIR_RETENTION_ENABLE"
echo "SGCA suffix-level credit: $SGCA_SUFFIX_CREDIT_ENABLE decay=$SGCA_SUFFIX_CREDIT_DECAY max_tokens=$SGCA_SUFFIX_CREDIT_MAX_TOKENS"
echo "State-action IL: $STATE_ACTION_IL_ENABLE bc=$STATE_ACTION_IL_BC_ENABLE weight=$STATE_ACTION_IL_BC_WEIGHT disable_policy=$STATE_ACTION_IL_DISABLE_POLICY_LOSS free_run_eval=$STATE_ACTION_FREE_RUN_EVAL_ENABLE"
echo "Use examples/vlnce/run_r2r_h800_fixed400_three.sh for official fixed val_unseen comparison."
echo "Only one model-only best checkpoint will be retained."

nice -n "${ACTIVEVLN_NICE:-5}" "$TRAIN_PYTHON" -m verl.trainer.main_ppo \
  --config-path "$ROOT/examples/vlnce" \
  --config-name train_vlnce_2gpu_h800_sgca.yaml \
  "data.train_files=[$TRAIN_FILE]" \
  "data.val_files=[$VAL_FILE]" \
  "data.train_batch_size=$TRAIN_BATCH_SIZE" \
  "data.seed=$EXPERIMENT_SEED" \
  "algorithm.adv_estimator=$ALGORITHM_ADV_ESTIMATOR" \
  "actor_rollout_ref.model.path=$MODEL_PATH" \
  "actor_rollout_ref.actor.optim.lr=$ACTOR_LR" \
  "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE" \
  "actor_rollout_ref.actor.state_action_il_loss.enable=$STATE_ACTION_IL_BC_ENABLE" \
  "actor_rollout_ref.actor.state_action_il_loss.weight=$STATE_ACTION_IL_BC_WEIGHT" \
  "actor_rollout_ref.actor.state_action_il_loss.disable_policy_loss=$STATE_ACTION_IL_DISABLE_POLICY_LOSS" \
  "actor_rollout_ref.rollout.seed=$EXPERIMENT_SEED" \
  "actor_rollout_ref.rollout.n=$ROLLOUT_N" \
  "actor_rollout_ref.rollout.agent.base_url=$SERVER_URL" \
  "actor_rollout_ref.rollout.agent.enable_dynamic_sampling=$ENABLE_DYNAMIC_SAMPLING" \
  "actor_rollout_ref.rollout.agent.enable_fallback=$ENABLE_FALLBACK" \
  "actor_rollout_ref.rollout.agent.prob_from_scrath=$PROB_FROM_SCRATH" \
  "actor_rollout_ref.rollout.agent.warmup_ratio=$WARMUP_RATIO" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.enable=$STATE_ACTION_IL_ENABLE" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.token_reward=$STATE_ACTION_IL_TOKEN_REWARD" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.include_env_reward=$STATE_ACTION_IL_INCLUDE_ENV_REWARD" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.free_run_eval.enable=$STATE_ACTION_FREE_RUN_EVAL_ENABLE" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.free_run_eval.interval=$STATE_ACTION_FREE_RUN_EVAL_INTERVAL" \
  "actor_rollout_ref.rollout.agent.state_action_imitation.free_run_eval.max_items_per_turn=$STATE_ACTION_FREE_RUN_EVAL_MAX_ITEMS" \
  "actor_rollout_ref.rollout.agent.reward.reward_type=weighted_success_ndtw" \
  "actor_rollout_ref.rollout.agent.reward.success_reward_base=$SUCCESS_REWARD_BASE" \
  "actor_rollout_ref.rollout.agent.reward.ndtw_reward_base=$NDTW_REWARD_BASE" \
  "actor_rollout_ref.rollout.agent.max_sample_attempts=$MAX_SAMPLE_ATTEMPTS" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.enable=$ENABLE_RECOVERY" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.strategy=$RECOVERY_STRATEGY" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.max_branches_per_group=$RECOVERY_MAX_BRANCHES_PER_GROUP" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.branch_max_turns=$RECOVERY_BRANCH_MAX_TURNS" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.branch_temperature=$RECOVERY_BRANCH_TEMPERATURE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.sgca_min_hard_score=$SGCA_MIN_HARD_SCORE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.sgca_stagnation_epsilon_m=$SGCA_STAGNATION_EPSILON_M" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.sgca_semantic_stagnation_weight=$SGCA_SEMANTIC_STAGNATION_WEIGHT" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.sgca_semantic_regression_weight=$SGCA_SEMANTIC_REGRESSION_WEIGHT" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.sgca_premature_stop_clause_weight=$SGCA_PREMATURE_STOP_CLAUSE_WEIGHT" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.scale=$SGCA_PREFERENCE_SCALE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.min_margin=$SGCA_PREFERENCE_MIN_MARGIN" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.negative_scale=$SGCA_PREFERENCE_NEGATIVE_SCALE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.semantic_progress_weight=$SGCA_SEMANTIC_PROGRESS_WEIGHT" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.pair_retention.enable=$SGCA_PAIR_RETENTION_ENABLE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.local_bonus.enable=$ENABLE_LOCAL_BONUS" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.local_bonus.scale=$RECOVERY_LOCAL_SCALE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.regret_reduction_bonus.enable=$ENABLE_REGRET_BONUS" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.regret_reduction_bonus.scale=$RECOVERY_REGRET_SCALE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.regret_reduction_bonus.normalization_m=$RECOVERY_REGRET_NORMALIZATION_M" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.regret_reduction_bonus.min_improvement_m=$RECOVERY_REGRET_MIN_IMPROVEMENT_M" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.regret_reduction_bonus.max_prefix_regression_m=$RECOVERY_MAX_PREFIX_REGRESSION_M" \
  "actor_rollout_ref.rollout.agent.sgca.state_source=$SGCA_STATE_SOURCE" \
  "actor_rollout_ref.rollout.agent.sgca.use_clause_state=$SGCA_USE_CLAUSE_STATE" \
  "actor_rollout_ref.rollout.agent.sgca.subgoal_prompt.enable=$SGCA_SUBGOAL_PROMPT_ENABLE" \
  "actor_rollout_ref.rollout.agent.sgca.subgoal_prompt.max_subgoals=$SGCA_MAX_SUBGOALS" \
  "actor_rollout_ref.rollout.agent.sgca.state_prompt.enable=$ENABLE_SGCA_STATE_PROMPT" \
  "actor_rollout_ref.rollout.agent.sgca.state_prompt.source=$SGCA_STATE_PROMPT_SOURCE" \
  "actor_rollout_ref.rollout.agent.sgca.state_auxiliary.enable=$SGCA_STATE_AUX_ENABLE" \
  "actor_rollout_ref.rollout.agent.sgca.state_auxiliary.scale=$SGCA_STATE_AUX_SCALE" \
  "actor_rollout_ref.rollout.agent.sgca.state_auxiliary.invalid_penalty=$SGCA_STATE_AUX_INVALID_PENALTY" \
  "actor_rollout_ref.rollout.agent.sgca.state_consistency.enable=$SGCA_USE_STATE_CONSISTENCY" \
  "actor_rollout_ref.rollout.agent.sgca.state_consistency.scale=$SGCA_STATE_CONSISTENCY_SCALE" \
  "actor_rollout_ref.rollout.agent.sgca.state_consistency.clause_mono_scale=$SGCA_CLAUSE_MONO_SCALE" \
  "actor_rollout_ref.rollout.agent.sgca.target_lookahead_m=$SGCA_TARGET_LOOKAHEAD_M" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.suffix_credit.enable=$SGCA_SUFFIX_CREDIT_ENABLE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.suffix_credit.decay=$SGCA_SUFFIX_CREDIT_DECAY" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.suffix_credit.normalize=$SGCA_SUFFIX_CREDIT_NORMALIZE" \
  "actor_rollout_ref.rollout.agent.recovery_sampling.counterfactual_preference.suffix_credit.max_tokens=$SGCA_SUFFIX_CREDIT_MAX_TOKENS" \
  "trainer.project_name=SGCA-GRPO" \
  "trainer.experiment_name=$RUN_NAME" \
  "trainer.total_training_steps=$TRAIN_STEPS" \
  "trainer.test_freq=$VALIDATION_FREQ" \
  "trainer.default_local_dir=$OUTPUT_ROOT/$RUN_NAME/checkpoints"

touch "$COMPLETE_MARKER"
echo "Training completed: $COMPLETE_MARKER"
