#!/usr/bin/env bash
set -euo pipefail

# Reproduce the historically strongest early-training data path, then guard its
# directed Frontier/AMR gradient against the contemporaneous uniform/coverage
# gradient. No reward, PPO, optimizer, rollout budget, or evaluator setting is
# changed relative to Length Dual-Frontier v1.
export DUAL_FRONTIER_ENABLE=1
export LENGTH_FRONTIER_MODE=global_v1
export DUAL_STATE_COMPLETION_ENABLE=0

export FRONTIER_GRADIENT_GUARD_ENABLE=1
export FRONTIER_GRADIENT_GUARD_MODE=project
# Steps 1--20 remain update-identical to the historical warmup. Gradient
# diagnosis/projection begins together with the outer Frontier at step 21.
export FRONTIER_GRADIENT_GUARD_START_STEP=21
export FRONTIER_GRADIENT_GUARD_APPLY_AFTER_STEP=21
export FRONTIER_GRADIENT_GUARD_MAX_CORRECTION_RATIO=1.0

export SEED=${SEED:-2026}
export RUN_TAG=${RUN_TAG:-20260815_length_dual_frontier_gradient_guard_v1}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_length_dual_frontier_gradient_sft_seed${SEED}_step350_official500_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_gradient350}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}
export FULL_TRAINING_STEPS=350
export CONTROLLER_FINAL_STEP=350
export EVAL_CHUNKS=${EVAL_CHUNKS:-16}
export EVAL_MAX_ATTEMPTS=${EVAL_MAX_ATTEMPTS:-3}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
