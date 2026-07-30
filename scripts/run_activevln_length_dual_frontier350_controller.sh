#!/usr/bin/env bash
set -euo pipefail

export DUAL_FRONTIER_ENABLE=1
export SEED=${SEED:-2026}
export RUN_TAG=${RUN_TAG:-20260728_length_dual_v1}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_length_dual_frontier_sft_seed${SEED}_step350_official500_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_length_dual_frontier_grpo350}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_counterfactual_rbs350_controller.sh
