#!/usr/bin/env bash
set -euo pipefail

export FRONTIER_MODE=progressive_v3_1
export RUN_TAG=${RUN_TAG:-20260730_progressive_frontier_v3_1_completion_v1}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_progressive31_completion_step250_to300_seed2026_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_progressive31_completion}

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_local_completion_step250_to300.sh
