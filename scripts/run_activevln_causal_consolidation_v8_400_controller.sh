#!/usr/bin/env bash
set -euo pipefail

# Matched continuation from the protected V6.1 step350 state. Acquisition,
# optimizer, scheduler, RNG, rollout budget, reward, and official613 protocol
# stay unchanged; only causal admission and consolidation safety differ.
export PAC_ROUTE_CRITICAL_CHUNKS=2
export PAC_ROUTE_SENTINEL_PERIOD=5
export PAC_ROUTE_RETENTION_COOLDOWN=5
export PAC_ROUTE_RETENTION_RISK_THRESHOLD=0.0
export PAC_ROUTE_CAUSAL_MIN_SIBLING_VOTES=2
export PAC_ROUTE_ONLINE_CAPACITY=24
export PAC_ROUTE_GRADIENT_MODE=project
export PAC_ROUTE_GRADIENT_APPLY_AFTER_STEP=351
export PAC_ROUTE_CVAR_FRACTION=0.50
export PAC_ROUTE_CLOSED_LOOP_MAX_GAIN_NATS=0.10
export PAC_ROUTE_MAX_CORRECTION_RATIO=1.0
export PAC_ROUTE_MAX_DUAL_UPDATE_RATIO=0.10
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.40
export ROUTE_BOTTLENECK_VARIANT=causal_consolidation_v8_auto

export RUN_TAG=${RUN_TAG:-20260820_causal_consolidation_v8_from350}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-activevln_causal_consolidation_v8_from350_seed2026_step400_official613_${RUN_TAG}}
export LOG_ROOT=${LOG_ROOT:-/userdata/chenkq/rae_vln/logs/activevln_causal_consolidation_v8}
export RUN_DIR=${RUN_DIR:-${LOG_ROOT}/${EXPERIMENT_NAME}}
export C_RBS_EVAL_ROOT=${C_RBS_EVAL_ROOT:-/userdata/chenkq/rae_vln/eval_results/${EXPERIMENT_NAME}}

exec bash scripts/run_activevln_route_bottleneck_v7_400_controller.sh
