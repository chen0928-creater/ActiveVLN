#!/usr/bin/env bash
set -euo pipefail

export TARGET_STEP=${TARGET_STEP:-351}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-causal_consolidation_v8_from350_step351_smoke_20260820}
export RUN_DIR=${RUN_DIR:-/userdata/chenkq/rae_vln/logs/activevln_causal_consolidation_v8/${EXPERIMENT_NAME}}
export PAC_ROUTE_CRITICAL_CHUNKS=2
export PAC_ROUTE_SENTINEL_PERIOD=5
export PAC_ROUTE_RETENTION_COOLDOWN=5
export PAC_ROUTE_CAUSAL_MIN_SIBLING_VOTES=2
export PAC_ROUTE_ONLINE_CAPACITY=24
export EXPECTED_ROUTE_SCHEMA=activevln.route_bottleneck.causal_consolidation_v2
export ROUTE_BOTTLENECK_VARIANT=causal_consolidation_v8_auto

exec bash scripts/run_activevln_route_bottleneck_v7_smoke.sh
