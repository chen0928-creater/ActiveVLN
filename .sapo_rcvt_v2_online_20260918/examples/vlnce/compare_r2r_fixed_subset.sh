#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
PYTHON="${PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python}"
BASELINE_RESULT="${BASELINE_RESULT:?Set BASELINE_RESULT}"
CANDIDATE_RESULT="${CANDIDATE_RESULT:?Set CANDIDATE_RESULT}"
BASELINE_NAME="${BASELINE_NAME:-sft}"
CANDIDATE_NAME="${CANDIDATE_NAME:-rae}"

cd "$ROOT"
exec "$PYTHON" eval/vlnce/compare_results.py \
  --baseline "$BASELINE_RESULT" \
  --candidate "$CANDIDATE_RESULT" \
  --baseline-name "$BASELINE_NAME" \
  --candidate-name "$CANDIDATE_NAME"
