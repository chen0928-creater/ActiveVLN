#!/usr/bin/env bash
set -euo pipefail
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
# Only change the credit cap. All sampler/optimizer/eval settings are inherited.
export RESIDUAL_CREDIT_HISTORY_CAP_ENABLE=1
export RUN_TAG=${RUN_TAG:-20260907_rcr_historycap_v1}
exec bash scripts/run_activevln_residual_credit_350_controller.sh
