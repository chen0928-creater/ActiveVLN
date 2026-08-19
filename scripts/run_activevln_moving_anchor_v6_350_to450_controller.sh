#!/usr/bin/env bash
set -euo pipefail

# Continue the existing fully resumable V6.1 run beyond the original
# 350-step schedule. All method, reward, sampling, optimizer, and official-613
# evaluation settings remain owned by the original V6.1 wrapper.

RUN_DIR=${RUN_DIR:-/userdata/chenkq/rae_vln/logs/activevln_moving_anchor_v6/activevln_moving_anchor_v6_1_sft_seed2026_step350_official613_20260816_moving_anchor_v6_1}
export RUN_DIR
export CONTROLLER_RESUME_FROM_PATH=${CONTROLLER_RESUME_FROM_PATH:-${RUN_DIR}/checkpoints/global_step_350}
export FULL_TRAINING_STEPS=450
export CONTROLLER_FINAL_STEP=450

exec bash /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/scripts/run_activevln_moving_anchor_v6_350_controller.sh
