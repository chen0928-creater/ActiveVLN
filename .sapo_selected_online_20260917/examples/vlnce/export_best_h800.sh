#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
TRAIN_PYTHON="${TRAIN_PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/userdata/chenkq/rae_vln/outputs/activevln_recovery_runs}"
RUN_NAME="${RUN_NAME:?Set RUN_NAME to the completed experiment name}"
CHECKPOINT_ROOT="$OUTPUT_ROOT/$RUN_NAME/checkpoints"
BEST_STATE="$CHECKPOINT_ROOT/best_checkpoint.json"

if [[ ! -f "$BEST_STATE" ]]; then
  echo "Missing best-checkpoint metadata: $BEST_STATE" >&2
  exit 1
fi

STEP="$("$TRAIN_PYTHON" - "$BEST_STATE" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    print(int(json.load(f)["step"]))
PY
)"
ACTOR_DIR="$CHECKPOINT_ROOT/global_step_$STEP/actor"
TARGET_DIR="${TARGET_DIR:-$OUTPUT_ROOT/$RUN_NAME/export/best_step_${STEP}_hf}"

if [[ ! -d "$ACTOR_DIR" ]]; then
  echo "Best actor checkpoint is missing: $ACTOR_DIR" >&2
  exit 1
fi
if ! compgen -G "$ACTOR_DIR/model_world_size_*_rank_*.pt" >/dev/null; then
  echo "FSDP model shards are missing: $ACTOR_DIR" >&2
  exit 1
fi
if [[ -e "$TARGET_DIR" ]]; then
  echo "Export target already exists: $TARGET_DIR" >&2
  exit 1
fi

mkdir -p "$(dirname "$TARGET_DIR")"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/userdata/chenkq/rae_vln/hf_cache}"

echo "Exporting best checkpoint step $STEP"
echo "Source: $ACTOR_DIR"
echo "Target: $TARGET_DIR"
"$TRAIN_PYTHON" -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$ACTOR_DIR" \
  --target_dir "$TARGET_DIR"
du -sh "$TARGET_DIR"
