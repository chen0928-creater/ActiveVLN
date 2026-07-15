#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TRAIN_ENV="${TRAIN_ENV:-/userdata/chenkq/rae_vln/envs/activevln_vllm}"
SERVER_ENV="${SERVER_ENV:-/userdata/chenkq/rae_vln/envs/activevln_server_017}"
MODEL_ROOT="${MODEL_ROOT:-/userdata/chenkq/rae_vln/hf_cache/activevln}"
SFT_MODEL="${SFT_MODEL:-$MODEL_ROOT/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn}"
CHECK_HASHES="${CHECK_HASHES:-1}"

failures=0
check_file() {
  if [[ -f "$1" ]]; then
    echo "OK file: $1"
  else
    echo "MISSING file: $1" >&2
    failures=$((failures + 1))
  fi
}
check_dir() {
  if [[ -d "$1" ]]; then
    echo "OK dir:  $1"
  else
    echo "MISSING dir: $1" >&2
    failures=$((failures + 1))
  fi
}

check_file "$ROOT/data/r2r_4000_train.parquet"
check_file "$ROOT/data/r2r_val_tiny.parquet"
check_file \
  "$ROOT/data/datasets/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz"
check_file \
  "$ROOT/data/datasets/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen_gt.json.gz"
check_dir "$ROOT/data/scene_datasets/mp3d"
check_file "$SFT_MODEL/config.json"

scene_count="$(
  find -L "$ROOT/data/scene_datasets/mp3d" \
    -mindepth 2 -maxdepth 2 -type f -name '*.glb' 2>/dev/null | wc -l
)"
navmesh_count="$(
  find -L "$ROOT/data/scene_datasets/mp3d" \
    -mindepth 2 -maxdepth 2 -type f -name '*.navmesh' 2>/dev/null | wc -l
)"
echo "MP3D scene files: glb=$scene_count navmesh=$navmesh_count"
if (( scene_count != 90 || navmesh_count != 90 )); then
  echo "Expected 90 MP3D GLB and 90 navmesh files." >&2
  failures=$((failures + 1))
fi

if [[ "$CHECK_HASHES" == "1" ]]; then
  (
    cd "$ROOT"
    echo \
      "f83cd5f6210f1ecba84ddc9993de53662d0fbfc5feeba815363c40692868d94a  data/r2r_4000_train.parquet" \
      | sha256sum -c -
    echo \
      "c4d2490a46148d7801b123c4c007ce811a2c1a43f828412357702acd0a9e9bb0  data/r2r_val_tiny.parquet" \
      | sha256sum -c -
  ) || failures=$((failures + 1))
fi

if [[ -x "$TRAIN_ENV/bin/python" ]]; then
  PYTHONPATH="$ROOT:$ROOT/vlnce_server:${PYTHONPATH:-}" \
    "$TRAIN_ENV/bin/python" - <<'PY' || failures=$((failures + 1))
import torch
import transformers
import vllm
import verl

assert torch.__version__.startswith("2.6.0")
assert vllm.__version__ == "0.8.3"
assert transformers.__version__ == "4.51.3"
print("training Python imports: OK")
PY
else
  echo "MISSING training Python: $TRAIN_ENV/bin/python" >&2
  failures=$((failures + 1))
fi

if [[ -x "$SERVER_ENV/bin/python" ]]; then
  (
    cd "$ROOT"
    PYTHONPATH="$ROOT:$ROOT/vlnce_server:${PYTHONPATH:-}" \
      "$SERVER_ENV/bin/python" - <<'PY'
import habitat
import habitat_sim
import numpy
from VLN_CE.vlnce_baselines.config.default import get_config

assert habitat.__version__ == "0.1.7"
assert habitat_sim.__version__ == "0.1.7"
assert numpy.__version__ == "1.23.5"
get_config(
    "vlnce_server/VLN_CE/vlnce_baselines/config/"
    "r2r_baselines/activevln_r2r_test.yaml"
)
print("Habitat server imports/config: OK")
PY
  ) || failures=$((failures + 1))
else
  echo "MISSING server Python: $SERVER_ENV/bin/python" >&2
  failures=$((failures + 1))
fi

if (( failures > 0 )); then
  echo "Portable setup check failed: $failures issue(s)." >&2
  exit 1
fi
echo "Portable ActiveVLN setup: OK"
