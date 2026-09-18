#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-/userdata/chenkq/rae_vln/code/VLN/ActiveVLN}"
SERVER_PYTHON="${SERVER_PYTHON:-/userdata/chenkq/rae_vln/envs/activevln_server_017/bin/python}"
SERVER_ENV="$(cd "$(dirname "$SERVER_PYTHON")/.." && pwd)"
SERVER_GPU_PLAN="${SERVER_GPU_PLAN:-16,16}"
SERVER_PORT="${SERVER_PORT:-5001}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES to exactly two authorized GPU IDs." >&2
  echo "Example: CUDA_VISIBLE_DEVICES=6,7 bash $0" >&2
  exit 1
fi
IFS=',' read -r -a gpu_ids <<<"$CUDA_VISIBLE_DEVICES"
if (( ${#gpu_ids[@]} != 2 )); then
  echo "The Habitat server requires exactly two explicit GPU IDs." >&2
  exit 1
fi
IFS=',' read -r -a gpu_plan <<<"$SERVER_GPU_PLAN"
if (( ${#gpu_plan[@]} != 2 )); then
  echo "SERVER_GPU_PLAN must contain two comma-separated counts." >&2
  exit 1
fi

cd "$ROOT"
for path in \
  "$SERVER_PYTHON" \
  data/datasets/R2R_VLNCE_v1-3_preprocessed \
  data/scene_datasets/mp3d; do
  if [[ ! -e "$path" ]]; then
    echo "Required path is missing: $path" >&2
    exit 1
  fi
done

root_owned="$(find /userdata/chenkq/rae_vln -user root -print -quit)"
if [[ -n "$root_owned" ]]; then
  echo "Root-owned file detected; stop and inspect before running: $root_owned" >&2
  exit 1
fi

nvidia-smi
df -h /userdata
df -h /dev/shm

export PYTHONPATH="$ROOT:$ROOT/vlnce_server:${PYTHONPATH:-}"
HABITAT_SIM_EXT="$(find "$SERVER_ENV/lib" -type d -path '*/site-packages/habitat_sim/_ext' -print -quit)"
if [[ -z "$HABITAT_SIM_EXT" ]]; then
  echo "Missing habitat_sim native library directory under $SERVER_ENV" >&2
  exit 1
fi
export LD_LIBRARY_PATH="$HABITAT_SIM_EXT:$SERVER_ENV/lib:${LD_LIBRARY_PATH:-}"
export MAGNUM_LOG="${MAGNUM_LOG:-quiet}"
export HABITAT_SIM_LOG="${HABITAT_SIM_LOG:-quiet}"
export RAY_TMPDIR="${RAY_TMPDIR:-/userdata/chenkq/ray/s}"
export RAY_DISABLE_DOCKER_CPU_WARNING=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"
mkdir -p "$RAY_TMPDIR" /userdata/chenkq/rae_vln/logs

"$SERVER_PYTHON" - <<'PY'
import habitat
import habitat_sim
import hydra
import ray
print("H800 Habitat server dependency check: ok")
PY

exec nice -n "${ACTIVEVLN_NICE:-5}" "$SERVER_PYTHON" -m vlnce_server.server \
  --config-name server_h800 \
  "server.port=$SERVER_PORT" \
  "vlnce.gpus=[${gpu_ids[0]},${gpu_ids[1]}]" \
  "vlnce.r2r_gpu_plan=[${gpu_plan[0]},${gpu_plan[1]}]" \
  "vlnce.rxr_gpu_plan=[0,0]"
