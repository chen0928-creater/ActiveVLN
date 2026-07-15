#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ENV_ROOT="${ENV_ROOT:-/userdata/chenkq/rae_vln/envs}"
TRAIN_ENV="${TRAIN_ENV:-$ENV_ROOT/activevln_vllm}"
CONDA="${CONDA:-$(command -v conda || true)}"

if [[ -z "$CONDA" ]]; then
  echo "conda was not found. Install Miniconda or set CONDA=/path/to/conda." >&2
  exit 1
fi
if [[ ! -f "$ROOT/environment/training-core.lock.txt" ]]; then
  echo "Run this script from a complete ActiveVLN checkout." >&2
  exit 1
fi

mkdir -p "$(dirname "$TRAIN_ENV")"
if [[ ! -x "$TRAIN_ENV/bin/python" ]]; then
  "$CONDA" create -p "$TRAIN_ENV" python=3.10 -y
fi

PYTHON="$TRAIN_ENV/bin/python"
"$PYTHON" -m pip install --upgrade pip wheel
"$PYTHON" -m pip install \
  --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
"$PYTHON" -m pip install -r "$ROOT/environment/training-core.lock.txt"
"$PYTHON" -m pip install --no-deps -e "$ROOT"
"$PYTHON" -m pip install -e "$ROOT/vlnce_server"

export PYTHONPATH="$ROOT:$ROOT/vlnce_server:${PYTHONPATH:-}"
"$PYTHON" - <<'PY'
import ray
import tensordict
import torch
import transformers
import vllm
import verl

print(
    {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "visible_gpus": torch.cuda.device_count(),
        "vllm": vllm.__version__,
        "ray": ray.__version__,
        "transformers": transformers.__version__,
        "tensordict": tensordict.__version__,
    }
)
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access an NVIDIA GPU.")
PY

echo "Training environment ready: $TRAIN_ENV"
