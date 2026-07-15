#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ENV_ROOT="${ENV_ROOT:-/userdata/chenkq/rae_vln/envs}"
SERVER_ENV="${SERVER_ENV:-$ENV_ROOT/activevln_server_017}"
NAV_WORKSPACE="${NAV_WORKSPACE:-/userdata/chenkq/rae_vln/cache/activevln_nav_ws}"
CONDA="${CONDA:-$(command -v conda || true)}"
HABITAT_SIM_COMMIT="${HABITAT_SIM_COMMIT:-856d4b08c1a2632626bf0d205bf46471a99502b7}"
HABITAT_LAB_COMMIT="${HABITAT_LAB_COMMIT:-d6ed1c0a0e786f16f261de2beafe347f4186d0d8}"

if [[ -z "$CONDA" ]]; then
  echo "conda was not found. Install Miniconda or set CONDA=/path/to/conda." >&2
  exit 1
fi
if [[ ! -f "$ROOT/environment/server-core.lock.txt" ]]; then
  echo "Run this script from a complete ActiveVLN checkout." >&2
  exit 1
fi

echo "[USERONLY] Skip apt-get. No system packages will be installed."

mkdir -p "$(dirname "$SERVER_ENV")" "$NAV_WORKSPACE"
if [[ ! -x "$SERVER_ENV/bin/python" ]]; then
  "$CONDA" create -p "$SERVER_ENV" python=3.10 -y
fi

PYTHON="$SERVER_ENV/bin/python"
"$PYTHON" -m pip install --upgrade pip wheel setuptools
"$PYTHON" -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.3.1+cpu torchvision==0.18.1+cpu
"$PYTHON" -m pip install -r "$ROOT/environment/server-core.lock.txt"

clone_or_checkout() {
  local repo_url="$1"
  local checkout_dir="$2"
  local commit="$3"
  if [[ ! -d "$checkout_dir/.git" ]]; then
    git clone "$repo_url" "$checkout_dir"
  fi
  git -C "$checkout_dir" fetch --tags origin
  git -C "$checkout_dir" checkout --detach "$commit"
}

clone_or_checkout \
  https://github.com/facebookresearch/habitat-sim.git \
  "$NAV_WORKSPACE/habitat-sim" \
  "$HABITAT_SIM_COMMIT"
git -C "$NAV_WORKSPACE/habitat-sim" submodule sync --recursive
git -C "$NAV_WORKSPACE/habitat-sim" submodule update \
  --init --recursive --force --jobs 4

# Habitat-Sim 0.1.7 vendors pybind11 2.6.2. Newer GCC/libstdc++ no longer
# exposes std::uint16_t transitively, so the old header needs an explicit
# standard include. Keep this patch idempotent for repeated setup runs.
PYBIND11_COMMON="$NAV_WORKSPACE/habitat-sim/src/deps/pybind11/include/pybind11/detail/common.h"
"$PYTHON" - "$PYBIND11_COMMON" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
include = "#include <cstdint>\n"
if include not in text:
    marker = "#pragma once\n"
    if marker not in text:
        raise RuntimeError(f"Unexpected pybind11 header layout: {path}")
    path.write_text(text.replace(marker, marker + "\n" + include, 1))
    print(f"Patched legacy pybind11 for modern GCC: {path}")
PY

(
  cd "$NAV_WORKSPACE/habitat-sim"
  "$PYTHON" -m pip install -r requirements.txt
  "$PYTHON" setup.py install --headless
)

clone_or_checkout \
  https://github.com/facebookresearch/habitat-lab.git \
  "$NAV_WORKSPACE/habitat-lab" \
  "$HABITAT_LAB_COMMIT"
(
  cd "$NAV_WORKSPACE/habitat-lab"
  "$PYTHON" -m pip install -r requirements.txt
  "$PYTHON" - <<'PY'
from pathlib import Path

Path("habitat_baselines/__init__.py").write_text(
    '"""Evaluation-only initializer for the ActiveVLN Habitat 0.1.7 server."""\n\n'
    "__all__ = []\n"
)
PY
  "$PYTHON" setup.py develop --all --no-deps
)

# Re-apply versions required to avoid the Habitat 0.1.7 segmentation fault.
"$PYTHON" -m pip install \
  numpy==1.23.5 numba==0.60.0 \
  -e "$ROOT/vlnce_server"

export PYTHONPATH="$ROOT:$ROOT/vlnce_server:${PYTHONPATH:-}"
"$PYTHON" - <<'PY'
import habitat
import habitat_sim
import hydra
import numpy
import ray

print(
    {
        "habitat": habitat.__version__,
        "habitat_sim": habitat_sim.__version__,
        "numpy": numpy.__version__,
        "hydra": hydra.__version__,
        "ray": ray.__version__,
    }
)
PY

echo "Habitat server environment ready: $SERVER_ENV"
