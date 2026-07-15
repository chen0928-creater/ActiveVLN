#!/usr/bin/env bash
set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:-/userdata/chenkq/rae_vln/hf_cache/activevln}"
PYTHON="${PYTHON:-python}"
DOWNLOAD_RL_BASELINE="${DOWNLOAD_RL_BASELINE:-0}"
DOWNLOAD_RXR_MODELS="${DOWNLOAD_RXR_MODELS:-0}"

export MODEL_ROOT DOWNLOAD_RL_BASELINE DOWNLOAD_RXR_MODELS
mkdir -p "$MODEL_ROOT"
"$PYTHON" - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

model_root = Path(os.environ["MODEL_ROOT"])
models = [
    (
        "Arvil/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn",
        "75b45c5f0cc22fd39ec77e697b119c638781ac4a",
    ),
]
if os.environ["DOWNLOAD_RL_BASELINE"] == "1":
    models.append(
        (
            "Arvil/Qwen2.5-VL-3B_rl_r2r_4000",
            "160987313e3e869705f42400d1b8f28177044518",
        )
    )
if os.environ["DOWNLOAD_RXR_MODELS"] == "1":
    models.extend(
        [
            (
                "Arvil/Qwen2.5-VL-3B_sft_r2r_envdrop_rxr_multiturn",
                "aa084e8d4f47fa2d93661cba77e1ee076d2dbaca",
            ),
            (
                "Arvil/Qwen2.5-VL-3B_rl_rxr_4000_step350",
                "476f8410abb7749da8f5fed810c020984d578564",
            ),
        ]
    )

for repo_id, revision in models:
    target = model_root / repo_id.rsplit("/", 1)[-1]
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=target)
    if not (target / "config.json").is_file():
        raise RuntimeError(f"incomplete model download: {target}")
    print(f"model ready: {target}")
PY
