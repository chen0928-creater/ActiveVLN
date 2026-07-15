#!/usr/bin/env bash
set -euo pipefail

DATASETS_ROOT="${DATASETS_ROOT:-/userdata/chenkq/rae_vln/data/datasets}"
DOWNLOAD_ROOT="${DOWNLOAD_ROOT:-/userdata/chenkq/rae_vln/data/downloads}"
PYTHON="${PYTHON:-python}"
PREPROCESSED_FILE_ID="${PREPROCESSED_FILE_ID:-1fo8F4NKgZDH-bPSdVU3cONAkt5EW-tyr}"

mkdir -p "$DATASETS_ROOT" "$DOWNLOAD_ROOT"
if [[ -f "$DATASETS_ROOT/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz" ]]; then
  echo "R2R_VLNCE_v1-3_preprocessed already exists: $DATASETS_ROOT"
  exit 0
fi

"$PYTHON" -m pip install gdown
ARCHIVE="$DOWNLOAD_ROOT/R2R_VLNCE_v1-3_preprocessed.zip"
"$PYTHON" -m gdown "$PREPROCESSED_FILE_ID" --output "$ARCHIVE"
unzip -q "$ARCHIVE" -d "$DATASETS_ROOT"

test -f \
  "$DATASETS_ROOT/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz"
echo "R2R VLN-CE data ready: $DATASETS_ROOT"
