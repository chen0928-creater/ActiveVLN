#!/usr/bin/env bash
set -euo pipefail

ROOT="${ACTIVEVLN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATASETS_ROOT="${DATASETS_ROOT:?Set DATASETS_ROOT to the directory containing R2R_VLNCE_v1-3_preprocessed}"
MP3D_ROOT="${MP3D_ROOT:?Set MP3D_ROOT to the directory containing 90 MP3D scene directories}"

test -f \
  "$DATASETS_ROOT/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz"
test -d "$MP3D_ROOT/17DRP5sb8fy"

mkdir -p "$ROOT/data/scene_datasets"
if [[ -e "$ROOT/data/datasets" && ! -L "$ROOT/data/datasets" ]]; then
  echo "$ROOT/data/datasets exists and is not a symlink; refusing to replace it." >&2
  exit 1
fi
if [[ -e "$ROOT/data/scene_datasets/mp3d" \
      && ! -L "$ROOT/data/scene_datasets/mp3d" ]]; then
  echo "$ROOT/data/scene_datasets/mp3d is not a symlink; refusing to replace it." >&2
  exit 1
fi

ln -sfn "$DATASETS_ROOT" "$ROOT/data/datasets"
ln -sfn "$MP3D_ROOT" "$ROOT/data/scene_datasets/mp3d"
ls -ld "$ROOT/data/datasets" "$ROOT/data/scene_datasets/mp3d"
