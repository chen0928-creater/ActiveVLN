#!/usr/bin/env bash
# Exact paths authorized by the user's 2026-09-16 cleanup request.
set -euo pipefail
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN
[[ "${1:-}" == --execute ]] || { echo 'Explicit --execute required'; exit 2; }
audit=/userdata/chenkq/rae_vln/logs/checkpoint_cleanup_20260916
[[ ! -e "$audit" ]] || { echo 'Audit already exists; refuse repeat'; exit 2; }
targets=(
  /userdata/chenkq/rae_vln/logs/activevln_residual_flow_v16_gc_local/activevln_residual_flow_v16_sft_seed2026_step350_official613_20260901_residual_flow_v16_gc_local/checkpoints/global_step_100
  /userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1/checkpoints/global_step_50
  /userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1/checkpoints/global_step_100
  /userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1/checkpoints/global_step_150
  /userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1/checkpoints/global_step_250
  /userdata/chenkq/rae_vln/logs/activevln_residual_credit/activevln_residual_credit_sft_seed2026_step350_official613_20260907_rcr_historycap_v1/checkpoints/global_step_350
  /userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15/activevln_completion_aligned_v15_official_rl350_seed2026_local50_official613_20260914_v15_official_rl350_freshopt_v1/checkpoints/global_step_50
  /userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15/activevln_v15_low_lr_2e7_seed2026_350to400_20260915/checkpoints/global_step_400
)
protected=(
  /userdata/chenkq/rae_vln/logs/activevln_completion_aligned_v15/activevln_completion_aligned_v15_seed2026_step350_official613_20260830_completion_aligned_v15_from_v9_step300/checkpoints/global_step_350
  /userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000
  /userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn
  /userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_rxr_multiturn
)
for path in "${protected[@]}" "${targets[@]}"; do
  [[ -d "$path" && ! -L "$path" && "$(realpath "$path")" == "$path" ]] || exit 3
  foreign=$(find "$path" ! -user "$(id -un)" -print -quit)
  [[ -z "$foreign" ]] || { echo "Foreign-owned path: $foreign"; exit 3; }
done
for target in "${targets[@]}"; do
  for keep in "${protected[@]}"; do
    [[ "$target" != "$keep" && "$keep" != "$target/"* && "$target" != "$keep/"* ]] || exit 4
  done
done
# No training/evaluation process owned by this user may be active during this one-off cleanup.
active=$(ps -u "$(id -un)" -o args= | rg '^(/[^ ]*/)?(python[^ ]*|vllm)( |$).*([v]erl.trainer.main_ppo|[e]val_vlnce.py|[r]un_sapo_experiment.py| serve )' || true)
[[ -z "$active" ]] || { echo "Active job; abort cleanup: $active"; exit 5; }
mkdir -p "$audit"
date -u +%FT%TZ > "$audit/start_utc.txt"
du -sb "${targets[@]}" > "$audit/deletion_manifest.tsv"
du -sh "${protected[@]}" > "$audit/protected_paths.txt"
find "${protected[@]}" -type f -printf '%p\t%s\t%T@\n' | sort > "$audit/protected_before.tsv"
df -B1 /userdata > "$audit/disk_before.txt"
# Preserve small model/tokenizer/config/RNG/algorithm metadata; exclude only large
# model/optimizer tensor files. Each file is copied under its original relative path.
for target in "${targets[@]}"; do
  while IFS= read -r -d '' file; do
    relative=${file#/userdata/chenkq/rae_vln/logs/}
    mkdir -p "$audit/metadata/$(dirname "$relative")"
    cp -p -- "$file" "$audit/metadata/$relative"
    cmp -s -- "$file" "$audit/metadata/$relative"
  done < <(find "$target" -type f -size -20M -print0)
done
for target in "${targets[@]}"; do
  printf 'Deleting exact unused checkpoint: %s\n' "$target"
  rm -rf -- "$target"
  [[ ! -e "$target" ]] || exit 6
  printf '%s\n' "$target" >> "$audit/deleted_paths.txt"
done
find "${protected[@]}" -type f -printf '%p\t%s\t%T@\n' | sort > "$audit/protected_after.tsv"
cmp -- "$audit/protected_before.tsv" "$audit/protected_after.tsv"
df -B1 /userdata > "$audit/disk_after.txt"
date -u +%FT%TZ > "$audit/completed_utc.txt"
du -sh "$audit"
df -h /userdata
