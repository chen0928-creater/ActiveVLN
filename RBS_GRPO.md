# Recoverable Best-State Branch GRPO

This implementation changes only the GRPO rollout start distribution.  It
keeps the official ActiveVLN reward and does not put expert recovery actions in
the policy loss.

## Enforced invariants

- RBS states are mined only at completed, non-terminal model-turn boundaries.
- Every replay validates position, rotation, distance, path length, nDTW, RGB,
  exact user observation text/image hash, exact assistant response, and action
  grouping. A mismatch aborts before sampling.
- The replay conditioning prefix has a separate mask and must have zero overlap
  with the GRPO/actor policy-loss mask. The rollout, trainer, and actor each
  assert this invariant.
- An RBS group enters GRPO only if at least one of its four policy branches
  succeeds after at most one retry. Expert fallback is forbidden.
- Baseline and RBS use paired row order, batch size 8, rollout `n=4`, suffix
  budget 60 actions/20 turns, identical reward, seed, update count, model,
  validation data, GPU count, and retry count. Every complete RBS batch is
  exactly 6 normal + 2 recoverable rows.
- A manifest, checksums, and a run contract reject mismatched paired runs.
  Realized generated/loss/replay tokens, retry rounds, and simulator actions are
  logged for a post-run compute audit.

## Pipeline

1. Run normal-start mining rollouts with `scripts/run_activevln_rbs_grpo.sh
   mine`. Mining defaults to 500 steps so the 4,000-row training parquet is
   traversed once.
2. Extract candidates with `tools/rbs/mine_rbs_candidates.py`. Multiple mining
   seeds/logs can be combined.
3. Build paired parquet files with `tools/rbs/build_rbs_pair.py`. Construction
   fails if fewer than 1,000 unique recoverable episodes are available for a
   4,000-row, 25% experiment.
4. Run `baseline` first, then `rbs`, using the same environment variables. The
   baseline creates the immutable run contract; RBS must validate it.
5. Compare realized compute with `tools/rbs/audit_rbs_compute.py` and evaluate
   both checkpoints through the same official VLN-CE path.

GPU jobs must be run in `tmux` with explicit, user-authorized
`CUDA_VISIBLE_DEVICES`. Logs and checkpoints are placed under
`/userdata/chenkq/rae_vln/logs/rbs_grpo` by default.
