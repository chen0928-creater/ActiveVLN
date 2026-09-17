# RA-SAPO lifecycle repair: official350 +100, 2026-09-17

## Scope

User explicitly authorized physical GPUs0,1,2,3: Habitat0/1, model2/3.
Initialize from official `Qwen2.5-VL-3B_rl_r2r_4000`, fresh optimizer.
Train100 local steps, save100, then evaluate the same fixed613 IDs.
Preserve all GRPO/V15 branches, best V15 step350, official models, and prior logs.
No environment, dataset, reward, KL coefficient, learning rate, or RA formula change.
Navigation improvement is NOT guaranteed by passing integrity tests.

## Defect and scoped repair

The FP32 tied embedding/head FSDP group remains unsharded after no-grad scoring.
Legacy `param.data = param.data.to(...)` can detach its forward view from the
optimizer's shard. A one-/two-rank miniature reproducer observes master/checkpoint
updates while the next forward's head stays unchanged.

Only the new `sapo.integrity_checks` branch marks the actor for safe transfer:
reshard FSDP modules, then use `Module.to` (FSDP `_apply`) to refresh references.
Parameter object IDs and tied aliases must remain unchanged. The legacy path is
unchanged for unrelated experiments. FP32 subtract-before-matmul is retained.

## Runtime evidence

- After initialization and each optimizer update, gather selected full output
  rows (both value rows plus policy probe rows0/100) from current master shards.
- Every precision-head forward compares its actual rows exactly with that
  snapshot. A stale view fails immediately, rather than training silently.
- Each vLLM weight load compares both embedding and head probe rows against
  actor snapshots cast to the rollout dtype. Rollout and old-actor versions must
  match. This is sampled weight integrity, not whole-model logit equivalence.
- A fixed real TRAINING RGB trajectory per rank is selected once from batch1,
  preferring a positive-return trajectory. V/Q and sampled action log probabilities
  are measured after updates1/2/3 and every10 thereafter. Report MC-error change,
  value changes, saturation and prediction/target statistics.
- Save the exact fixed input, boundary masks, reference outputs and master-row
  snapshot alongside the checkpoint. A new two-rank worker loads the HF export
  and must reproduce V/Q and action log probabilities (atol/rtol2e-5).
- Fresh-process probes also change action tokens after the V boundary and later
  action tokens after the Q boundary, checking causal invariance with real RGB.

The guard does not claim Q is already accurate after10 steps, nor that sharing
policy/value gradients is beneficial. Those remain experimental questions.

## Gates and commands

CPU suite:31 tests,30 executed and1 explicit GPU-only test skipped.
Two-rank negative control detects stale forward on both ranks. Corrected8-step
test maintains master/forward consistency and tied identity, loss13.0197->12.0073.

`tools/run_sapo_experiment.py --phase smoke --config-name ra_sapo_lifecycle
--smoke-steps 10 --steps 100 --save-steps 100 --run-dir <new-smoke>`

The real smoke uses batch8 (same as formal), ten steps, and requires a changing Q,
improving fixed-probe V MC error, checkpoint save, and fresh-process reload.
Its warmup/ramp1/1 deliberately exercises adaptation early; formal remains10/10.
Formal training requires matching code hashes/config and `lifecycle_verified`.

Current smoke: `ra_sapo_lifecycle_smoke_0123_20260917b` under
`/userdata/chenkq/rae_vln/logs/activevln_sapo/`, tmux `ra_sapo_lifecycle_smoke_0123`.
Attempt a was interrupted before training because Hydra inheritance validation
identified nested searchpath handling. The independent config now composes.

Live real-model evidence (attempt b): step2 V mean.0222305 / Q mean.00859872,
versus step1 V.00190713 / Q-.000662784. At step6 V.101811 / Q.0421167.
Fixed positive-return probes at update3: V MSE/zero MSE.987701 (improvement.0118875
from initialization), Q ratio.994599 (improvement.00555889). These are training
probes, not held-out evaluation. Weight-version and next-forward checks passed
through update6. Full ten-step/reload proof is still required before launch.

At2026-09-17 06:09 UTC, attempt b completed all10 real updates and fresh-process
reload on both ranks: `SMOKE_PASS.json` has `lifecycle_verified: true`. All saved
probe action-logp/V/Q reload maximum errors are exactly0, and causal boundary
checks passed. At10, fixed V MSE/zero ratio.960436, Q ratio.982051; improvements
relative to initial error divided by zero MSE were.0391527 and.0181069. V maximum
change.212066, Q.116054. Live V mean.181080, Q.0738771, gate.0128814. This shows
learning continuity, not held-out SR improvement or mature critic calibration.

Formal100 launched in tmux `ra_sapo_lifecycle_100_0123`, from official350, at
`/userdata/chenkq/rae_vln/logs/activevln_sapo/ra_sapo_lifecycle_official350_100step_0123_20260917`.
The controller log is this path plus `.controller.log`; training log is `train.log`
inside it. Source hashes match the successful smoke. Same runtime guards and fixed
training probe measurements remain enabled throughout the formal run.
Formal update1 completed, gradient norm2.43368; both ranks passed rollout sync
version1 before step2. Fixed V/Q probe errors decreased after that real update.
Controller PID2691637, training parent PID2694063. No613 result exists yet.

Formal command (ONLY after successful smoke):
`tools/run_sapo_experiment.py --phase train-eval --config-name ra_sapo_lifecycle
--steps 100 --save-steps 100 --smoke-proof <smoke>/SMOKE_PASS.json --run-dir <new-formal>`.

## Requested deletion completed

Removed only the following two directories, approximately58GiB each, after
reporting exact paths/sizes. Old `status.json`,613 results, diagnostics and source
hashes remain; old status records historical completion, not checkpoint existence.

- `/userdata/chenkq/rae_vln/logs/activevln_sapo/ra_sapo_precision_official350_200step_0123_20260916/checkpoints/global_step_100`
- `/userdata/chenkq/rae_vln/logs/activevln_sapo/ra_sapo_precision_official350_200step_0123_20260916/checkpoints/global_step_200`

Best V15 and official directories were not modified. Approximately658GiB free
after cleanup. No other user's processes were stopped or modified.
