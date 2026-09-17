# SAPO critic ablations: outcome/time supervision

## Scope and motivation

Authorized GPUs: 0,1,2,3 only. Preserve GRPO/V15, official350, bestV15-350,
all previous checkpoints, and repaired production FSDP2 lifecycle code.
This branch trains small **frozen-feature critics**, not navigation policies.
No new613 SR is produced by this queue. No result is promised to improve SR.

Previous fresh512 target test showed Q gains for5-step warmup but V did not
improve with it; the shared direction is one plausible interference mechanism,
not a proven cause. Actual100-step policy run: SR48.61% vs official48.78%,
SPL38.80% vs42.51%, so simply running more of that setup is unsupported.

## Adaptation of the proposed CVT critic

- Actual successful terminal reward is distance-weighted in[0,15], not fixed15.
  Predict FAIL or joint(remaining decision turns,terminal reward grid).
  Grid[0,3,6,9,12,15], linearly interpolated labels; expected atom value equals
  the existing MC return, including non-grid rewards. Success-with-zero and
  failure are distinct classes. No new reward, teacher or oracle is introduced.
- Discount0.99 is per model decision turn, not simulator movement step.
  Terminal remaining-turn label is0. Max remaining turns40 (41 states).
- Independent V/Q16-wide SiLU projectors, FP32. No parameters attached to the
  production FSDP module and no changes to vLLM synchronization/checkpoints.
- Mask atoms using known budget minus current position, never observed future
  episode length. Shift nextV one turn, preserve failure mass. Overflow raises
  an error rather than dropping/clamping probability. Tests verify exact mean
  discount and normalization.
- All outcome models retain direct MC labels plus expected-return MSE.
  Transport adds0.1 KL(detached shifted nextV || currentQ) after100updates,
  nonterminal pairs only. This is a sampled Bellman target, not a deterministic
  equality or identification of a causal action effect.
- Report temporal JS versus actual MC error, not just mean JS. It is NOT wired
  into lambda: two jointly wrong predictions can be consistent.

## Fixed experiment matrix

| Arm | Value heads | Supervision |
|---|---|---|
| shared_td1 | Original shared linear | V fixed-lambda0.95; Q1step |
| independent_td1 | Independent linear V/Q | Same as shared_td1 |
| independent_n5 | Independent linear V/Q | Same V; Q5step first100, then1step |
| independent_mc | Independent linear V/Q | Both direct MC |
| mlp_mc | Independent16-wide scalar | Both direct MC; capacity control |
| cvt_mc | Independent16-wide outcome distributions | Direct outcome labels + mean MSE |
| cvt_transport | Same as cvt_mc | Plus sampled transport after100 |

All7arms x seeds2026/2027/2028;300Adam updates,lr1e-4,16trajectories/minibatch,
equal-episode loss,1e-3 sum-squared departure regularization. Paired batch order.
Scalar TD heads initialize exactly at originalcontrast; distribution heads use
FIT-only priors; MLP scalar begins at FIT mean. Different architectures/objectives
are explicit confounds, not proof a scalar critic has insufficient information.
Distribution models additionally compare against untrained time-conditioned
FIT-prior predictions, so clock/horizon masking is not mistaken for feature learning.

## Sequence and data protection

1. CPU tests, then seven6-update GPU smoke fits and serialized reload checks.
2.21fits on previous512 split: explicitly **exploratory**, since its labels/results
   are already known. Cannot grant a passing candidate from this stage.
3. Collect fresh512 official350 frozen rollouts, excluding all640 prior episodes.
   Selection seed20260918,384fit/128test declared before collection. Train-only
   R2R4000 source, no validation613 episodes used. All7arms run again, independently
   of stage2 scores. FIT-only normalization/prior; final300 scored once, no stopping
   or checkpoint selection on test. All weights and failed outputs are retained.
4. AggregateV/Q nonterminal MC skill, explained variance, episode paired bootstrap,
   success Brier and JS/error diagnostic. Seeds are averaged before episode bootstrap.
   Screening includes18predeclared comparisons with Bonferroni intervals. Episode
   bootstrap is not scene-held-out evidence; this is not a paper benchmark claim.
5. Stop after report. A candidate needs bothV/Q each-seed skill>5%,EV>2%, positive
   constant-baseline CI and adjusted paired improvement over shared_td1. CVT must
   beat the clock prior; transport must also beat CVT without transport. Passing
   warrants **online lifecycle smoke and paired613 SR/SPL**, not automatic blindRL.

## Execution

Interpreter: /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=. /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
  tools/run_sapo_cvt_queue.py \
  --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/cvt_ablations_0123_20260917
```

Run under tmux `sapo_cvt_20260917`; outside log:
`/userdata/chenkq/rae_vln/logs/activevln_sapo/cvt_ablations_0123_20260917.controller.log`.
Queue records commands/PIDs/config/source snapshots+hashes/seeds and status.json.
Collection uses0,1 forHabitat and2,3 forpolicy. Critic fits use onlyGPU2.
Estimated2–3hours based on prior512collection taking86min; not a deadline guarantee.
Collection bounded6hours, whole fresh stage8hours; fits1hour per21-fit stage.
Any failure preserves logs and stops queue. No environment/package changes.

Outputs: `REPORT.md`, `report.json`, `cvt_fits/`, `fresh512/cvt_fits/`.
There are42formal critic fits plus smoke fits, not42policy runs. Original datasets,
shared caches and large model checkpoints are untouched; small generated subsets,
feature caches and critic states live under the new run directory.
