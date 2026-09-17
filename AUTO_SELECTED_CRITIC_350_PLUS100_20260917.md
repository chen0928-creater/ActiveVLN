# Conditional overnight handoff: official350 +100, then613

User request: select from the fresh critic report automatically, train100steps
from official350 on GPUs0123, aiming for results by2026-09-18 08:00 Beijing
(2026-09-18 00:00 UTC). Improvement and completion time are NOT guaranteed.

## Isolation

The active CVT collection/fits remain untouched. The online integration is in
`.sapo_selected_online_20260917/`, a source-only copy with a read-only-use data
symlink. Its controller resolves ROOT from its own file and sets ACTIVEVLN_ROOT
and PYTHONPATH for every child. No packages, datasets, existing weights or
other users' processes are changed. New checkpoints live in a new run directory.

## Exact decision rule

Wait for `cvt_ablations_0123_20260917/status.json` phase=complete, not merely an
intermediate report file. Use `fresh512/cvt_fits/report.json`, never the old512
exploratory report. Retain its declared jointV/Q pass rule, including adjusted
paired intervals and clock-prior/transport controls. No fallback if none pass.
Among passing candidates, maximize min(meanVskill,meanQskill); ties use the fixed
arm order in the handoff script. Use seed2026, not the best-performing seed.
Copy the selected critic and record both checkpoint/report SHA256.

## What the online experiment tests

This is a **decoupled predictive-critic transfer experiment**, not the original
joint-backbone SAPO/CVT implementation:

- Official350 navigation model, fresh policy optimizer, lr1e-6,100local steps.
- Selected pretrained V/Q heads initialize from the fresh report's FIT-trained
  checkpoint300. Fresh head Adam lr1e-4; head gradient clip1; same anchor1e-3.
- PPO alone updates the navigation backbone. The tiny heads learn on detached
  current backbone features. They are explicitly gradient-averaged across two
  model ranks, with exact post-update replica checks. No new parameters are
  registered inside FSDP or sent to vLLM.
- ScalarTD arms use existing fixed-lambdaV and1stepQ targets; the n5 candidate's
  offline5step warmup already ended before checkpoint300. MC heads keep MC labels;
  CVT uses the exact reward/time outcome labels, and optional0.1 detached transport.
- FixedGAE lambda0.95; keep reward, KL coefficient0, rollout/eval protocol and
  policy LR unchanged. Q/JS is **not** used to tune lambda in this experiment;
  policy advantages depend on the learnedV baseline. This intentionally tests
  critic-to-policy transfer before claiming an adaptive-lambda mechanism.
- Save independent critic model+optimizer+anchor+step alongside each actor
  checkpoint. Probe reload explicitly restores both HF policy and critic state.

## Gates and budgets

1. CPU math/actual-actor tests and2-process Gloo synchronization+serialization tests.
2. Wait for fresh report (bounded8hours); refuse no-candidate. If fewer than5h45
   remain before08:00, record likely target miss but proceed with the requested
   bounded experiment; never skip tests to save time.
3. Ensure0123free,>=150GiB disk; refuse foreign/occupied GPUs, no automatic killing.
4. Real10step online smoke, including actual policy and critic parameter changes,
   finite nonzero gradients, replica equality, existing FSDP forward/rollout checks,
   full state save and fresh-process two-GPU HF+critic probe reload.
   The old two-token contrast-learning criterion is replaced ONLY for this branch,
   since those rows are no longer the critic. Original lifecycle checks remain.
5. Only a matching passed smoke config/code/critic hash permits formal100steps.
   Formal run restarts official350; it does not continue the smoke policy.
6. Save final localstep100 (cumulative350+100), then same613episode IDs. Report SR,
   SPL,OSR versus official baseline SR48.7765%,SPL42.5094%. Keep final weight even
   if worse. Do not delete original350, bestV15 or prior weights.

No forced deadline kill if a launched bounded job overruns; preserve progress
and mark deadline missed. Smoke capped1hour; formal training+eval capped6hours.
CPU parent uses CUDA_VISIBLE_DEVICES='', all GPU children explicitly0123.
0,1=Habitat;2,3=model.4–7never selected. Each launch logs command/GPU/PID/log path.

Prior actual100step run took2h48training+1h47eval. Including remaining collection,
short validation and margin, allow about6–7hours from request, not a guarantee.

## Launch / outputs

tmux session: `sapo_auto100_20260917`

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/.sapo_selected_online_20260917
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
  tools/auto_selected_handoff.py \
  --report-root /userdata/chenkq/rae_vln/logs/activevln_sapo/cvt_ablations_0123_20260917 \
  --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/selected_auto100_0123_20260917
```

Parent log: `/userdata/chenkq/rae_vln/logs/activevln_sapo/selected_auto100_0123_20260917.controller.log`.
Run outputs: `protocol.json`, `status.json`, `selection.json`, `smoke/SMOKE_PASS.json`,
`formal100/checkpoints/global_step_100`, `formal100/eval613/step100/metrics.json`,
`result.json`, `REPORT.md`. Failure preserves logs and stops subsequent launches.
No-candidate produces an explicit stopped status/report, not an invented SR gain.
