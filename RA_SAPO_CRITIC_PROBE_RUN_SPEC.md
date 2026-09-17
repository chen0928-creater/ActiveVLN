# Frozen critic validation, 2026-09-17

User authorized GPUs0,1,2,3. Habitat uses0/1; model uses2/3.
No processes on4..7 may be touched. No environments, datasets, official weights,
best V15 weights or prior checkpoints are changed/deleted.

## Question

Does the existing shared two-token V/Q contrast have useful predictive capacity
on frozen official350 training rollouts, beyond learning a global positive offset?
The previous readiness metric used a zero predictor. A constant positive prediction
could pass that metric without distinguishing states. This probe uses a fit-set
mean predictor, held-out MC errors and explained variance instead.

## Protocol

- Initialize official RL350, no optimizer/policy updates, eval-mode feature extraction.
- Keep BF16 policy/FP32 value contrast and lifecycle/rollout synchronization guards.
- Seed2026, shuffled R2R4000 TRAIN data,16 batches x8 trajectories maximum.
- Benchmark613 is NOT loaded/evaluated; the disabled validation loader uses TRAIN.
- Capture only V-before-action and Q-after-action hidden features, MC return,
  success, terminal mask, IDs and original predictions. Assert feature readouts
  reproduce live values and master contrast stays identical over ranks/batches.
- Hash the TRAIN episode ID with seed2026 into75% fit /25% holdout; all turns of
  an episode stay together. Reject duplicate/non-training IDs.
- Fit the same bias-free shared contrast, not a new neural head:300 Adam steps,
  lr1e-4, diagonal input RMS scaling from FIT only, normalized MC MSE plus1e-3
  squared parameter displacement in scaled coordinates. No holdout-based tuning.
- V/Q both regress sampled MC returns in this capacity probe; this is deliberately
  NOT the original bootstrapped TD training objective, nor proof of policy benefit.
- Equal trajectory weights; report initial/final fit and holdout metrics, separately
  for nonterminal states, and trajectory-clustered2000-sample bootstrap intervals.
- Preliminary positive criterion: >=64 fit and>=24 holdout episodes, at least5
  successes/failures in each, both V/Q nonterminal skill vs FIT mean >.05,
  EV>.02 and lower95% bootstrap bound on MSE improvement >0. Otherwise label
  not_passed or inconclusive_sample_size. Never auto-start formal training.
- Save only compact feature shards, fitted contrast checkpoint and JSON report.
  Full58GiB policy checkpoints are skipped only in the opt-in diagnostic branch.
- This does not install the new criterion into production RA gating yet. It tests
  the prerequisite first and preserves old experiments' formulas/defaults.

## Command (background inside tmux)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
  tools/run_sapo_experiment.py --phase critic-probe --config-name ra_sapo_critic_probe \
  --steps 16 --save-steps 16 \
  --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/ra_sapo_critic_probe_0123_20260917
```

`--save-steps16` satisfies the generic controller budget parser; the diagnostic
checkpoint handler explicitly skips all full-model saves. This is16 collection
batches, not16 policy optimizer steps. Hard runtime limit6h; normal duration is
to be estimated from observed batch timings, not promised in advance.

Logs: run directory `train.log`, `critic_analysis.log`, `status.json`;
controller output at the run directory path plus `.controller.log`.
Final artifacts: `critic_probe_report.json`, `critic_readout_probe.pt`,
`checkpoints/critic_features/batchNNN_rankR.pt`.
Normal completion/failure cleans only tracked descendants; no broad process kills.

## Launch and verification

CPU suite:37 tests,36 executed/passed and1 explicit GPU-only test skipped.
Includes constant-predictor rejection, degenerate-target handling, actual actor
collection with exact all-parameter equality/no optimizer state, Hydra full
resolution, and end-to-end synthetic feature/report/checkpoint roundtrip.
Syntax checks and `git diff --check` passed. No dependencies installed.

Started2026-09-17 11:50:54 UTC, tmux `ra_sapo_critic_probe_0123`;
controller PID3045177, model task PID3047641. First real GPU batch completed:
8 trajectories,119 valid turns,5 successes/3 failures;74.42 seconds total,
57.44s rollout and6.46s feature capture. Both ranks report `SAPO_SYNC_PASS
version=0`; saved feature readouts match the live FP32 values. Policy weight
version remains0, gradient norm0, no optimizer step. This is a runtime integrity
pass, NOT evidence that the critic has passed held-out calibration yet.
