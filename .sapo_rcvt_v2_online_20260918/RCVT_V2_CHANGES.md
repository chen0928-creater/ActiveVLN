# Return-aligned RCVT v2

This isolated branch preserves `.sapo_rcvt_online_20260918` and all earlier source variants.

User attachment `04739053-ff87-4901-9ae4-375f4d2f0183/pasted-text.txt` requested51 return atoms, uniform initialization, separate V/Q readiness, .02 minimum-gate backbone scaling,4 head updates/batch and prediction checks before another100step RL run. Changes implement those mechanisms; improvement is not assumed.

New files: `verl/trainer/ppo/return_support.py`, `rcvt_v2.py`, `verl/workers/actor/rcvt_v2_critic.py`, `rcvt_head_replay.py`, `examples/vlnce/rcvt_v2.yaml`, `tests/trainer/test_rcvt_v2.py`, `tools/rcvt_v2_probe.py`.

Opt-in integrations: `sapo_actor.py`, `sapo.py`, `rcvt.py`, `sapo_config.py`, existing smoke/reload controllers. `rcvt` original config retains its old behavior; use `rcvt_v2` explicitly. Training source snapshots and tests remain required before GPU jobs.

## Invariants

- Return support[0,15],51 atoms; two-hot mean equals actual discounted MC. Bellman projection mean equals r+gamma*(1-done)*nextV. Out-of-support throws, no silent clipping.
- RMS features, width32 shared small projector; Q=stopgrad(Vlogits)+action residual. Uniform initial distribution, V=Q=7.5. No99%FAIL prior.
- L = returnCE(V)+returnCE(Q)+normalized Huber(V/15,G/15)+Huber(Q/15,G/15)+.1 frozen-old-next-V transportKL; equal episode weighting. Huber delta1 is explicit. This normalization still affects gradient scale; it is NOT mathematically guaranteed to align with MSE gate or improve accuracy.
- V-only skill controls Veff; min(Vgate,Qgate) controls lambda and rho=.02*min. Same historical mean/zero baseline,10 completed batches, EMA.95,fullskill.20. Never force gates during actual training.
- One actor update/batch. Four small-head updates: one joint,three detached-cache only. Cache uses features from before the actor update and frozen old teacher; does not rerun Qwen, simulator, or targets. Feature staleness after actor update is explicit; only within-batch reuse, no persistent replay buffer.
- Head step counter=4*actor steps; save/reload checks adjusted. Extra updates cannot rewrite current advantage or readiness. Resume restores critic optimizer so next-head-step result matches.
- No reward/dataset/LR/clip/KL/entropy or GPU assignments changed. No new environment/packages. No new100step run automatically launched by the probe.

## Current verification

CPU61 tests:60pass,1existingCUDA-onlyskip. Two-rank V2 test and cached-feature probe are recorded under the new logs. Real FSDP2 rho/reload/10step tests still required before claiming full GPU validation.

## Probe scope

Reuses512 already-collected frozen official350 TRAIN episodes from `cvt_ablations_0123_20260917/fresh512`,384fit/128test. This previously inspected split is exploratory, not fresh confirmation. Three arms (oldV1 oneupdate,v2 oneupdate,v2 fourupdates),seeds2026/27/28,100 batches x8trajectories each, fixed LR1e-4. Same batch order perseed. Final-only errors; no test-based early stopping. V must beat fixed FIT mean by15%,Q must beat it at all seeds before fresh confirmation is warranted. Mean/clock errors and train/test losses reported. No navigationSR inference from feature-MSE tests.

## User-requested cleanup

Stopped RCv1 supervisorPID3804553 viaSIGTERM and verified its scoped evaluation descendants exited; GPUs4–7 foreign experiments untouched. The run completed100 updates but613 evaluation was intentionally interrupted. No final613 SR exists for this run.

Removed ONLY:

- `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_official350_100_0123_20260918/smoke/checkpoints/global_step_10/actor`
- `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_official350_100_0123_20260918/formal100/checkpoints/global_step_100/actor`

~114GiB reclaimed. Small critic/rank0 integrity evidence retained in the run's `deleted_weight_evidence/`. Logs,config,snapshots,partial evaluations retained. Official350 and bestV15 verified still present. These deleted checkpoints must not be resumed or referenced for evaluation.
