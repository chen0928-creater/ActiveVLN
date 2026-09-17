# Fresh512 frozen-policy Q-target experiment,2026-09-17

User requested validation on GPUs0,1,2,3. Habitat0/1; frozen official350 model2/3.
Do not touch other users'4..7 jobs. No navigation policy update, environment
installation, checkpoint deletion, reward change, or benchmark613 evaluation.

## Precommitted data protocol

Exclude all128 episode IDs from the prior critic probe. From remaining R2R4000
TRAIN rows, select512 without replacement, numpy seed20260917. First384 randomly
selected IDs form fit pool, next128 form untouched confirmation pool. Another
permutation interleaves fit/test collection; keep every episode's turns together.
Record IDs BEFORE rollout. New parquet is local to this experiment; original
dataset untouched. Model/rollout seed2026; frozen official RL350 initial model.

64 collection batches x8 episodes. Existing FP32/FSDP2 lifecycle safeguards stay
enabled. Store boundary features,V/Q,MC return,terminal markers AND actual rewards;
assert exact readout/master consistency and policy version0. The512-row loader
uses one epoch,no shuffle (pre-randomized). Full checkpoint save is bypassed by
the existing opt-in frozen probe branch. Small features only, approximately128MiB.

## Four arms x3 paired seeds,CPU fits after GPU collection

All use ORIGINAL SHARED bias-free two-token contrast on frozen hidden states,
fit-only RMS scaling,Adam lr1e-4,300 updates,16 trajectory minibatches,equal
trajectory weighting,1e-3 displacement penalty,gamma.99. Seeds2026/2027/2028
affect paired minibatch order. V target fixed lambda-return(.95) in EVERY arm.

- td1: Q single-step SARSA throughout.
- mc100_td1: Q MC first100 updates,then single-step200.
- n5_100_td1: Q5-step return first100,then single-step200.
- mc_all: Q MC all300,reference for warmup benefit lost after returning to TD.

Targets are detached and recomputed from pre-update readouts in each minibatch.
No target crosses a trajectory/terminal boundary. This is an OFFLINE
frozen-feature target-learning diagnostic, not equivalent to online RL. V lambda
is held fixed to isolate Q schedule rather than change adaptive gating too.
No clipping is needed to protect policy (policy never updates); all four arms
use same MSE objective. Shared-head interaction is intentionally retained.

Fit metrics/update0,100,300 and small readout snapshots saved. Test used only
atFINAL300,never for early stopping,scaling,hyperparameter search or target
construction. Both V and Q compared with observed MC returns. Evaluate all and
nonterminal states separately. Report3-seed stability and paired episode bootstrap
vs fit constant and td1. Average seeds per episode BEFORE resampling2000 times.

Candidate gate: both V/Q each-seed nonterminal skill>.05 andEV>.02; lower95%
bootstrap improvement vs constant>0; Q paired improvement vs td1 lower95%>0.
Require >=100 nonterminal test episodes and>=10 successes/failures in test.
Four-arm screening,no multiplicity adjustment: evidence is preliminary,not a
paper-grade significance claim. No automatic100-step RL even if gate passes.

## Implementation and verification

New `tools/sapo_target_probe.py`,independent config,tests; additive reward export
in frozen collector; isolated new phase in existing controller. GRPO/V15 and
production RA-SAPO target formulas are unchanged. Old COVA prerequisite docs
remain absent/deleted in the existing working tree; current RA-SAPO specs used.

CPU suite50 tests:49 passed,1 explicitly GPU-only skipped. Tests include exact
current SARSA equivalence,n-step hand calculation,terminal isolation,warmup switch,
detached targets,test-label noninterference,subset exclusions,JSON summary and
config resolution. Syntax/diff checks passed. Controller executes6-update/4-arm
smoke on OLD already-seen features before starting Habitat. Existing two-GPU
collector already passed previous128-run; inspect first real batches again.

## Launch

Background tmux `sapo_target512_0123`,command:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 TMPDIR=/userdata/chenkq/tmp PYTHONPATH=. \
 /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python tools/run_sapo_experiment.py \
 --phase critic-target-probe --config-name ra_sapo_critic_target_probe \
 --steps 64 --save-steps 64 \
 --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/sapo_target512_0123_20260917
```

Generic save-budget parser is used,but diagnostic handler saves NO full model.64 means collection
batches,not policy optimizer steps. Explicit time limits:6h collection,30min CPU
analysis. Anticipated duration2..3h based on prior rollout speed,not guaranteed.

Outputs:controller log at run path plus`.controller.log`,run`train.log`,
`target_analysis.log`,`status.json`,`target_protocol.json`,`target_progress.json`,
`target_fits/` and final`target_probe_report.json`. Source hashes,dirty diff,
resolved config,parquet checksum,feature checksums and child commands recorded.
Normal cleanup stops only owned tracked descendants; previous weights retained.

## Launch confirmation

Started2026-09-17 at12:50UTC. Controller PID3117750,model task PID3120236,
tmux`sapo_target512_0123`. Four-arm six-update math smoke passed,512/512 episode
coverage passed,no old128-ID overlap. Both actor ranks logged
`SAPO_SYNC_PASS version=0`. First real batch completed in76.48s:8 trajectories,
118 states,actual reward arrays saved,policy weight version0 and gradient norm0.
This confirms collection execution only; target comparison results are pending.
