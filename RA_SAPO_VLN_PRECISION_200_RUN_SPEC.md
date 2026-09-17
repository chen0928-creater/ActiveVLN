# VLN precision/readiness RA-SAPO, official350 + 200 new steps

## User request

Replace the near-zero-value experiment with a corrected run initialized from
official350, on physical GPUs0–3 (latest explicit user assignment). Save **both local100 and local200** complete
checkpoints. Train continuously through200, then evaluate100 and200 on the
same official613 IDs. Preserve best V15 step350 and all official model assets.
Do not use or stop other users' processes on GPUs4–7.

The original RA100 experiment was interrupted by request after approximately
86 completed optimizer updates. Its logs are preserved; it had not reached its
only checkpoint save point100. Do not claim it produced a final613 result.

## Root cause and evidence

Original code first computed the two output logits with BF16 weights/matmul,
then cast those logits to FP32 and subtracted. Casting afterwards cannot restore
information lost to BF16 rounding. The two selected output rows in the official
FP32 checkpoint are nearly identical (maximum element difference0.0001220703125).
The old live experiment had about97% exactly-zero V/Q readouts, despite positive
MC returns in many trajectories; about96% of lambda values were near0.8.

This is direct evidence of numerical cancellation and ineffective value readout;
it does not prove every possible optimization/generalization problem is solved.
The global policy gradient being nonzero was not sufficient to validate V/Q.

## Changes (opt-in, no reward or evaluation changes)

1. **FP32 contrast readout.** Keep the existing tied input/output weights
   FP32 as one FSDP2 group (embedding + LM head), preserving parameter sharing.
   Compute
   `hidden.float() @ (W_positive.float()-W_negative.float())` before scaling and
   clipping. Do not subtract two rounded BF16 logits. Boundary hidden states still
   come from the BF16 backbone, but small weight differences survive. The policy
   projection still uses BF16 autocast. No new head, parameter or HF state key.
   The precision head is excluded from reentrant activation checkpointing so
   the separately captured V/Q readouts retain their graph; an explicit gradient
   assertion rejects accidental detachment. Backbone activation offload remains.
2. **Long-horizon lambda range.** Raise the range from[.80,.98] to[.95,1.00]. Keep
   gamma.99 and warmup10/ramp10. At20 transitions, `(gamma*.80)^20=.00943`, while
   `(gamma*.95)^20=.29321`; these are pre-normalization GAE propagation factors,
   not guarantees about normalized advantages or policy improvement.
3. **Previous-training-batch readiness gate.** Raw V/Q consistency is not accuracy.
   Track an EMA of joint V/Q squared error against sampled discounted returns and
   a zero-predictor MSE using completed training batches only. For each new batch,
   freeze `gate=clip((1-EMA_critic_MSE/EMA_zero_MSE)/.25,0,1)` from previous batches.
   With no evidence/zero denominator, gate0. Effective reliability is
   `gate * exp(-consistency_error/(Rmax*tau))`. With gate0, lambda_raw=1, so two
   unlearned agreeing critics cannot shorten credit propagation. EMA decay.95.

Readiness uses sampled training returns as a noisy calibration signal, **not**
true expected V/Q and not evaluation labels. This changes their previous role
from diagnostic-only to controlling lambda; they still do not replace SARSA Q
targets or GAE V targets. State is checkpointed/restored. This is a VLN-specific
extension, not a claim of unmodified SAPO. Fixed SAPO/old RA remain available.

Unchanged: model-only official initialization/fresh optimizer, policy LR1e-6,
one trajectory/task, batch8, old frozen log probabilities and V/Q targets,
two-token exclusion, environment reward, instruction/RGB/action interface,
data sources, full-trajectory boundaries, PPO/value coefficients and613 protocol.

## Tests and launch gates

- CPU suite:29 executed tests, plus one explicitly enabled GPU integration test.
  Includes reproducible BF16 cancellation, FP32 correction, unchanged HF keys and
  policy outputs, fixed-sample value-loss decrease, and refusal to trust zero critics.
- Two-rank GPU/FSDP2 tiny model:8 updates, both ranks report finite gradients and
  fixed-sample loss14.5976→11.0113; run with `tools/sapo_precision_distributed_smoke.py`.
  The follow-up tied-embedding test preserved sharing and reduced loss167.0960→121.5897.
- Real two-step official-model/Habitat smoke: requires complete gradients,
  checkpoint+optimizer save, value zero fraction below.95, and an actual change
  of the two FP32 output rows relative to the official checkpoint. This verifies
  learning mechanics, not held-out navigation performance.
- Formal run requires matching source hashes and matching config identity.

Configuration: `examples/vlnce/ra_sapo_vln_precision.yaml`.
Actual trainer save key is `trainer.save_steps=[100,200]` (not the historical
unused `checkpoint_save_steps` field); controller sets both explicitly and
keeps two full checkpoints. Evaluation loads only after training finishes.

Run in tmux with project PYTHONPATH and `CUDA_VISIBLE_DEVICES=0,1,2,3`:

```
/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python -u tools/run_sapo_experiment.py \
  --phase smoke --config-name ra_sapo_vln_precision --steps 200 --save-steps 100,200 \
  --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/ra_sapo_precision_smoke_0123_20260916c

/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python -u tools/run_sapo_experiment.py \
  --phase train-eval --config-name ra_sapo_vln_precision --steps 200 --save-steps 100,200 \
  --smoke-proof <PASSED_SMOKE_DIRECTORY>/SMOKE_PASS.json \
  --run-dir <NEW_FORMAL_DIRECTORY>
```

## Latest verification / availability

The first precision smoke rejected untied-only handling because the real Qwen
checkpoint declares tied embeddings. The second caught a reference-model
CPU-offload state-loading incompatibility before training. The corrected design
keeps the frozen reference's original layout (its V/Q are unused); only the actor
gets the joint embedding/head FP32 group. CPU tests cover this reference path.
Real-model GPU revalidation passed after this last fix on0–3.

At2026-09-16 15:42 UTC, physical4–7 were occupied by another user's distributed
job (`lizhengyang`, PIDs1925925–1925928, about51–58GB/card). No process of theirs
was stopped. Do not claim the corrected200-step run has started until its own
controller and first real update are verified. The user subsequently explicitly
authorized0–3; all four were empty at15:45 UTC. The new two-step smoke uses0/1
for Habitat and2/3 for the model;4–7 are untouched.

At15:50 UTC, `ra_sapo_precision_smoke_0123_20260916c` passed both real optimizer
updates and full model/optimizer/HF save. Both V/Q exact-zero fractions were0.
The maximum change in the FP32 value-row contrast was4.004687070846558e-6.
Step2 gradient norm5.23465, V loss.0800832, Q loss.0107342. Readiness gate
was only.0003746: this verifies numerical learning mechanics, not mature critics
or improved navigation SR. Proof: that directory's `SMOKE_PASS.json`.

Formal run launched in tmux `ra_sapo_precision_200_0123`, initialized independently
from official350 (not from the smoke checkpoint). Directory:
`/userdata/chenkq/rae_vln/logs/activevln_sapo/ra_sapo_precision_official350_200step_0123_20260916`.
Controller log is the same absolute path plus `.controller.log`;
training log is `train.log` inside the directory. Its `status.json` and
`checkpoints/sapo_updates.jsonl` are the live evidence of stage and actual updates.
The formal run completed update1 and entered step2: gradient norm2.427843,
V loss.0836177, Q loss.0124767, both exact-zero fractions0. Controller PID1936990,
training parent PID1939363. Readiness starts at0 as intended. No evaluation result
is available yet; do not infer SR from these training-mechanics checks.

## Interpreting the run

Inspect V/Q zero fraction, magnitude/variance, MC error vs zero, readiness gate,
lambda distribution, positive-return trajectories, finite losses and head updates.
The gate may correctly remain zero while critics are immature: then lambda_raw1
is the safe fallback, not evidence that adaptation is working. Do not claim
adaptive gains unless the gate becomes active and matched fixed-lambda controls
support them. SR/SPL at100 and200, matched613, decide empirical navigation value.

No promise of improved SR, generalization or publishability is made by these fixes.
