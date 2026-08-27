# Evidence-Adaptive Lifecycle V12 — run specification

## Purpose

V12 keeps the empirically fast V6/V11 acquisition pipeline and fixes one
specific late-stage failure of strict gradient projection: a noisy or vanishing
success-GRPO gradient must not permanently veto useful structural credit.

The experiment starts from the same SFT checkpoint and runs 350 optimizer steps.
It evaluates the fixed stratified R2R val-unseen 613 subset with the official
ActiveVLN sampling protocol every 50 steps. Dataset, reward, PPO hyperparameters,
rollout budget, Frontier, RBS/AMR, Route-CVaR, and lifecycle rules are unchanged
from V11.

## Algorithm

For one current-policy group with success fraction `p=K/4`, define task
comparison information

```text
B(K) = 4 p (1-p)
```

so `K=0/4 -> 0`, `K=1/3 -> 0.75`, and `K=2 -> 1`. A group counts only when it
has active actor tokens and nonzero task advantage. For the exact optimizer
mini-batch, sum this information across ranks as `I`, then compute

```text
rho_task = I / (I + 1)
```

The task and structural objectives are still differentiated in two exact PPO
passes. If their gradients conflict, V12 removes only `rho_task` of the
opposing structural component. Thus strong current task evidence behaves close
to strict projection, while `I=0` preserves structural learning instead of
silently deleting it.

If the historical Route-CVaR constraint has a positive violation, projection
reliability is forced to one for that optimizer mini-batch. Retention evidence
therefore remains a hard safety veto.

The structural norm is no longer bounded by the instantaneous task norm. It is
bounded by the existing actor `grad_clip=1.0`, and the final combined gradient
is clipped by the same official optimizer rule immediately before `step()`.
Token-level structural advantages retain their existing absolute RMS and
task-relative RMS guards. No new reward coefficient, delay, or step threshold
is introduced.

## Lifecycle kept unchanged

- `K=0`: recovery/AMR path; no manufactured structural actor loss.
- `K=1/2`: pure task acquisition; structural segments are diagnostic only.
- `K=3`: only success-discriminative milestones may add structural credit.
- `K=4`: centered physical-action efficiency at matched milestones.
- `goal_entry`: diagnostic terminal bridge; success still requires correct STOP.
- replay prefix: physical/context replay only and always excluded from policy loss.

## Distributed and failure-safety invariants

- Task information is carried per row and summed for the exact FSDP optimizer
  mini-batch; one half-batch cannot borrow confidence from another.
- Structural activation is decided per optimizer mini-batch with a rank-global
  MAX. An empty half-batch skips the second pass instead of failing mid-run.
- Route-CVaR violation is a rank-global OR before gradient composition.
- CPU local-shard gradient snapshots avoid a model-sized extra GPU allocation.
- Historical `project` mode is retained unchanged for reproducibility.

## Fixed run configuration

```text
train source: SFT
optimizer steps: 350
seed: 2026
rollout group size: 4
normal groups/logical step: 8
rollout action budget: 60
max sample attempts: 2 total (initial sample plus at most one retry)
validation: fixed stratified val-unseen 613
validation protocol: official ActiveVLN sampling
validation cadence: every 50 optimizer steps
checkpoint policy: controller keeps validated best plus the current resumable state
physical Habitat GPUs: 1,2
physical trainer/eval-vLLM GPUs: 3,4
```

## Evidence recorded for later analysis

Every optimizer step records, in addition to existing V11 evidence:

- effective task information and informative group count;
- full-batch and exact-mini-batch task reliability;
- raw task/structural norms, dot product, and cosine;
- full versus applied projection coefficient;
- retained structural conflict fraction;
- independent structural norm scale;
- whether Route-CVaR forced strict protection;
- per-layer gradient cosine at the existing cadence;
- K0–K4 lifecycle counts, structural actor tokens, simulator actions, and RBS source.

The run is an experimental test, not a guarantee of monotonic unseen SR. Its
decisive comparison is whether it preserves V6-like early acquisition while
avoiding the strict-projection late suppression visible in V7/V11 diagnostics.

## Launcher

```bash
bash scripts/run_activevln_evidence_adaptive_lifecycle_v12_350_controller.sh
```
