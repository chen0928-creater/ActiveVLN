# Shared-encoder residual outcome transport: exploratory online experiment

## Latest user decision

Stop independentMC; focus on the new architecture. The pending sequential
`run_after_indmc.py` script is NOT launched. IndependentMC retry was terminated
through its owner controller PID3486349 on2026-09-17 18:06UTC; owned children
cleaned up, GPUs0123 verified empty. Original10step smoke checkpoint/logs remain.
No independentMC formal100 or613 evaluation completed. Other users'4–7 untouched.

## Architecture actually implemented

One Qwen2.5-VL backbone produces pre-action/post-action features, detached for
critic losses in this experiment. One shared16-wide task-value encoder e maps
both features. Distinct state head and action-conditioned residual head:

    xV=e(hV), xQ=e(hQ)
    lV=gV(xV)
    lQ=lV+center(gA(xV,xQ-xV))
    pV=softmax(mask(lV)), pQ=softmax(mask(lQ))

This shares representation without tying finalV/Q maps. It is NOT a causal-effect
estimator: hQ includes the chosen action text but not the next environment frame.
Shared-latent difference is not a measured world-state change.

Support: FAIL plus41remaining-decision-turn bins x6terminal-reward bins. Preserve
actual distance-weighted reward in[0,15] through interpolated atom labels and
gamma0.99 perdecision turn. Fixed horizon mask uses current position only, never
observed future termination length. Terminal turns supervised directly; no
transport across terminal/padding. Reward/benchmark protocol unchanged.

Critic loss: meanV/Q outcome cross-entropy + expected-return normalized MSE
+0.1 KL(stopgrad(Shift(nextV))||currentQ), plus1e-3 deviation regularization.
Transport is a sampled Bellman target, not an exact stochastic transition identity.
Heads use freshAdam lr1e-4, gradient norm clip1, equal-episode weighting and
explicit cross-rank gradient averaging. Policy uses PPO lr1e-6, fixedGAE0.95.
Q affects learnedV via shared encoder/state-base gradients; it does not directly
replace policy advantages by Q-V. This is distinct from the prior independent heads.

**Not enabled**: critic gradients into Qwen upper layers, conflict projection,
JS-based adaptive lambda. No claim that consistency implies calibration or that
gradient projection ensures navigation improvement. Those require separate tests.
PPO is retained as a controlled policy update mechanism, not claimed as novelty.

## Evidence / limitations

Cached512 exploratory screen,7arms x3seeds x300updates,CPU only. Compared independent
scalarMC, independent categoricalMC/transport, residualMC/transport, state-only
residual and detached-state-base residual. Includes shuffled post-action feature
negative control (off-manifold, not a counterfactual navigation test).

Residual transport Vskill0.64%, Qskill2.66%, versus independentMC3.39%/9.30%.
Its Q beats state-only residual but does not yet beat independent categorical
transport. TemporalJS vsQerror correlation about-0.13: does NOT justify adapting
lambda. These512 were already inspected; not fresh confirmatory data.

The new100step online run is explicitly USER-REQUESTED EXPLORATION, not a
screen-passing winner or a promised SR improvement. Use seed2026, never best seed.
Frozencritic weights trained on384FIT IDs only initialize the heads; official350
initializes navigation backbone. Pretraining300updates already includes transport
warmup; online transport is active from the first update.

## Safety and run

Source branch: `.sapo_residual_online_20260917` (independent source-only copy).
Model/data/env originals preserved. Fixed the prior JSONL metric filter to retain
`selected_critic/` fields; prior10steps did update/save heads, but its checker failed
on missing persisted metrics. Added regression test for the logging prefix.

CPU tests, two-process CPU replica/reload checks, then real10step smoke with
policy/head update checks, lifecycle synchronization and fresh-process HF+head
reload. Only a passed matching smoke allows100formal steps from official350
(fresh policy optimizer, NOT continuing smoke). Save local100 and same613 eval.
No deletion of old weights and no automatic retries of failed long jobs.

GPU0123 only:0,1Habitat;2,3model. Controllers CPU-only. tmux:
`sapo_residual100_20260917`. Run:
`/userdata/chenkq/rae_vln/logs/activevln_sapo/residual_official350_100_0123_20260917`.
Parent log is same path plus`.controller.log`.

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/.sapo_residual_online_20260917
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
 tools/auto_selected_handoff.py \
 --report-root /userdata/chenkq/rae_vln/logs/activevln_sapo/cvt_ablations_0123_20260917 \
 --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/residual_official350_100_0123_20260917 \
 --user-requested-exploratory-arm residual_transport \
 --exploratory-critic-checkpoint /userdata/chenkq/rae_vln/logs/activevln_sapo/residual_shared_probe_20260917/residual_transport_seed2026.pt
```

Expected roughly5hours;08:00Beijing is a target not a guarantee. Retain final
checkpoint regardless of result. Status/protocol/commands/source snapshots and
hashes saved in run directory; final result.json/REPORT.md showSR/SPL vs official.

Background context checked against primary sources:
- SAPO retains PPO objectives: https://arxiv.org/abs/2608.19842
- PPG investigates representation sharing versus objective interference:
  https://proceedings.mlr.press/v139/cobbe21a.html
Neither source establishes novelty or efficacy of this proposed VLN variant.
