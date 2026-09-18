# Fresh RCVT official350 +100, fixed613

User requested implementation from `RCVT_Codex_Implementation_Spec.md`, with justified practical corrections allowed, and +100 training on GPUs0123. Earlier independent-MC was explicitly cancelled and is NOT restarted.

## Isolated implementation

Source: `.sapo_rcvt_online_20260918/` (copied source-only from the completed residual experiment; data remains a symlink). Previous sources, runs, official350, bestV15 and all existing weights remain untouched.

- `verl/workers/actor/rcvt_critic.py`: fresh deterministic seed2026 width32 RMS-normalized projector, static1% success prior, separate V logits and action-residual Q with detached V base. Equal-episode CE + .1 frozen-old-V transport KL + .25 normalized mean MSE. FP32 replicated head, Adam1e-4 and clip1; never synchronized into vLLM.
- `verl/workers/actor/rcvt_capture.py`: generic LM-head input capture; V=start-1, Q=end-1. No two-token readout, dtype conversion, or extra FP32 FSDP group. Captured graph released per microbatch.
- `verl/trainer/ppo/rcvt.py`: previous-batch pre-update calibration, EMA.95 against zero and historical mean, min10batches, fullskill.20. Veff=gV, lambda=(1-g)*.95+g*(.98-agreement*.08), normalized JS/log2 with tau.25. rho=.05g scales critic branch only.
- `sapo_actor.py`, `sapo.py`, `ray_trainer.py`: opt-in integration, frozen old outcome distributions, separate head optimizer, readiness committed only after actor update and before checkpoint save, diagnostic JSONL.
- `fsdp_workers.py`, `sapo_precision.py`, `activation_offload.py`: retain safe FSDP reshard-before-device-transfer and representative weight checks without vocabulary-value precision group. Existing GRPO/SAPO paths retain defaults.
- `examples/vlnce/rcvt.yaml`: named fresh-run config; unchanged actor LR/clip/KL/entropy, no reward shaping or extra rollout.
- `tools/run_rcvt_experiment.py`: bounded tests → real10 smoke → fresh100 → same613 supervisor. `run_sapo_experiment.py` retains rollout/sync/checkpoint/eval path; `check_sapo_checkpoint_probe.py` additionally checks real FSDP critic-only gradient norms at rho0/.05/.1, without optimizer updates.

## Train-only preflight

Previous residual training logs contain13290 valid turns, zero nonterminal rewards,395 positive terminal rewards spanning0.0908697..14.797452. Therefore reward_bins=6 is fixed before training. No validation labels were consulted. Seven `unexpected format.` terminations were misnamed environment_failure in old diagnostics: RCVT labels these invalid_action_failure, preserving the existing zero return. Actual simulator failure/timeout fails closed rather than becoming a failed navigation example.

## Tests / acceptance

CPU suite:55 tests,54pass/1existingCUDA-onlyskip. Two-rank Gloo actual-actor/head test passed, including synchronized replicated critic updates and serialization. Full CUDA lifecycle evidence remains mandatory before formal100. The real10 smoke cannot naturally open readiness (min10 prior completed batches), so a separate reload diagnostic forcibly probes rho0/.05/.1 without any optimizer step; this is not represented as naturally learned readiness.

Checkpoint reload compares actual RGB policy logprobs and V/Q, action/next-observation causal boundaries, critic tensors/optimizer step, readiness step. Formal starts again from official350 with fresh actor optimizer, critic, critic optimizer and readiness; never from smoke.

## Execution

cwd: `.sapo_rcvt_online_20260918`

```bash
CUDA_VISIBLE_DEVICES='' /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python tools/run_rcvt_experiment.py --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_official350_100_0123_20260918 --formal100
```

tmux: `rcvt100_20260918`. Controller log: `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_official350_100_0123_20260918.controller.log`.

GPU0,1: Habitat; GPU2,3: two-rank policy. Foreign occupied devices cause refusal, never termination. CPU supervisor bounds smoke to90min and formal+613 to8hours. Source fingerprints prevent modifying validated sources during the run. Environment unchanged, no installations, all artifacts under `/userdata/chenkq`.

## Explicit limitations / adjustments

- This is a single-seed pilot; no performance or novelty guarantee. A closed readiness gate is a valid diagnostic result, not permission to force it open during training.
- Clock-prior prediction error is logged, but not used as an additional readiness condition, following the detailed spec formula. RMS/stateless normalization and fresh heads replace the earlier cached-feature pretrained critic.
- rho is a chain-rule gradient multiplier, NOT a parameter-gradient norm bound or conflict projection. Hidden-interface gradient norm/cosine are logged; real FSDP parameter-gradient tests establish connectivity and scaling only.
- Infrastructure failures stop explicitly instead of automatic resampling. This avoids silent sample dropping or distributed batch mismatch.
- Legacy independent-MC remains stopped per user's latest explicit cancellation, despite the older spec saying to finish it.
- Old AGENTS prerequisite COVA docs/scripts are deleted/missing in the existing worktree; they were not reconstructed. Current checked training code and the supplied RCVT spec govern this opt-in experiment.
