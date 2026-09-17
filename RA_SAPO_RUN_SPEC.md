# RA-SAPO: official RL350 + 100 new VLN steps

## Scope and status

User-authorized devices: **4,5,6,7** (latest request supersedes 0,1,2,3).
Habitat uses physical4/5; training and evaluation model workers use physical6/7.
Do not stop or modify another user's processes on physical0–3.

This is an independent opt-in branch. Existing GRPO/V15 entrypoints, rewards,
datasets and evaluator source are not replaced. No SFT, expert trajectories,
replay, GPT judge, preference data or independent critic is added.

Initialization is model-only from
`/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000`.
The optimizer is fresh; local steps1–100 are not an exact optimizer continuation
of the authors' training. Official weights and the protected best V15 step350
remain read-only. A smoke checkpoint is never used to initialize the formal run.

## Repository audit

| Component | Actual path / contract |
| --- | --- |
| Entrypoint | `verl/trainer/main_ppo.py`, Hydra + Ray |
| Trainer | `verl/trainer/ppo/ray_trainer.py`, whole-trajectory driver batch |
| Rollout | `verl/workers/agent/parallel_env_vlnce.py::agent_rollout_loop` |
| Environment | `ParallelVlnceEnv` → `BatchEnvClient.step_batch` → `vlnce_server/env.py` |
| Input | Instruction prompt, successive RGB/user observations and assistant action chunks |
| Action spans | Full multimodal token positions, start-inclusive/end-exclusive, one row per trajectory |
| Reward | Existing distance-weighted terminal success, base15, ndtw0, format0 |
| Done | Existing environment terminal signals; distinguish STOP failure, success, horizon truncation |
| Baseline grouping | GRPO4 trajectories/task, existing dynamic retries unchanged |
| SAPO grouping | One trajectory/task, 8 tasks/update; no retries, expert warmup or RBS |
| Old policy | `fsdp_workers.compute_log_prob`, frozen log probabilities and V/Q |
| Forward/update | `verl/workers/actor/sapo_actor.py`; existing actor is unchanged by default |
| Reference | Frozen official initialization; same restricted action vocabulary; beta0 logs KL only |
| Evaluation | Existing `eval/vlnce/eval_vlnce.py`, fixed613 episode IDs, generation seed2026 |

The existing GT-length-based training action budget is retained; no additional
GT state/action supervision is introduced. Training uses existing max-turn/
step rules, not the evaluation-only rotation-stop heuristic. All final training
horizons are treated as finite-horizon terminals, explicitly labelled rather
than silently bootstrapped across episodes.

## Value readouts and frozen targets

Two existing unused output vocabulary slots151665/151666 are verified against
the official tokenizer (maximum used ID151664) and model vocabulary151936.
No vocabulary resize or separate scalar head is used. These IDs are forbidden
in generated actions and are removed from the policy/reference softmax and
entropy normalization; their raw logits still receive V/Q regression gradients.

`readout = 15 * clip((logit151665 - logit151666) / 5, -1, 1)`.
V is read at `action_start - 1`; Q at `action_end - 1`, before any next observation.
Causal attention prevents access to future observations, even when the whole
trajectory is evaluated in one forward pass.

For frozen old predictions, gamma=.99:

```
delta[t] = r[t] + gamma*(1-done[t])*V_old[t+1] - V_old[t]
e[t] = abs(Q_old[t] - (r[t] + gamma*(1-done[t])*V_old[t+1]))
reliability[t] = exp(-(e[t]/(Rmax+1e-6)) / tau)
lambda_raw[t] = lambda_min + (1-reliability[t])*(lambda_max-lambda_min)
alpha = clip((global_step - warmup_steps)/ramp_steps, 0, 1)
lambda[t] = (1-alpha)*lambda_base + alpha*lambda_raw[t]
A[t] = delta[t] + gamma*lambda[t]*(1-done[t])*A[t+1]
targetV[t] = V_old[t] + A[t]
targetQ[t] = r[t] + gamma*(1-done[t])*Q_old[t+1]
```

Formal settings: lambda_base=.95, range[.80,.98], tau=.5, warmup10/ramp10.
Fixed SAPO uses lambda_base everywhere and otherwise the same code/config.
Targets, reliability and advantages are detached float32. Normalize advantages
over all valid turns in the logical batch, before worker minibatching; broadcast
only to action tokens. Never use Q−V as the policy advantage.

PPO clip=.2, normalized clipped V/Q regression, coefficients .5/.5, one joint
backward/optimizer update, LR1e-6 inherited from the baseline. Environment
rewards are unchanged and bounded by15; observed discounted returns are checked
against that bound. MC returns are diagnostics only, not training targets.

## VLN-specific implementation adaptations

- Chronological action spans account for expanded image tokens and padding.
- Whole trajectories are sliced using this repository's real `DataProto` API;
  tensor and multimodal metadata remain aligned.
- Only trailing masked padding is trimmed. No RGB/history observation is removed.
- Policy logits are scored in checkpointed chunks to reduce memory overhead.
- Full training and optimizer checkpoints include SAPO config, local step and
  cumulative environment episodes/turns/actions; resume rejects config mismatch.
- vLLM V0 is explicit for the reserved-token processor; non-chunked prefill budget
  is32768, matching the existing context size. This is a runtime compatibility
  adaptation, not a reward/context-length change. V0 may disable multimodal
  prefix caching. Historical results from other backends are not bitwise controls.
- Evaluation uses a localhost proxy solely to insert the reserved-token hard
  mask. The evaluator, episode list, seeds and sampling settings are unchanged.

Reliability is **critic consistency**, not verified critic accuracy. Correlation
with MC prediction error and sign disagreement must be inspected; consistency
alone does not demonstrate generalization or justify a paper claim.

## Configs, tests and launch

Entrypoints: `examples/vlnce/grpo_current.yaml`, `sapo_fixed.yaml`, `ra_sapo.yaml`.
`algorithm=grpo|sapo|ra_sapo` selects the branch. A frozen base YAML snapshot
avoids modifying the old baseline and Hydra's nested-searchpath restriction.

```
CUDA_VISIBLE_DEVICES='' /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
  -m unittest discover -s tests/trainer -p 'test_sapo*.py' -v
```

22 CPU tests cover GAE, SARSA, masking, boundaries, detached targets, warmup/ramp,
normalization, GRPO regression, actual DataProto slicing and the real SAPO actor's
forward/target/joint backward/update using a tiny causal model.
An additional explicitly enabled GPU test (`SAPO_GPU_TEST=1`, one authorized GPU)
checks the real CPU-driver-batch → GPU-actor contract, including multimodal tensors.

Two-step GPU smoke: batch2, warmup1/ramp1, fixed-lambda step1 and adaptive step2,
full checkpoint save. All other model/reward/context settings remain formal.
Smoke must complete real nonzero-gradient updates and save model/optimizer,
not merely return from model loading. Formal source hashes must match the smoke.

Run inside tmux with `CUDA_VISIBLE_DEVICES=4,5,6,7` and project PYTHONPATH:

```
/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python -u tools/run_sapo_experiment.py \
  --phase smoke --run-dir <NEW_SMOKE_DIRECTORY>
/userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python -u tools/run_sapo_experiment.py \
  --phase train-eval --run-dir <NEW_FORMAL_DIRECTORY> \
  --smoke-proof <NEW_SMOKE_DIRECTORY>/SMOKE_PASS.json
```

Formal run stops at100, saves complete local100, then performs official613 with
16 chunks. No automatic checkpoint pruning. Controller failure preserves logs
and checkpoints; cleanup is restricted to its own child processes.

Artifacts per run: `resolved_config.yaml`, `source_sha256.json`, working-tree
diff, exact commands/PIDs, `status.json`, `train.log`, `checkpoints/sapo_diagnostics.jsonl`,
`checkpoints/sapo_updates.jsonl`, checkpoint state, and `eval613/metrics.json`.
The status file—not a launch message—is authoritative for whether training or
evaluation has actually completed.

## Fix history

- First smoke stopped before updates: V0 prefill budget24576 < context32768.
  Corrected only the SAPO execution config to32768.
- Second smoke completed rollout then stopped at missing `DataProto.split`.
  Replaced all three sites with validated row slicing and added actor integration tests.
- Third smoke completed rollout, old/reference forward and target construction,
  then exposed the worker's CPU-input contract at actor update. Added per-microbatch
  device transfer and GPU-resident loss accumulators; the dedicated GPU test passes.
- These failed smokes do not establish performance. Success still requires
  the GPU end-to-end gate and the subsequent fixed613 evaluation.
