# Task-Primary Capability-Lifecycle GRPO V11

## Why this run exists

The controlled logs show two different regimes rather than one universally
useful auxiliary objective:

- V6 learned quickly from the persistent moving capability Frontier: on the
  frozen official-613 proxy it rose from 36.54 SR at step0 to 43.23 at step50.
- Applying the old structural objective from SFT changed the first 20 Uniform
  steps themselves and produced many more 0/4 retries; V10 reached only 39.15
  SR at step50.
- On the matched late step350-to400 fork, structural credit was useful:
  50.41 SR versus 47.47 for the no-structural control.

V11 therefore does not use a hand-written delay. Current group outcome `K`
selects the learning phase automatically.

## Method

### 1. Task-primary moving acquisition Frontier

- Steps 1--20 retain the original eight-Uniform warmup.
- From step21, V6's adjacent persistent Main/optional Probe Frontier is active.
- Frontier movement reads only successful positive **task-GRPO** advantage
  energy per simulator action and sampled token.
- Structural energy cannot select or promote the data on which it is trained.
- Navigation AMR/RBS remains capped at one retry replacement; Completion-RBS
  remains disabled.

### 2. Capability lifecycle without a manual switch step

For each current-policy group of four:

| Current task successes | Phase | Update |
|---:|---|---|
| 0/4 | recover | official retry/AMR only; no structural loss |
| 1/4 or 2/4 | acquire | pure official task GRPO |
| 3/4 | consolidate | task GRPO plus success-discriminative structural efficiency |
| 4/4 | retain/refine | centered structural efficiency when branches differ |

`goal_entry` is diagnostic, never a surrogate success target. A terminal
segment is credited only after an actual successful STOP. Structural cost is
the number of Habitat simulator actions, not the number of language-model
decision turns.

### 3. Exact task-primary gradient composition

The actor performs two sequential PPO passes over the same on-policy batch:

1. `g_primary`: official task-GRPO plus the existing Route-CVaR behavioral
   constraint;
2. `g_struct`: lifecycle structural advantage only.

The local FSDP shards of `g_primary` are snapshotted on CPU. Globally reduced
dot products and norms then enforce:

```text
||g_struct|| <= ||g_primary||

if <g_primary, g_struct> < 0:
    project only g_struct onto the g_primary half-space

optimizer gradient = g_primary + repaired(g_struct)
```

The task/retention gradient is never projected or weakened. PPO clipping is
computed separately for both terms, avoiding the invalid assumption that a
single clipped loss can later be decomposed linearly.

Because lifecycle structural credit is sparse, ranks first synchronize one
nonzero flag per micro-batch. A micro-batch is skipped in the second pass only
when its structural advantage is exactly zero on every rank. The loss divisor
and optimizer gradient are unchanged; this removes zero-gradient FSDP model
passes without changing the method.

## Frozen protocol

- Start: official ActiveVLN SFT checkpoint.
- Schedule: 350 optimizer steps; group size 4; batch size 8.
- Reward, LR, PPO/GRPO clipping, generation temperature, action/turn budgets,
  retries, and AMR selection remain unchanged from V6.
- Replay restores physical state and model history together; replay-prefix
  tokens remain excluded from every policy loss, including structural loss.
- Evaluation: the frozen stratified 613 R2R val-unseen episodes, official
  ActiveVLN evaluator, 16 chunks, generation seed 2026, every 50 steps.
- Checkpoint rank: SR, then SPL, then lower final distance. After each valid
  evaluation retain best+current; at completion retain only the best fully
  resumable state.
- Physical GPUs: Habitat 1,2; trainer/evaluation vLLM 3,4.

## Evidence saved for the next algorithm revision

- `rollout.jsonl`: group K, source, retries, simulator actions and token cost.
- `length_frontier.jsonl`: task-only Main/Probe decisions and per-bin evidence.
- `structural_milestone_evidence.jsonl`: lifecycle phase, goal-entry rejection,
  success discrimination, segment turns/actions and credited tokens.
- `structural_gradient_evidence.jsonl`: exact primary/structural norms, dot,
  cosine, conflict rate, norm cap, projection and per-block cosine.
- `pac_mechanism.jsonl`: Route-CVaR drift, violations and anchor coverage.
- Full recovery state every 50 steps: model, optimizer, scheduler/extra state,
  sampler/RNG, Frontier, AMR and anchor memory.

## Launch

```bash
bash scripts/run_activevln_task_primary_lifecycle_v11_350_controller.sh
```

The controller first runs a six-step end-to-end smoke test and refuses to
start the formal run unless AMR replay, resumable state, Route-CVaR, structural
gradient activity, finite gradients, and post-projection primary alignment all
pass.
