# Moving-Anchor V6.1: step350 to step450 continuation

This is a continuation of the existing V6.1 run, not a new run from model-only
weights. It resumes the complete `global_step_350` state and evaluates the same
fixed stratified 613 val-unseen episodes at steps 400 and 450.

## Frozen continuation contract

- Resume model, AdamW optimizer, constant LR scheduler, dataloader/sampler RNG,
  Moving-Frontier history, AMR buffers, and Route-CVaR anchor memory.
- Keep LR at the restored `1e-6`; no optimizer reinitialization or warmup.
- Keep all V6.1 method, reward, rollout, action/turn budget, batch, and seed
  settings unchanged.
- Continue within the same 4000-episode shuffled-once training epoch. With
  batch size 8, step450 is before the 500-step epoch boundary.
- Evaluate with the existing fixed episode-ID file, official ActiveVLN
  evaluator, 613 episodes, 16 chunks, seed 2026, temperature 0.2, top-p 0.8,
  and max-turns 120.
- After each successful evaluation, retain the best checkpoint and the current
  resumable checkpoint. At step450 retain only the best evaluated checkpoint.
- Checkpoint ranking remains `(SR, SPL, -distance_to_goal)`.

## Launch

```bash
bash scripts/run_activevln_moving_anchor_v6_350_to450_controller.sh
```
