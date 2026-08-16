# Persistent Moving-Frontier + Route-CVaR GRPO v6

## Evidence behind the change

The historical fast run gained 6.8 SR points on its fixed-500 proxy by step 50.
Its first 20 steps were eight Uniform groups. In steps 21--50, two directed
Frontier groups plus coverage concentrated training on B0/B1; only about 2.5%
of final accepted groups were RBS. The speed therefore came from persistent
capability-boundary curriculum pressure, not from recovery replay.

That controller later stayed concentrated on short/easy trajectories. This is
consistent with the observed proxy/full-evaluation gap and the later B1/B3
regression. V5 over-corrected: its conservative gate could turn every directed
slot off, reducing the algorithm to almost Uniform GRPO.

## Frozen training and evaluation protocol

- Start from the official SFT checkpoint with the official 350-step schedule.
- Batch: 8 unique initial groups, 4 rollouts per group.
- PPO/GRPO, learning rate, reward, temperature, turn/action budgets and normal
  retry policy are unchanged.
- Validation every 50 steps on the fixed stratified 613 val-unseen episodes,
  using the official ActiveVLN evaluator, temperature 0.2, top-p 0.8, 120 turns
  and 16 chunks.
- Keep the best official-613 checkpoint and the current resumable checkpoint;
  prune other evaluated checkpoints only after successful evaluation.

## Moving acquisition boundary

1. Steps 1--20 are exactly 8 Uniform groups.
2. From step 21, one Main Frontier group is mandatory; it never falls back to
   zero interventions. The frozen training-log prior starts Main at B1.
3. Every 10 optimizer steps, use the latest 50 steps of normal initial groups.
   Score each length bin with successful positive-advantage-squared energy per
   executed simulator action and per sampled model token. K=0 and K=4 remain
   zero-valued observations in the bootstrap.
4. Main can move only one adjacent bin per transition and requires two
   consecutive controller decisions. Cooldown is 10 steps.
5. B0 cannot regain Main while B1 is evidenced and its 0/4 rate is at most
   55%. This directly blocks the historical short-bin lock-in.
6. A second, harder Probe replaces one Uniform group only when it has at least
   8 groups, at least 2 mixed groups, at least 75% of Main's mean two-resource
   efficiency and bootstrap readiness probability at least 0.70.
7. Layout is therefore `7U+1 Main` or `6U+1 Main+1 Probe`, never `8U` after
   warmup and never more than two directed initial groups.
8. Navigation AMR/RBS may independently replace at most one retry group.
   Completion-RBS is disabled. Strict physical/context replay validation and
   replay-prefix policy-loss masking remain mandatory.

## Behavioral gradient

- Successful normal current-policy routes populate a 24-entry, scene-diverse
  anchor memory. Initial 0/4 groups rescued only by retry cannot become anchors.
- The anchor mask contains current-policy action tokens only. Prompt,
  observation, replay-prefix and non-action tokens have loss zero.
- The worst 20% action-token likelihood drift beyond 0.02 nat produces a real
  Route-CVaR Lagrangian backward. Its dual coefficient adapts in `[0, 0.20]`.
- Anchors are collected during steps 1--20, but the constraint coefficient is
  zero until step 21 so the previously observed fast start is not suppressed.
- Anchor context is capped at 2400 tokens to bound H800 activation memory.
- The old aggregate Frontier-gradient projection is disabled because it cannot
  protect 4/4 capabilities whose success-only GRPO gradient is zero.

## Evidence retained for deeper revisions

- `rollout.jsonl`: per-group K, rewards, actions/tokens and AMR provenance.
- `length_frontier.jsonl`: per-bin costs, joint efficiency bootstrap, Main,
  Probe, transition counters and realized 6+2/7+1 composition.
- `pac_mechanism.jsonl`: route-anchor source, masks, drift tail, violation,
  effective dual coefficient and rejected-over-context candidates.
- Actor logs: PG loss, advantage/update energy, entropy, PPO KL, clip fraction,
  gradient norm, Route-CVaR loss and tail-token count.
- Every 50-step recovery checkpoint includes model, optimizer, scheduler/extra
  state, sampler queues/RNG, moving Frontier history, AMR buffers and anchors.

Launch:

```bash
bash scripts/run_activevln_moving_anchor_v6_350_controller.sh
```
