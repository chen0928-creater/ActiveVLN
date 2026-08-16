# Reference-Gated Persistent Moving-Frontier + Stratified Route-CVaR GRPO v6.1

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
3. Every 10 optimizer steps, use the latest 50 steps of **Uniform/reference
   rows only** to decide movement. Directed Main/Probe rows still train the
   actor and are logged, but cannot narrow their own confidence interval or
   vote to keep themselves selected.
4. Main can move only to its immediate neighbor. Promotion requires both:
   the current bin is mature (`R>=0.50` and its successful tail dominates by
   at least 0.03), and the immediately harder bin is mixed, has `q0<=0.55`,
   has at least 75% of Main's two-resource efficiency, and passes bootstrap
   readiness probability 0.70 for two consecutive controller windows.
5. A distant high-energy bucket cannot cause Main to skip an intermediate
   capability. Rollback requires the current bin to collapse relative to the
   previous bin for three consecutive windows. Promotion and rollback use
   separate counters; cooldown is 10 steps.
6. A second, adjacent harder Probe replaces one Uniform group only when that
   same reference-side learnability test passes. Absolute directed energy is
   diagnostic, not a transition control signal.
7. Layout is therefore `7U+1 Main` or `6U+1 Main+1 Probe`, never `8U` after
   warmup and never more than two directed initial groups.
8. Navigation AMR/RBS may independently replace at most one retry group.
   Completion-RBS is disabled. Strict physical/context replay validation and
   replay-prefix policy-loss masking remain mandatory.

## Behavioral gradient

- Successful normal current-policy routes populate a 24-entry, scene-diverse
  anchor memory. Four durable positions are reserved for each of B0--B4 and
  four remain adaptive. Initial 0/4 groups rescued only by retry cannot become
  anchors.
- Under-covered bins are filled first. Eviction is allowed only from a bin
  above its reserved floor, retains high-drift/history-confirmed routes, and
  never evicts an anchor merely because the guard has already checked it.
- The anchor mask contains current-policy action tokens only. Prompt,
  observation, replay-prefix and non-action tokens have loss zero.
- An anchor must be at least 5 optimizer steps old before it can be checked, so
  the guard never compares the current policy against a route saved in the
  same update. Every populated length bin is checked at least once per five
  steps; remaining checks target the bin with the highest drift EMA.
- Within the selected historical route, the worst 20% action-token likelihood
  drift beyond 0.02 nat produces a real Route-CVaR Lagrangian backward. Its
  dual coefficient adapts in `[0, 0.20]`.
- Anchors are collected during steps 1--20, but the constraint coefficient is
  zero until step 21 so the previously observed fast start is not suppressed.
- Anchor context is capped at 2400 tokens to bound H800 activation memory.
- The old aggregate Frontier-gradient projection is disabled because a
  current-batch aggregate GRPO gradient does not reliably represent historical
  behavior loss, even when dense/distance reward leaves a nonzero update.

## Evidence retained for deeper revisions

- `rollout.jsonl`: per-group K, rewards, actions/tokens and AMR provenance.
- `length_frontier.jsonl`: reference-only and all-role per-bin counts/costs,
  maturity/readiness, distinct promotion/rollback counters, Main/Probe and
  realized 6+2/7+1 composition.
- `pac_mechanism.jsonl`: route-anchor source, masks, drift tail, violation,
  anchor age, five-bin inventory/check age/drift EMA, effective dual
  coefficient and rejected-over-context candidates by bin.
- Actor logs: PG loss, advantage/update energy, entropy, PPO KL, clip fraction,
  gradient norm, Route-CVaR loss, tail-token count, constraint forwards,
  nonzero violations and nonzero behavioral-gradient updates.
- Every 50-step recovery checkpoint includes model, optimizer, scheduler/extra
  state, sampler queues/RNG, moving Frontier history, AMR buffers and anchors.

Launch:

```bash
bash scripts/run_activevln_moving_anchor_v6_350_controller.sh
```
