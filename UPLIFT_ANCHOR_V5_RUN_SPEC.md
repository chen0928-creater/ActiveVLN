# Uniform-Uplift Navigation-RBS + Route-CVaR Anchor v5

## Why this run exists

The v4 step-0 to step-50 official-613 result improved SR by only 0.49 points
and SPL by 1.88 points while OSR fell by 1.14 points. Its fixed five-bin
reference layout shifted 49 groups from B0--B2 to B3--B4, where 69/148 groups
were 0/4. It improved short completion but damaged long-route acquisition.
The aggregate reference-gradient guard never projected an update and cannot
see a learned 4/4 behavior once its success-only GRPO gradient becomes zero.

Navigation AMR/RBS is retained because its first 50-step evidence was strong:
all 11 recovered groups were mixed (K=1: 6, K=2: 2, K=3: 3), with replay
physics/context validation and replay-prefix actor masking intact.

## Frozen official configuration

- Start: official SFT checkpoint.
- Training: 350 optimizer steps, batch 8 groups, 4 rollouts/group.
- PPO/GRPO, reward, LR, rollout temperature, normal action/turn budgets and
  retry count are unchanged from the audited official-aligned configuration.
- Validation: fixed stratified 613 val-unseen episodes, official ActiveVLN
  evaluator, temperature 0.2, top-p 0.8, max 120 turns, 16 chunks.
- Evaluate/save every 50 steps. Keep only the best evaluated checkpoint plus
  the exact current recovery point while the controller is running.

## V5 data controller

1. Steps 1--20 use 8 Uniform groups.
2. The rolling history contains 50 steps and only natural Uniform/reference
   rows may open the directed gate.
3. For each raw-GT length bin, bootstrap its positive update-energy per
   simulator action and per generated token against the marginal Uniform arm.
4. At most one initial group is replaced. Deployment requires all of:
   - at least 8 reference groups and 2 mixed groups in the bin;
   - simulator and token cost ratios <= 1.5x Uniform;
   - simulator uplift 10% LCB > 0 and token uplift 10% LCB >= 0;
   - probability of at least 5% relative gain >= 0.8 for both resources.
5. If any condition fails, the slot is Uniform. Directed observations cannot
   reinforce their own gate.
6. Navigation AMR independently uses at most one delayed recovery replacement;
   completion-RBS remains disabled.

## Route-CVaR behavior constraint

- Collect successful branches from initial K=1/2/3/4 normal groups, not retry
  successes whose initial group was 0/4.
- Store all current-policy action tokens from the successful route. Prompt,
  observations and replay prefix have zero anchor mask.
- Bound the separate causal anchor forward at 3200 real attention tokens.
  Longer successful contexts remain counted as rejected diagnostic candidates;
  they cannot consume an unsafe GPU-memory tail. Among equal drift priorities,
  prefer the lower-cost context.
- Prioritize longer raw-length bins and measured drift, with scene diversity.
- Constrain the mean likelihood drop of the worst 20% action-token tail beyond
  a 0.02-nat margin; the dual coefficient adapts in [0, 0.30].
- This is a real behavioral gradient even when the corresponding current GRPO
  group is 4/4 and has no binary success gradient.

## Evidence retained for the next algorithm revision

- `rollout.jsonl`: K, branch outcome, simulator/model costs, replay metadata.
- `length_frontier.jsonl`: every Uniform-relative bootstrap distribution,
  gate decision, selected bin and realized batch composition.
- `pac_mechanism.jsonl`: anchor inventory, source bin/scene, full route token
  count, selected anchor, drift tail, violation and adaptive dual coefficient.
- actor metrics: GRPO loss, advantage energy, route-CVaR tail token count/loss,
  entropy/KL/clip diagnostics.
- exact sampler, AMR, RNG, optimizer/scheduler/model and anchor-memory state in
  every 50-step recovery checkpoint.

Launch entry point:

```bash
bash scripts/run_activevln_uplift_anchor_v5_350_controller.sh
```
