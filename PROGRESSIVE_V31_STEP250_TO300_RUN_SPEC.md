# Progressive Frontier v3.1: step250 → step300

## Formal branch

- Resume source: protected full-state `global_step_250_fork/checkpoint`.
- Training steps: 251–300 on the unchanged 350-step optimizer schedule.
- Training episodes: unchanged R2R 4000 parquet.
- Evaluation: official ActiveVLN protocol on the fixed seed-2026 val-unseen 500 IDs.
- GPUs: Habitat on physical GPU 0,1; trainer/eval vLLM on physical GPU 2,3.
- Saving: step300 is evaluated against the protected step250 result; only the
  better checkpoint is retained by SR, then SPL, then final distance.

## Changed controller

Normal initial groups only are retained for the 50-step history. Retry and AMR
groups cannot enter the controller signal.

For a mixed normal initial group:

```text
E_expand_numerator =
  sum(actor_mask * success * max(real_GRPO_advantage, 0)^2)

E_expand = E_expand_numerator / actor_tokens
```

- Main: evidence-ready bucket with maximum bootstrap 10% LCB of `E_expand`.
- Probe: all evidence-ready buckets harder than Main compete using:

```text
P(E_probe >= 0.80 * E_main)
* min(1, token_efficiency_probe / token_efficiency_main)
```

- Probe promotion evidence: probability at least 0.80, score at least 0.75,
  and the adjacent transition bucket LCB at least 0.70 of Main LCB.
- Promotion: the same winning Probe for two control windows; Main moves only
  one bucket.
- Rollback: three windows with probability below 0.20 that Main reaches 0.70
  of the previous bucket, or three windows without Main evidence.
- Cooldown: 20 optimizer steps.
- Layout is permanently fixed:

```text
5 uniform + 1 conservative Main + 1 global harder Probe + 1 coverage
```

Dynamic third Frontier slots are disabled.

## Frozen settings

Model, optimizer, LR schedule, PPO/GRPO, reward, temperature, normal rollout
budgets, official two-round retry behavior, AMR scheduling, strict replay
validation, replay-prefix loss masking, datasets, seed, and official evaluation
are unchanged from the protected step250 branch.

## Real step250 audit

The deterministic migration from steps 201–250 produces:

```text
Main = B1
Probe = B3
Probe readiness probability = 0.937
Probe cost ratio = 0.898
Probe score = 0.841
Frontier slots = 2
```

The first promotion counter is 1 at step250. If the same evidence persists
through step270, Main may move from B1 to B2, never directly to B3.

## Launch

```bash
tmux attach -t activevln_progressive31_250_300
```

Detach with `Ctrl-b d`. Do not use `Ctrl-C`.

