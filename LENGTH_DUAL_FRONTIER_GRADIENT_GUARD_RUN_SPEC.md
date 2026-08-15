# Length Dual-Frontier + Reference-Preserving Gradient Guard

## Decision

This experiment returns to the only SFT-start method that showed fast and
sustained early improvement under the frozen official-500 protocol:

| checkpoint | SR | SPL | OSR |
|---:|---:|---:|---:|
| historical step50 | 45.8% | 39.04% | 55.2% |
| historical step100 | 48.6% | 40.85% | 57.4% |
| historical step250 | 50.2% | 41.62% | 61.8% |

The historical full training checkpoint was deleted earlier; only its logs,
rollout evidence, controller state summaries and evaluation outputs remain.
Therefore this run must start from the same official SFT checkpoint instead of
claiming an exact optimizer continuation.

## Unchanged data and training protocol

```text
model:  /userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_sft_r2r_envdrop_multiturn
train:  /userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet
val:    /userdata/chenkq/rae_vln/data/activevln_training/r2r_val_unseen_seed2026_500.parquet
seed:   2026

8 episode groups / optimizer step
4 rollouts / group
rollout temperature: 1.2
optimizer LR: 1e-6
PPO clip: 0.20 / 0.28
entropy coefficient: 0
KL coefficient: 0
reward: success-only weighted ActiveVLN reward (15 / 0 nDTW)
normal budget: min(2 * compressed GT, 120 actions), 40 turns
maximum retry rounds: 2
SFT/fallback/expert action loss: disabled
```

The length bins, Direction-Aware global-v1 controller, 20-step warmup,
2-Frontier + 5-Uniform + 1-coverage composition, AMR maturation buffer,
strict replay validation and prefix-loss masking are unchanged from historical
Length Dual-Frontier v1.

## New update rule

Each actor mini-batch is partitioned after real GRPO advantages and after DP
sequence balancing:

```text
reference source:
  Uniform episode-start/retry groups
  + coverage/exploration episode-start/retry groups

directed intervention source:
  Length-Frontier groups
  + delayed four-current-suffix AMR groups
```

Replay-prefix tokens are absent from both components because they already have
policy mask zero.

Let the exact token-mean policy gradients be:

```text
g_r = reference gradient
g_i = directed-intervention gradient
g_total = g_r + g_i
```

When `dot(g_r, g_i) < 0`, only the intervention is repaired:

```text
g_i_safe = g_i - dot(g_i, g_r) / ||g_r||^2 * g_r
g_final  = g_r + g_i_safe
```

Thus the intervention cannot take an uphill first-order step on the concurrent
reference objective, while the reference gradient is never projected. A
correction-norm cap of one intervention norm is retained as a numerical guard.
All gradients are exact local FSDP shards; snapshots are streamed through CPU
to avoid a model-sized second CUDA allocation.

Steps 1--20 do not run the second backward and remain update-identical to the
historical warmup. Diagnosis and projection start at step21, together with the
outer Frontier.

## Evidence retained for later algorithm work

Every optimizer step appends atomically flushed JSONL evidence containing:

- reference/intervention/frontier/AMR rows, groups and actor tokens;
- per-source real-advantage energy;
- exact global gradient dot product, cosine and norms;
- whether projection fired, its coefficient and post-projection dot product;
- every fifth step: vision, embedding/head and transformer-layer cosines/norms;
- B/R/D/A, Frontier slots and successful positive-advantage expansion signal;
- all initial-group K, length-bin, source role and real interaction-cost rows.

Path:

```text
<run>/checkpoints/frontier_gradient_evidence.jsonl
```

The existing `length_frontier.jsonl` and `rollout.jsonl` remain unchanged, so
gradient conflict can later be related to group composition, AMR state age,
simulator/token cost and official validation changes.

## Evaluation and saving

- External official `eval_vlnce.py`, fixed 500 IDs, seed 2026.
- `temperature=0.2`, `top_p=0.8`, `max_turns=120`, 16 chunks.
- Evaluate initial SFT and every 50 optimizer steps through 350.
- Select best by SR, then SPL, then lower final distance.
- During training retain only best plus the current resumable checkpoint; after
  step350 retain one best checkpoint.
- Evaluation has atomic per-episode outputs and up to three retries.

## GPU and launch

```text
Habitat: physical GPUs 0,1
trainer / evaluation vLLM: physical GPUs 2,3
GPUs 4--7: never touched
```

Launch script:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_activevln_length_dual_frontier_gradient350_controller.sh
```

The controller itself assigns `0,1` and `2,3` explicitly per phase and first
runs an end-to-end smoke that must exercise AMR, strict replay, the second
gradient backward, finite conflict statistics and complete method checkpoint
state before the formal run is allowed to start.

## Interpretation boundary

This is a focused ablation, not a guarantee that SR will rise. It tests whether
the historically effective directed sampler loses general navigation ability
specifically through source-gradient conflict. The key comparison is against
the archived Length Dual-Frontier trajectory at equal optimizer steps and the
same official-500 evaluator; the final selected checkpoint must still be
confirmed on all 1839 val-unseen episodes.
