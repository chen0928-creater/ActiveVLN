# Route-Bottleneck V7 Preflight Evidence — 2026-08-19

## Result

Three staged checks passed before the formal step350→400 fork:

1. full V6.1 step350 model/optimizer/RNG/sampler/AMR/PAC migration and one update;
2. exact `moving_retention` replay of episode 1511, producing 2/4 success and
   closed-loop risk 0.5;
3. risk-conditioned critical-route backward and first-order projection.

The third check measured:

```text
selected_anchor_id                 458
closed_loop_risk                   0.5
effective_margin_nats             -0.04
teacher_forced_route_drift_nats   -0.0376660
violation_nats                     0.0023340
main_gradient_norm                 2.571685
retention_gradient_norm           16.752326
gradient_dot                      -0.0452193
gradient_cosine                   -0.00104962
minimum_correction_ratio           0.00104962
projection_applied                 true
reference_fallback                 false
post_projection_margin            11.473903
```

This is the required counterexample to diagnostic-only PAC: sampled behavior
had already fallen to 2/4 even though the stored safe route improved under
teacher forcing. The risk-conditioned margin made the constraint nonzero and
the exact gradient conflict was detected.

The preflight also showed that the uncapped dual component would be about 26%
of the main-gradient norm. The formal configuration therefore preserves the
exact minimum projection but caps the additional active repair at 10%.

## Preserved raw evidence

```text
/userdata/chenkq/rae_vln/logs/activevln_route_bottleneck_v7/preflight_evidence_20260819/
```

It contains both mechanism JSONL files and launcher logs. Temporary 58GB
checkpoint copies were removed after validation; the protected V6.1 step350
source was not modified.
