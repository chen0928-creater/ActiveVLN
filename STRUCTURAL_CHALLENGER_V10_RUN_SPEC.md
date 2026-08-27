# Structural-Challenger Moving Frontier V10

## Objective

Run one reproducible SFT-to-350 ActiveVLN GRPO experiment that jointly keeps
the two mechanisms supported by the existing controlled evidence:

1. exact structural-milestone credit for useful partial-route behavior;
2. a persistent, adjacent moving Frontier for high-density acquisition.

V10 is not a new reward recipe. It keeps official success GRPO and fixes the
specific Frontier failure visible in V6/V9 logs: delayed promotion after the
harder Probe becomes more useful, followed by continued sampling of an
expensive Probe after it becomes worse than same-bin Uniform.

## Evidence motivating the change

- The matched step350-to400 fork used identical first-20-step episode IDs.
  V9 structural credit reached `SR=50.41`, while the no-structural continuation
  reached `SR=47.47`.
- In V9, directed B2/B3 groups had higher update energy per cost than same-bin
  Uniform, while B4 was worse and more expensive.
- V6 stayed at B1 until step250 even when the B2 Probe had become more efficient
  in the 201--250 window. The old promotion rule therefore lagged the observed
  capability boundary.
- V9 left the weak B4 Probe active through step400 because the controller used
  reference readiness but did not gate on the Probe's realized efficiency.

## Frozen components

- model/SFT checkpoint, optimizer and LR;
- GRPO group size `n=4`, batch `8`, reward and PPO settings;
- rollout/action budgets and dynamic retry behavior;
- Navigation AMR/RBS selection, exact physical replay, context replay, and
  prefix policy-loss masking;
- Route-token CVaR memory and its V6 configuration;
- at least six Uniform groups, at most one Main and one Probe;
- official ActiveVLN evaluation on the frozen stratified 613 episode IDs.

## V10 changes

### Joint task/structure Frontier signal

For an accepted task-mixed group, Frontier uses:

```text
task-success positive task-advantage energy
+ positive structural-advantage energy on all current branches
```

Both terms are produced by the actual actor advantage tensors. There is no
manual task/structure mixing coefficient. Simulator-action and sampled-token
efficiencies remain separate and are combined by their geometric mean, as in
V6.

### Realized adjacent Challenger

The next adjacent Probe may support promotion when, for at least eight Main
and eight Probe groups in the recent 50-step window, bootstrap evidence shows
the Probe is more efficient than Main. Promotion remains adjacent, requires a
learnable next-bin reference distribution, two controller windows, cooldown,
and the existing consolidation guard.

This supplements rather than deletes the old task-tail maturity route. Early
training can still use the original maturity rule; later training can move as
soon as the actual challenger demonstrates higher value.

### Bad-Probe fallback

Once at least eight Probe and eight same-bin Uniform groups exist, the Probe
must retain the existing V6 threshold relative to same-bin Uniform. If it does
not, the optional slot becomes Uniform. Main is never disabled. Old evidence
ages out after 50 steps, so a harder bin can be probed again as the model
changes.

### Structural safety and evidence

Structural RMS is capped at the task-advantage RMS when task signal is nonzero.
This is inactive for the measured V9 scale but prevents structural credit from
dominating a weak batch at another training stage. Logs additionally record
task/structure dot product, cosine, positive energy, and negative energy.

## Evaluation and checkpoint protocol

- Evaluate untouched SFT and every 50 optimizer steps on the same official 613
  set, `16` chunks, generation seed `2026`.
- Rank checkpoints by SR, then SPL, then final distance.
- During training retain only the best evaluated checkpoint plus the one exact
  current resume checkpoint. At step350 retain only the best full training
  state (model, optimizer, RNG, Frontier, AMR, and Route-CVaR state).
- Evaluation failure retries up to three times and never prunes the associated
  checkpoint before a valid 613/613 summary exists.

## Launch

```bash
tmux new-session -d -s activevln_structural_challenger_v10 \
  "cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN && \
   bash scripts/run_activevln_structural_challenger_v10_350_controller.sh \
   > /userdata/chenkq/rae_vln/logs/activevln_structural_challenger_v10/controller_tmux.log 2>&1"
```

Physical GPUs: Habitat `1,2`; trainer/evaluation vLLM `3,4`.
