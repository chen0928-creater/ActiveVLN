# Read-only critic signal audit, 2026-09-17

No policy/environment changes, GPU jobs, or checkpoint deletions in this audit.
CPU analysis uses existing128-episode frozen features,36 out-of-fold readout
reports,100-step lifecycle training diagnostics, and2 saved real RGB probes.

## Input path

`parallel_env_vlnce.py` appends observations, image inputs, and action histories;
attention masks for observations/actions are1. The SAPO actor trims only trailing
masked padding. V uses the token before action start; Q the last action token.
On the two preserved lifecycle RGB probes, these are respectively assistant
prefix newline and `<|im_end|>`. This is intentional causal placement, not proof
of an indexing bug. Both boundaries are attended. Initial contexts contain the
actual instruction and88 image tokens; later V contexts include1496/1848 image
tokens on17/21-turn trajectories. `pixel_values`/`image_grid_thw` are supplied.

This establishes structural availability on two probes, NOT sensitivity to
images/instructions on all128 cached trajectories. Counterfactual modality
perturbation is still needed to establish functional use.

## Sparse targets / horizon

128 episodes:75 success,53 failure,1994 states. Length quartiles are
5/11.75/14/18/41 turns.909 states have zero MC return. Positive terminal reward
quartiles are1.377/7.492/10.489/12.723/14.803. MC values match terminal reward
times0.99^remaining_turns with maximum discrepancy2.87e-6.

Exploratory post-hoc horizon stratification of existing OOF predictions (3 seed
mean skill vs FIT mean constant, not retrained by horizon):

| Head/arm | Terminal |1..3 turns before terminal|4..10|11+|
|---|---:|---:|---:|---:|
| V shared |1.02%|0.41%|0.19%|0.06%|
| Q shared |8.02%|1.97%|0.18%|0.58%|
| V independent |−0.29%|0.41%|0.54%|−0.31%|
| Q independent |7.77%|1.45%|0.28%|1.10%|
| V residual MLP |−0.31%|0.43%|0.54%|−0.37%|
| Q residual MLP |7.95%|1.07%|−0.15%|1.02%|

Termination refers to any episode ending, not necessarily reaching the goal.
Terminal Q may reflect final action/termination cues; these descriptive gains
do not establish useful earlier credit assignment or causal improvement.
V feature centered energy fraction.04254, adjacent cosine.96892; Q.24078/.80849.
Common hidden-state components are normal in transformers; these statistics
alone DO NOT prove representation collapse or justify changing the boundary.

## Actual100-step training Q target

Implementation: `q_target = reward + gamma * (1-done) * old_q_next`.
V uses a lambda-return target. This one-step SARSA target is not inherently
incorrect, but slow/restrictive cold-start signal is a plausible issue here.

Last20 steps:2610 nonterminal /160 terminal states. Nonterminal statistics:

- Q prediction mean.92448,std.12903; Q target mean.92133,std.13341.
- Sampled MC return mean3.24282,std4.76028.
- V target mean2.96420,std3.84532.
- Q target on positive-return trajectories:.93794; zero-return:.91098.
- V targets for the same groups:7.03838 vs.42543.
- Terminal states5.776% of positions,99.201% of total OLD Q squared target
  residual. This is pre-update unclipped squared-error share, NOT gradient share.

This identifies weak nonterminal Q supervision, not the sole cause of SR changes.
The preceding frozen MC readout experiment ALSO failed held-out criteria, so
replacing one-step Q targets with MC alone is not an established fix.

## Next controlled question (not launched)

Do not restart100-step RL or modify reward/KL/head size together. A useful next
experiment compares Q-target cold-start alternatives on frozen official350
features, with a larger TRAIN-only pool and untouched new confirmation episodes.
Compare one-step bootstrapping vs MC/multistep warmup under identical readout,
data budget and evaluation. Existing128 episodes are development data, not a
fresh test set. A terminal-only gain is insufficient: require stable nonterminal
V AND Q prediction gains on fresh episodes before trusting adaptive GAE.

Single-rollout MC labels include future action randomness; the128 episodes are
not enough to conclude the optimal expected value itself has no predictive
information. Repeated continuations from selected fixed states can help estimate
this noise separately if larger-pool calibration remains inconclusive.
