# V15 low-LR continuation, 2026-09-15

## Retention amendment after launch

The user now requests retaining only the new step400, with the original best350
still protected. The live process already loaded [375,400]; do not restart it.
`tools/retain_v15_low_lr_400.py` waits for successful controller completion and
complete step400/evaluation artifacts, then deletes only this run's exact375
checkpoint and repairs a best-checkpoint pointer if necessary. Evaluation logs
remain. On training/evaluation failure it preserves recovery files and exits.
The launcher now uses [400] for any future explicitly authorized rerun; this
does not change the already running process. Original launch details follow.

User-approved test: preserve the complete best V15 step350 state, and change
only the optimization learning rate from constant 1e-6 to constant 2e-7.
This is an exploratory continuation, not a demonstrated fix for regression.

- Recover Adam moments, scheduler position, rank RNG, data/frontier/AMR/PAC state.
- Override LR after restore, including optimizer groups and scheduler base LR.
- Assert the actual LR before and after every actor update; log `actor/lr_times_1e6=0.200`.
- Keep reward, sampling, structural credit, downstream consistency and terminal bridge unchanged.
- Continuous training through400; save375 and400, then evaluate both on the original fixed613 IDs.
- All new checkpoints retained irrespective of evaluation. The external best350 is read-only.
- GPUs0/1: Habitat; GPUs2/3: learner and evaluation vLLM. Ports5012/8012.
- New output: `logs/activevln_completion_aligned_v15/activevln_v15_low_lr_2e7_seed2026_350to400_20260915`.
- CPU tests cover moment/RNG preservation, 50 constant-LR updates and subsequent restore.
- The first live update is checked for LR, finite training metrics and correct method switches.

Pre-edit hash audit matches the September10 continuation's recorded frontier,
rollout-agent, actor, trainer, structural-credit, milestone and evaluator code.
Generic orchestration scripts have changed since that run; the new launch
captures source snapshots and configuration for comparison. Physical devices
and saving at375 are execution differences; do not claim bitwise replay.

Command (launch inside tmux):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_activevln_v15_low_lr_350_to400.sh
```
