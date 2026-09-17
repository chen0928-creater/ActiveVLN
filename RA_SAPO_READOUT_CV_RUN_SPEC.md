# Cached critic readout screening, 2026-09-17

Scope: user authorizes GPUs0,1,2,3, one independent fold worker per GPU.
No Habitat, navigation-policy update, benchmark613 evaluation, model deletion,
environment installation, or intervention on GPUs4..7.

Source: `ra_sapo_critic_probe_0123_20260917/checkpoints/critic_features` under
`/userdata/chenkq/rae_vln/logs/activevln_sapo`.32 shards,128 unique TRAIN episodes,
1994 states,2048-dimensional V/Q features. Source hashes verified and recorded.
Four deterministic episode hash folds have33/31/32/32 episodes. All turns from
one episode stay together. This is not scene-held-out validation.

Arms: shared bias-free linear contrast; independent V/Q linear contrasts;
independent linear contrasts plus32-wide SiLU residual MLPs. All begin with
identical predictions via original contrast and zero-output residuals.
Seeds2026/2027/2028 set paired trajectory minibatch order; MLP hidden weights also
vary. Linear seeds do not pretend to vary identical original initialization.

Each of36 fits uses300 Adam updates,lr1e-4,16 trajectories per minibatch,
equal trajectory weighting,MC regression targets and1e-3 squared displacement
penalty. RMS scaling uses fit data only. Holdout never enters optimization,
normalization, early stopping or hyperparameter selection. Final iteration only.
This replaces the first probe's full-batch optimization with a paired minibatch
protocol for all arms; absolute results need not equal that earlier run.

Primary metrics exclude terminal states. Each episode gets one OOF prediction
per seed. Compare against that fold's FIT mean return, report skill,EV,fold/seed
stability. Average paired seed improvements per episode before2000-bootstrap
resampling. Intervals ignore overlapping fold training sets and are exploratory,
not confirmatory significance. Dataset has already been inspected; fresh data
confirmation is required before any policy experiment.

Preliminary promising criterion for BOTH V/Q: every seed skill>.05 andEV>.02,
at least3 positive folds, and lower95% bootstrap bound on improvement>0.
No automatic RL launch regardless of outcome.

Safety: CPU11 tests passed (including no holdout-target leakage, exact source
feature immutability, identical initial predictions). Four-GPU3-update smoke
runs first with checkpoint equality/finite-gradient checks, then formal300.
Timeout10min smoke/30min formal. Only owned child process groups terminated
on timeout; preserved logs and failed status. Full policy is never loaded.

Command inside background tmux `sapo_readout_cv_0123`:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 TMPDIR=/userdata/chenkq/tmp PYTHONPATH=. \
 /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python tools/sapo_readout_cv.py \
 --phase run \
 --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/sapo_readout_cv_0123_20260917
```

Outputs: `manifest.json`, `status.json`, `smoke.log`, `cross_validation.log`,
36 per-fit predictions and small checkpoints, `report.json`. Controller log is
the run directory path plus `.controller.log`. Code/data hashes and source
snapshot are saved before GPU fitting. All previous checkpoints untouched.

## Completed result

Attempt a completed all GPU smoke fits but report serialization failed on a
NumPy int64 fold count. Fixed via explicit int conversion and added regression
test. Preserved original controller traceback; re-summarized smoke successfully.
Six CV tests now pass (plus six prior probe tests passed before this change).

Final run: `sapo_readout_cv_0123_20260917b`, same parent log directory. The
four-worker formal launcher PID was3106988; all36 smoke and36 formal jobs
completed. Status `complete`, no promising arms; GPUs0..3 released normally.
Outputs total approximately19MiB;36 formal reports and36 small checkpoints.

Mean out-of-fold nonterminal MSE reduction relative to fold FIT constant:

| Readout | V | Q |
|---|---:|---:|
| Shared linear |0.069%|0.585%|
| Independent linear |0.048%|0.833%|
| Independent linear + MLP residual |0.050%|0.525%|

All episode-bootstrap improvement intervals cross zero. V explained variance
is slightly negative in all arms; Q EV is approximately0.0045/0.0071/0.0050.
No arm passed the preregistered criterion. Fit MSE decreased in all36 jobs;
training execution is not the same as useful held-out prediction. This limited
frozen-feature/300-update experiment does not prove neural heads or adaptive
GAE can never work. It does not justify a100-step RL launch. No policy updated,
no benchmark613 samples used, no original weights or other users' jobs touched.
