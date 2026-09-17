# User-authorized exploratory official350 +100

The user explicitly requests100steps despite no candidate passing the jointV/Q
screen. Choose independent_mc, seed2026: fresh512 Qskill9.30%, Vskill3.39%.
This is an exploratory navigation transfer test, not a screened winner.

Use `.sapo_selected_online_20260917` source branch and its already-tested
decoupled independentV/Q heads with MC targets. Policy starts official350,
fresh optimizer,lr1e-6; fixedGAE lambda0.95. Heads start from384FIT-only learned
seed2026 checkpoint, freshAdam lr1e-4. No benchmark613 labels used for critic fitting.
No CVT, temporal transport or JS-gated lambda. Qgain alone does not imply SRgain:
fixedGAE usesV, and this experiment tests the whole transfer recipe.

Mandatory10step real GPU smoke checks policy/critic updates, finite gradients,
cross-rank critic equality, FSDP/vLLM lifecycle, checkpoint save and fresh reload.
Then restart official350 for100new steps, save localstep100 (350+100), and evaluate
the same613 IDs,seed2026. All old checkpoints remain; no deletion/overwriting.
No automatic retry of failed long jobs. On failure preserve logs and stop.

GPU0123 only:0,1 simulator;2,3 model. Waiting/controller process uses noCUDA.
Environment unchanged. Small source edits only add explicit exploratory override
to auto_selected_handoff.py; original strict selection behavior remains default.

tmux: `sapo_indmc100_20260917`
Run: `/userdata/chenkq/rae_vln/logs/activevln_sapo/indmc_official350_100_0123_20260917`
Log: same path plus `.controller.log`.

```bash
cd /userdata/chenkq/rae_vln/code/VLN/ActiveVLN/.sapo_selected_online_20260917
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python \
 tools/auto_selected_handoff.py \
 --report-root /userdata/chenkq/rae_vln/logs/activevln_sapo/cvt_ablations_0123_20260917 \
 --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/indmc_official350_100_0123_20260917 \
 --user-requested-exploratory-arm independent_mc
```

Estimated5hours including smoke and613eval based on previous run.08:00Beijing
is a target, not a guarantee. If it overruns, finish bounded job and report delay.
Result artifacts: status.json, selection.json, smoke/SMOKE_PASS.json,
formal100/checkpoints/global_step_100, formal100/eval613/step100/metrics.json,
result.json and REPORT.md.
