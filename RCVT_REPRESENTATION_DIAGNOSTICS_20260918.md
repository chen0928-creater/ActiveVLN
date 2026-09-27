# RCVT critic representation diagnostics

User requested explanation and verification of attachment `26d1a030-0287-4f52-aea5-ac8514ddc2ea`. Work uses actual local dirty tree HEAD `bff35b8`; the attachment's reference to GitHub `ade3946` was not treated as proof of local source identity. No external Git changes/fetch/push performed.

Source isolation: `.sapo_repdiag_20260918/`, source-only copy of v2 plus new diagnostic tools. Previous v1/v2 algorithm directories remain unchanged. No policy training, gate threshold change, val613 access, weight deletion or environment installation in this task.

## Meaning / limits of the hypothesis

Earlier v2 improved poor calibration but did not beat simple constant or clock predictions. This motivates separating incomplete optimization, loss/architecture, Q interference, and single-token feature extraction. A plateau alone does not establish absent value information, nor prove representation inadequacy: optimization, regularization, finite data and stochastic-return noise remain alternatives.

## Completed cached matrix

Source: frozen official350 TRAIN features at `cvt_ablations_0123_20260917/fresh512`; same already-inspected384fit/128holdout. Results are exploratory, not a new confirmation. Equal-episode MSE, nonterminal turns per episode (all turns only when no nonterminal exists). Fixed FIT constant/position means, three seeds2026/27/28. Scalar raw Huber delta1 is not equivalent to categorical CE+normalized Huber, so target/loss are confounded in that comparison.

Old sampling coverage independently reconstructed:37/55/42 of384 fit episodes never selected in100 batches. Complete epoch shuffle now covers each episode exactly once per epoch,48batches×8episodes,5/10/20epochs, no early stopping on holdout. One head update per batch except the explicitly namedfourupdates arm. Actor updates=0.

14arms×3seeds:scalar widths32/128/256,one/two hidden layers,33-wide approximatelyparameter-matched scalar,position input,clock residual,categorical V-only32/128,VQ withouttransport,VQ withtransport,VQ withfourheadupdates.

Reports:

- `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_repdiag_cached_20260918/REPORT.md`
- `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_repdiag_cached_20260918/report.json`
- `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_repdiag_cached_20260918/curves.csv`

20epoch summary (three-seed average):

|Arm|Train MSE|Holdout MSE|
|---|---:|---:|
|Scalar32 rawHuber|31.24|33.97|
|Scalar128 depth2 rawHuber|26.58|30.00|
|Scalar clock residual rawHuber|27.71|30.15|
|Categorical V-only32|26.61|28.90|
|Categorical V-only128|26.26|28.62|
|VQ without transport32|26.78|29.02|
|VQ with transport32|26.77|29.02|
|VQ transport,fourupdates|25.43|27.75|
|Clock baseline|—|28.64|

No arm reaches15%holdout improvement overclock across all seeds. More optimization modestly helps v2 (~3.1%overclock) but does not meet the stated RL-entry criterion. This does not show categorical distribution orQ/transport is the dominant bottleneck. Raw-Huber scalar is weak; a supplementary MSEscalar check is required before attributing this to features.

## Supplementary scalar MSE control

`tools/rcvt_scalar_mse_control.py`:samecachedsplit,fullshuffle,5/10/20epochs,3seeds;scalar32,scalar256depth2,clockresidual32;rawMSE to target the conditionalmean. Actor updates0. Status/results at `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_scalar_mse_control_20260918`; CPU tmux `rcvt_mse_control_20260918`, timeout20min.

## Fresh window collection / comparison

`tools/rcvt_window_probe.py`, `verl/workers/actor/causal_window_probe.py`, opt-in frozen collection hook in `sapo_critic_probe.py`, `--window-probe` controller flag.

Predeclare512 distinct TRAIN episodeIDs excluding previousprobeIDs and priorresidual/RCVTformaltrainingIDs;384fit/128newholdout. Frozen official350,64batches×8 trajectories, policy optimizer steps0. Capture last16validpre-action context token hidden states from the SAME scoring forward, never currentaction/futureobservation. StoredFP16 windows plusvalidpaddingmask; singleboundary equalslastwindowtoken checked atcollection. OriginalFP32-lifecycle diagnostic readout retained as policy/featureintegrity control; this is not deploying a newcritic into RL.

Sixpredeclared arms:single-token scalar32,single-tokenclockresidual32,meanpool8/16clockresidual32,learnedattentionpool8/16clockresidual32. Wholecontextwindows maycontainprompt/image/specialtokens; no semantic role claims. RawHuber heldfixed in this matrix;attentionquery adds2048parameters. Only FITlabels used forclock/fitting.20fullshuffled epochs,seeds2026/27/28. Train curves5/10/20;newholdout opened only atfinal20. A15%improvement overclock onallseeds and positivefamilywise-bootstraplowergain are required; no automaticRLlaunch regardless.

Output: `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_window_fresh512_20260918`

tmux `rcvt_window_20260918`:GPU0,1Habitat;GPU2,3frozenmodel. GPU4–7foreignexperiments untouched. CPUheadfitting aftercollection. Overalljobtimeout5hours,collection<=6hours internal,headfit<=2hours;outerbudgetwins. ParenthandlesSIGTERM andcleans onlyownedchildPIDs. No largecheckpoints saved. Alloutputs/usercaches under `/userdata/chenkq`.

Command, from `.sapo_repdiag_20260918`:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 /userdata/chenkq/rae_vln/envs/activevln_vllm/bin/python tools/run_sapo_experiment.py --phase critic-cvt-probe --config-name ra_sapo_critic_cvt_probe --steps 64 --save-steps 64 --window-probe --run-dir /userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_window_fresh512_20260918
```

Preflight15CPUtests passed,including causalwindow/padding,boundary changes,capacitymatch,fullshuffle,v2regressions. FirstGPUbatch8episodes collected:window tensors[T,16,2048]finite,windowlasttoken vsboundaryhidden maxerror0 onbothranks,policyversion0. New512 IDs exclude1727 priorIDs,384/128fit/holdout disjoint. No new100-step experiment authorized by a passing loss alone.

## Supplemental MSE result and window control

Cached scalarMSE20epoch three-seed mean:

|Arm|TrainMSE|HoldoutMSE|
|---|---:|---:|
|Scalar32|26.37|28.70|
|Scalar256depth2|22.95|26.98|
|Clockresidual32|25.72|27.89|

The larger MSE scalar beatsclock by~5.8% but doesnotreach15%. This is evidence against claiming boundaryhidden hasno predictiveinformation and against blaming51atoms alone; objectiveandoptimizationmatter. StillnoRLentrycandidate.

Preregistered beforefreshholdout is accessed: `tools/rcvt_window_mse_probe.py` repeatsallsixwindowarmswithrawMSE,20epochs,3seeds,final-onlyholdout,12-candidatefamilywisecorrection coveringHuberandMSEreadoutfamilies. CPU-only waitsforcomplete512capture and verifies sourcestability; doesnotmodifyrunningcollectororHuberexperiment. Output `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_window_mse_fresh512_20260918`;tmux`rcvt_window_mse_20260918`. Noactorupdates,nonewrollouts,noautoRL.

## Completed window comparison and explicitly authorized online pilot

Frozen512 collection and both fitting matrices completed successfully on2026-09-18.
All64 capture batches retained policyversion0 and actorgrad0. On the fresh128
TRAIN-episode holdout, three-seed MSE: clock26.2694; single+clock25.8262;
mean8+clock24.5917; mean16+clock24.3526; attention16+clock24.2799.
Mean16 improves7.30%, attention16 improves7.57%; all corrected gain confidence
intervals still cross0 and no arm passes the original15% criterion. This is not
a navigation SR measurement or proof that the approach cannot work.

User then explicitly authorized a bounded online A/B test on0123. See
`WINDOW_MC_AB25_20260918.md`: independent official350 +25 for zero-V fixed-GAE
PPO versus mean16+clock/raw-MC-MSE value with the same fixed lambda.95. Both
run3-step real-GPU smoke and fresh-process reload before formal25 and613.
The offline gate is not relabeled as passed; this is a separate exploratory
test. No automatic100-step continuation. Isolated source
`.sapo_window_ab_20260918/`, tmux`window_mc_ab25_20260918`, run directory
`/userdata/chenkq/rae_vln/logs/activevln_sapo/window_mc_ab25_0123_20260918`.
