# Return-aligned RCVT-v2 implementation and initial evidence

Code and detailed change list: [.sapo_rcvt_v2_online_20260918/RCVT_V2_CHANGES.md](.sapo_rcvt_v2_online_20260918/RCVT_V2_CHANGES.md).

PreviousRCVT100 completed training but was stopped during evaluation at user's explicit request. Its smoke10 and formal100 large actor checkpoints were removed (~114GiB reclaimed). Official350,bestV15,oldsource,logs and small diagnostic evidence remain. GPUs4–7 foreign work untouched; no new100step job started.

Implementation:51 discounted-return atoms; uniform initial probabilities; mean-preserving two-hot labels and Bellman projection; V-first independent readiness; lambda/rho use min(Vgate,Qgate); rhoMax.02;4 critic updates perbatch (3detach-only replay); no extra environment interaction or backbone forward for replay. Actor hyperparameters unchanged. The1% success prior and247-class time×reward objective are absent fromv2.

## Verification

- CPU61 tests:60pass,1existingGPU-onlyskip.
- Two-rank actual actor/replicated head test:pass,3actor updates/12head updates,exactreplica and reload equality,forced open diagnostic gate reaches backbone.
- Tests assert extrahead updates leave actor parameters and currentbatch advantages/oldteacher unchanged; checkpoint next-head-update reproducible.
- Newv2 realFSDP/GPU lifecycle smoke has NOT run. Oldv1 passing smoke is not treated as v2 proof.

## Cached train-only exploratory comparison

Report: `/userdata/chenkq/rae_vln/logs/activevln_sapo/rcvt_v2_cached_probe_20260918/report.json`.

Frozenofficial350 cached512 train episodes,previouslyinspected384fit/128holdout,threepredeclaredseeds,100batches×8trajectories,LR1e-4. Holdout errors average nonterminalturns within each episode, thenepisodes andseeds. This is NOT anewconfirmationdataset or navigationSR.

| Arm | V MSE | Q MSE |
|---|---:|---:|
| Oldv1,oneheadupdate |48.1085|30.6558|
| v2,oneheadupdate |36.3308|31.2118|
| v2,fourheadupdates |29.5370|29.4460|
| FixedFITreturnmean |29.3434|29.3434|
| FITposition-onlymean |28.6370|28.6370|

Changingrepresentation/prior and addinghead updates substantiallyreducesv1's poorcalibration. Howeverv2 still doesnot beatconstantorclock predictors; no seedpassespredeclaredVskill>15%,Qskill>0. It thereforedoesnotjustify100stepRL or forcedgateopening. These combinedchanges donotidentifywhichindividualmechanism causedtheoldrun's behavior.

Nextsafe step: train-onlyunderfitting/representationdiagnostics andcontrolledcriticfit tests; ifa candidatepasses preliminaryscreening,freezeitsconfigandvalidateonnewtrainingepisodes,thenrunreal10-stepFSDPsmoke. Do nottunethresholdsusingval613 orusecachedholdoutasfreshconfirmation.
