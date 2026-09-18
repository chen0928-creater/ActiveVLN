"""Precommitted critic ablations; NOT navigation policy optimization or SR eval."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools.sapo_readout_cv import Readout, score_records, write_json
from tools.sapo_target_probe import TRAIN, SOURCE, load_fresh, pack_padded, targets
from verl.trainer.ppo.sapo_cvt import OutcomeSupport, OutcomeCritic, MeanCritic, categorical_kl, js_divergence

PREVIOUS = Path('/userdata/chenkq/rae_vln/logs/activevln_sapo/sapo_target512_0123_20260917')
ARMS = ('shared_td1', 'independent_td1', 'independent_n5', 'independent_mc',
        'mlp_mc', 'cvt_mc', 'cvt_transport')
SEEDS = (2026, 2027, 2028)
UPDATES = 300
HORIZON = 40


def specification():
    return dict(arms=list(ARMS), seeds=list(SEEDS), updates=UPDATES,
        learning_rate=1e-4, minibatch_trajectories=16, regularization=1e-3,
        horizon=HORIZON, gamma=.99, reward_grid=[0, 3, 6, 9, 12, 15], hidden_width=16,
        v_lambda=.95, n5_warmup_updates=100, transport_warmup=100, transport_coefficient=.1,
        transport='KL(stopgrad(Shift(V_next)) || Q_current), only nonterminal; sampled Bellman target',
        supervision='cvt: MC outcome cross-entropy plus expected-return normalized MSE; equal episode weighting',
        reliability='JS and its association with MC error reported ONLY; no automatic adaptive lambda',
        selection_seed=20260918, fit_episodes=384, test_episodes=128,
        policy_optimizer_steps=0, benchmark_episodes_used=0,
        evaluation='Final300 only. All seven arms, no early stopping or selection on test.',
        limitations=['Frozen backbone, not SR or unseen-scene generalization',
                     'Outcome and scalar heads differ in output count and objective',
                     'Consistent V/Q can both be wrong; MC supervision retained',
                     'Three seeds share episodes; paired episode bootstrap, not independent datasets'])


def prepare(run):
    import pyarrow.parquet as pq
    if (run/'target_protocol.json').exists() or (run/'train512.parquet').exists():
        raise FileExistsError('Cannot overwrite prepared CVT data')
    old = json.loads((PREVIOUS/'target_protocol.json').read_text())
    excluded = set(old['excluded_prior_ids']+old['fit_episode_ids']+old['test_episode_ids'])
    if len(excluded) != 640:
        raise ValueError('Expected all640 previously examined training episodes')
    table = pq.read_table(TRAIN)
    rows = table.column('extra_info').to_pylist()
    eligible = [i for i,r in enumerate(rows) if r['split']=='train' and str(r['episode_id']) not in excluded]
    rng = np.random.default_rng(20260918)
    selected = rng.permutation(eligible)[:512].tolist()
    ids = [str(rows[i]['episode_id']) for i in selected]
    if len(set(ids)) != 512 or set(ids)&excluded:
        raise ValueError('Invalid fresh CVT subset')
    path = run/'train512.parquet'
    pq.write_table(table.take(rng.permutation(selected).tolist()), path)
    protocol = {**specification(), 'fit_episode_ids':ids[:384], 'test_episode_ids':ids[384:],
        'excluded_prior_ids':sorted(excluded), 'source_parquet':str(TRAIN),
        'source_sha256':hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        'subset_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    write_json(run/'target_protocol.json', protocol)
    print('CVT_PREPARED fresh512, excluding640 prior episodes', flush=True)


def labeled_pack(records, support):
    data = pack_padded(records)
    label = torch.zeros(*data['mask'].shape, support.atoms)
    for i, r in enumerate(records):
        n = len(r['reward'])
        if n > support.horizon+1 or (r['reward'][:-1] != 0).any():
            raise ValueError('CVT requires terminal-only rewards and bounded decision turns')
        success = bool(r.get('success', r['reward'][-1] > 0))
        label[i, :n] = support.labels(r['reward'][-1].expand(n), torch.arange(n-1,-1,-1),
                                       torch.full((n,), success, dtype=torch.bool))
        torch.testing.assert_close(support.mean(label[i,:n]), r['target'], atol=1e-5, rtol=1e-5)
    data['label'] = label
    return data


def make_model(arm, delta, scale, constant, prior):
    if arm.startswith('cvt_'):
        return OutcomeCritic(scale, prior, HORIZON)
    if arm == 'mlp_mc':
        return MeanCritic(scale, constant)
    return Readout('shared_linear' if arm=='shared_td1' else 'independent_linear', delta, scale)


def episode_mean(error, mask):
    return ((error*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()


@torch.no_grad()
def evaluate(model, rows, constant, device):
    predictions, distribution_metrics = [], []
    for row in rows:
        vh, qh = row['vh'].to(device), row['qh'].to(device)
        v, q = model(vh, qh)
        item = dict(episode_id=row['episode_id'], y=row['target'].tolist(), done=row['done'].tolist(),
                    v=v.cpu().tolist(), q=q.cpu().tolist(), constant=constant)
        if isinstance(model, OutcomeCritic):
            pv, pq = model.distributions(vh, qh)
            labels = labeled_pack([row], OutcomeSupport())['label'][0].to(device)
            mask = ~row['done'].to(device)
            success = float(row.get('success', row['reward'][-1]>0))
            metrics = {}
            for name,p in (('v',pv),('q',pq)):
                use = mask if mask.any() else torch.ones_like(mask)
                metrics[name] = dict(nll=float(-(labels[use]*p[use].clamp_min(1e-12).log()).sum(-1).mean()),
                    success_brier=float(((1-p[use,0]-success)**2).mean()))
            if mask.any():
                # Terminal is always the final valid turn. Do not shift an
                # episode's first state into a previous, unrelated episode.
                teacher = model.support.shift(pv[1:])
                js = js_divergence(pq[:-1], teacher)
                metrics['js_mean'] = float(js.mean())
                metrics['q_mc_mse'] = float((q[:-1]-row['target'][:-1].to(device)).square().mean())
                item['transition_js'] = js.cpu().tolist()
            distribution_metrics.append(metrics)
        predictions.append(item)
    return predictions, distribution_metrics


def fit_one(fit_rows, test_rows, delta, arm, seed, device='cpu', updates=UPDATES, warmup=100,
            model_factory=None):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed)
    support = OutcomeSupport()
    data = labeled_pack(fit_rows, support)
    features = torch.cat([data['vh'][data['mask']], data['qh'][data['mask']]])
    scale = features.square().mean(0).sqrt().clamp_min(.01)
    constant = float(np.mean([float(r['target'].mean()) for r in fit_rows]))
    # Equal trajectory weights, FIT ONLY; a small fixed pseudocount per atom.
    prior = (data['label'].sum(1)/data['mask'].sum(1)[:,None]).mean(0)+1e-4
    prior /= prior.sum()
    factory = model_factory or make_model
    model = factory(arm, delta, scale, constant, prior).to(device)
    initial = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    data = {k:v.to(device) for k,v in data.items()}
    rng, batches = np.random.default_rng(seed), []
    while len(batches) < updates:
        order = rng.permutation(len(fit_rows))
        batches.extend([order[i:i+16] for i in range(0,len(order),16)])
    curve = []
    for update in range(1,updates+1):
        b = {k:v[batches[update-1]] for k,v in data.items()}
        if arm.startswith('cvt_'):
            pv,pq = model.distributions(b['vh'],b['qh'])
            v,q = model.support.mean(pv),model.support.mean(pq)
            mc_error = .5*((v-b['y']).square()+(q-b['y']).square())/225
            ce = -.5*(b['label']*(pv.clamp_min(1e-12).log()+pq.clamp_min(1e-12).log())).sum(-1)
            loss = episode_mean(mc_error+ce, b['mask'])
            transport = loss.detach()*0
            if arm=='cvt_transport' and update>warmup:
                next_pv = pv[:,1:].detach()
                teacher = model.support.shift(next_pv)
                valid = b['mask'][:,:-1] & b['mask'][:,1:] & ~b['done'][:,:-1]
                transport = episode_mean(categorical_kl(teacher,pq[:,:-1]), valid)
                loss = loss+.1*transport
        else:
            v,q = model(b['vh'],b['qh'])
            if arm in ('independent_mc','mlp_mc'):
                vt,qt = b['y'],b['y']
            else:
                schedule = 'n5_100_td1' if arm=='independent_n5' else 'td1'
                vt,qt = targets(b['reward'],b['done'],b['mask'],v.detach(),q.detach(),schedule,update,warmup)
            loss = episode_mean(.5*((v-vt).square()+(q-qt).square())/225, b['mask'])
            transport = loss.detach()*0
        loss = loss+1e-3*sum((p-start).square().sum() for p,start in zip(model.parameters(),initial))
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite CVT ablation loss')
        optimizer.zero_grad();loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Missing/nonfinite CVT ablation gradient')
        optimizer.step()
        if update in (1,warmup,updates):
            curve.append(dict(update=update,train_loss=float(loss.detach()),transport_loss=float(transport.detach())))
    change = max(float((p-start).detach().abs().max()) for p,start in zip(model.parameters(),initial))
    if change <= 0:
        raise RuntimeError('Critic parameters did not change')
    # Heldout labels are first used AFTER the fixed training budget. They never
    # set feature scales, priors, hyperparameters, epochs or model selection.
    predictions, dist_metrics = evaluate(model,test_rows,constant,device)
    clock_prior_predictions = []
    if arm.startswith('cvt_'):
        # Masking by remaining budget alone is informative. Report a no-feature
        # time-conditioned FIT-prior baseline to avoid crediting it to learning.
        prior_model = factory(arm,delta,scale,constant,prior).to(device)
        clock_prior_predictions,_ = evaluate(prior_model,test_rows,constant,device)
    scores = {head:{subset:score_records(predictions,head,subset)[0]
                    for subset in ('all','nonterminal')} for head in ('v','q')}
    state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    checkpoint = dict(arm=arm,seed=seed,model=state,scale=scale,delta=delta,constant=constant,
                      prior=prior,specification=specification(),optimizer=optimizer.state_dict())
    replica = factory(arm,delta,scale,constant,prior).to(device)
    replica.load_state_dict(state)
    with torch.no_grad():
        for actual,expected in zip(replica(data['vh'][:2],data['qh'][:2]),model(data['vh'][:2],data['qh'][:2])):
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    report = dict(arm=arm,seed=seed,updates=updates,fit_episodes=len(fit_rows),test_episodes=len(test_rows),
        metrics=scores,predictions=predictions,distribution_metrics=dist_metrics,train_curve=curve,
        max_parameter_change=change,parameters=sum(p.numel() for p in model.parameters()),reload_verified=True,
        clock_prior_predictions=clock_prior_predictions)
    return report, checkpoint


def summarize(results, exploratory):
    expected = {(arm,seed) for arm in ARMS for seed in SEEDS}
    if {(r['arm'],r['seed']) for r in results} != expected or len(results) != len(expected):
        raise ValueError('Incomplete ablation matrix')
    def gain(arm,head):
        return np.stack([score_records(sorted(r['predictions'],key=lambda x:x['episode_id']),head)[1]
                         for r in results if r['arm']==arm]).mean(0)
    # Bonferroni over12 candidate-vs-baseline,4 outcome-vs-clock-prior and
    # 2 transport-vs-no-transport comparisons (18 predeclared tests).
    # This is a screening rule, not a claim of scene-level statistical validity.
    def ci(values, adjusted=False):
        rng = np.random.default_rng(20260918)
        samples = rng.choice(values,(10000,len(values)),replace=True).mean(1)
        alpha = .05/18 if adjusted else .05
        return np.quantile(samples,[alpha/2,1-alpha/2]).tolist()
    arms = {}
    for arm in ARMS:
        heads = {}
        for head in ('v','q'):
            stats = [r['metrics'][head]['nonterminal'] for r in results if r['arm']==arm]
            paired = gain(arm,head)-gain('shared_td1',head)
            interval = ci(paired,True)
            heads[head] = dict(skill_mean=float(np.mean([s['skill_vs_fit_mean'] for s in stats])),
                skill_min=float(min(s['skill_vs_fit_mean'] for s in stats)),
                ev_mean=float(np.mean([s['explained_variance'] for s in stats])),
                gain_vs_fit_constant_ci95=ci(gain(arm,head)),
                gain_vs_shared_td1_familywise_ci=interval,
                passes=bool(all(s['skill_vs_fit_mean']>.05 and s['explained_variance']>.02 for s in stats)
                            and ci(gain(arm,head))[0]>0 and interval[0]>0))
            if arm.startswith('cvt_'):
                clock_gain = np.stack([score_records(sorted(r['clock_prior_predictions'],
                    key=lambda x:x['episode_id']),head)[1] for r in results if r['arm']==arm]).mean(0)
                clock_ci = ci(gain(arm,head)-clock_gain,True)
                heads[head]['gain_vs_clock_prior_familywise_ci'] = clock_ci
                heads[head]['passes'] = heads[head]['passes'] and bool(clock_ci[0]>0)
            if arm=='cvt_transport':
                transport_ci = ci(gain(arm,head)-gain('cvt_mc',head),True)
                heads[head]['gain_vs_cvt_mc_familywise_ci'] = transport_ci
                heads[head]['passes'] = heads[head]['passes'] and bool(transport_ci[0]>0)
        extra = [m for r in results if r['arm']==arm for m in r['distribution_metrics']]
        reliability = None
        if extra:
            nonterminal = [m for m in extra if 'js_mean' in m]
            a = np.asarray([m['js_mean'] for m in nonterminal])
            b = np.asarray([m['q_mc_mse'] for m in nonterminal])
            corr = float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>1e-12 else 0.
            reliability = dict(js_vs_q_error_episode_pearson=corr,
                mean_js=float(a.mean()),success_brier={h:float(np.mean([m[h]['success_brier'] for m in extra])) for h in ('v','q')},
                interpretation='Descriptive only, same episodes reused across seeds; NOT an activated lambda gate')
        arms[arm] = dict(heads=heads,reliability=reliability,
                         promising=all(heads[h]['passes'] for h in ('v','q')) and not exploratory)
    return dict(phase='complete',exploratory=exploratory,arms=arms,
        promising_arms=[a for a in ARMS if arms[a]['promising']],policy_optimizer_steps=0,
        benchmark_episodes_used=0,automatic_formal_training=False,
        conclusion='Critic diagnostic only. Even passing requires online integrity smoke and paired613 SR/SPL evaluation.')


def run_fit(source,out,device,smoke=False,exploratory=False):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    fit,test,delta,rmax,temp = load_fresh(source,write_manifest=False)
    if (rmax,temp) != (15.,5.):
        raise ValueError('Unsupported reward/readout protocol')
    write_json(out/'specification.json',{**specification(),'source':str(source),'exploratory':exploratory})
    write_json(out/'source_feature_sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted((source/'checkpoints/critic_features').glob('*.pt'))})
    results=[]
    if smoke:
        fit,test=fit[:8],test[:4]
    for arm in ARMS:
        for seed in (SEEDS[:1] if smoke else SEEDS):
            write_json(out/'status.json',dict(phase='fitting',arm=arm,seed=seed,completed=len(results),utc=time.time()))
            print(f'CVT_FIT_START {arm} seed={seed} device={device}',flush=True)
            report,checkpoint=fit_one(fit,test,delta,arm,seed,device,6 if smoke else UPDATES,3 if smoke else 100)
            path=out/f'{arm}_seed{seed}.pt'
            torch.save(checkpoint,path)
            restored=torch.load(path,map_location='cpu',weights_only=False)
            for key,value in checkpoint['model'].items():
                torch.testing.assert_close(restored['model'][key],value,atol=0,rtol=0)
            write_json(out/f'{arm}_seed{seed}.json',report)
            results.append(report)
            print(f'CVT_FIT_DONE {arm} seed={seed} Vskill={report["metrics"]["v"]["nonterminal"]["skill_vs_fit_mean"]:.5f} Qskill={report["metrics"]["q"]["nonterminal"]["skill_vs_fit_mean"]:.5f}',flush=True)
    report = dict(passed=True,phase='smoke_complete',jobs=len(results)) if smoke else summarize(results,exploratory)
    write_json(out/'report.json',report)
    write_json(out/'status.json',dict(phase='complete',jobs=len(results),policy_optimizer_steps=0))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=['prepare','smoke','fit'])
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--exploratory',action='store_true')
    args=parser.parse_args()
    run=args.run_dir.resolve()
    if not run.is_relative_to('/userdata/chenkq'):
        raise ValueError('Output must be user-owned')
    torch.set_num_threads(2)
    if args.phase=='prepare':
        prepare(run)
    else:
        source=args.source or run
        run_fit(source,run/('cvt_smoke' if args.phase=='smoke' else 'cvt_fits'),args.device,
                smoke=args.phase=='smoke',exploratory=args.exploratory)


if __name__=='__main__':
    main()
