"""Bounded frozen-feature Q target comparison; no VLN policy optimization."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools.sapo_readout_cv import Readout, score_records, write_json, SOURCE
from verl.trainer.ppo.sapo import compute_fixed_gae, compute_sarsa_targets

TRAIN = Path('/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet')
ARMS = ('td1', 'mc100_td1', 'n5_100_td1', 'mc_all')
SEEDS = (2026, 2027, 2028)
UPDATES = 300
WARMUP = 100


def prepare(run):
    import pyarrow.parquet as pq
    old = json.loads((SOURCE/'critic_probe_report.json').read_text())
    excluded = set(old['split_episode_ids']['fit']+old['split_episode_ids']['holdout'])
    if len(excluded) != 128:
        raise ValueError('Expected128 prior development episodes')
    table = pq.read_table(TRAIN)
    extra = table.column('extra_info').to_pylist()
    eligible = [i for i, row in enumerate(extra) if row['split']=='train' and str(row['episode_id']) not in excluded]
    rng = np.random.default_rng(20260917)
    chosen = rng.permutation(eligible)[:512].tolist()
    ids = [str(extra[i]['episode_id']) for i in chosen]
    if len(ids) != 512 or len(set(ids)) != 512 or set(ids)&excluded:
        raise ValueError('Invalid fresh subset')
    # Partition before any rollout outcome is observed. IDs are randomized again
    # for collection, so fit/test trajectories are interleaved in time.
    fit_ids, test_ids = ids[:384], ids[384:]
    collection_order = rng.permutation(chosen).tolist()
    path = run/'train512.parquet'
    if path.exists() or (run/'target_protocol.json').exists():
        raise FileExistsError('Do not overwrite a prepared target experiment')
    pq.write_table(table.take(collection_order), path)
    protocol = dict(fit_episode_ids=fit_ids, test_episode_ids=test_ids, excluded_prior_ids=sorted(excluded),
        selection_seed=20260917, source_parquet=str(TRAIN), source_sha256=hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        subset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), arms=ARMS, seeds=SEEDS,
        updates=UPDATES, warmup_updates=WARMUP, minibatch_trajectories=16, learning_rate=1e-4,
        regularization=1e-3, gamma=.99, v_lambda=.95, head='shared_original_linear_contrast',
        v_target='fixed_lambda_return_in_all_arms', q_targets='td1; MC first100 then td1;5step first100 then td1;MC all300',
        final_test='Final300 only. No validation early stopping. Saved update100 is not scored on test.',
        evaluation='Equal-episode nonterminal MC error, versus FIT mean and paired td1 baseline.',
        gate='Both V/Q each-seed skill>.05,EV>.02; seed-averaged episode bootstrap lower95% gain vs constant>0; Q lower95% gain vs td1>0.',
        policy_optimizer_steps=0, benchmark_episodes_used=0,
        limitation='Fresh episode-held-out train-domain diagnostic, not unseen scenes or SR. Same shared head; fixed V lambda isolates Q schedule.Offline reuse differs from online RL.')
    write_json(run/'target_protocol.json', protocol)
    print('PREPARED',json.dumps(dict(fit=384,test=128,excluded=128,parquet=str(path))),flush=True)


@torch.no_grad()
def nstep_target(reward, done, mask, old_q, n, gamma=.99):
    if n < 1:
        raise ValueError('n must be positive')
    carry = old_q.detach().clone()*mask
    for _ in range(n):
        next_q = torch.zeros_like(carry)
        next_q[:, :-1] = carry[:, 1:]
        carry = (reward + gamma*(~done).float()*next_q)*mask
    return carry


@torch.no_grad()
def targets(reward, done, mask, v, q, arm, update, warmup=WARMUP):
    if arm not in ARMS:
        raise ValueError(arm)
    next_v = torch.zeros_like(v)
    next_v[:, :-1] = v[:, 1:]
    delta = (reward + .99*(~done).float()*next_v - v)*mask
    vt = (v+compute_fixed_gae(delta,done,mask,.99,.95))*mask
    if arm == 'mc_all' or (arm == 'mc100_td1' and update <= warmup):
        qt = compute_fixed_gae(reward,done,mask,.99,1.)
    else:
        n = 5 if arm == 'n5_100_td1' and update <= warmup else 1
        qt = nstep_target(reward,done,mask,q,n)
    return vt, qt


def pack_padded(records):
    if not records:
        raise ValueError('Empty feature group')
    width = max(len(r['target']) for r in records)
    dim = records[0]['vh'].shape[-1]
    d = {k: torch.zeros(len(records),width,dim) for k in ('vh','qh')}
    d.update({k: torch.zeros(len(records),width) for k in ('y','reward')})
    d.update(mask=torch.zeros(len(records),width,dtype=torch.bool),
             done=torch.ones(len(records),width,dtype=torch.bool))
    for i,r in enumerate(records):
        n = len(r['target'])
        for key in ('vh','qh'):
            d[key][i,:n] = r[key]
        d['y'][i,:n] = r['target']
        d['done'][i,:n] = r['done']
        d['reward'][i,:n] = r['reward']
        d['mask'][i,:n] = True
    return d


@torch.no_grad()
def predictions(model, rows, constant):
    result=[]
    for r in rows:
        v,q=model(r['vh'],r['qh'])
        result.append(dict(episode_id=r['episode_id'],y=r['target'].tolist(),done=r['done'].tolist(),
                           v=v.tolist(),q=q.tolist(),constant=constant))
    return result


def fit_one(fit_rows, test_rows, initial_delta, r_max, temperature, arm, seed,
            iterations=UPDATES, warmup=WARMUP):
    torch.manual_seed(seed)
    d=pack_padded(fit_rows)
    h=torch.cat([d['vh'][d['mask']],d['qh'][d['mask']]])
    scale=h.square().mean(0).sqrt().clamp_min(.01)
    model=Readout('shared_linear',initial_delta,scale,r_max,temperature)
    initial=model.weights[0].detach().clone()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    constant=float(np.mean([float(r['target'].mean()) for r in fit_rows]))
    rng=np.random.default_rng(seed)
    batches=[]
    while len(batches)<iterations:
        order=rng.permutation(len(fit_rows))
        batches.extend([order[i:i+16] for i in range(0,len(order),16)])
    curve=[]
    snapshots={}
    for step in range(iterations+1):
        if step in (0, min(warmup,iterations), iterations):
            fit_predictions=predictions(model,fit_rows,constant)
            curve.append(dict(update=step,fit_metrics={head:score_records(fit_predictions,head)[0]
                                                      for head in ('v','q')}))
            snapshots[step]={k:v.clone() for k,v in model.state_dict().items()}
        if step==iterations:
            break
        b={k:v[batches[step]] for k,v in d.items()}
        v,q=model(b['vh'],b['qh'])
        vt,qt=targets(b['reward'],b['done'],b['mask'],v.detach(),q.detach(),arm,step+1,warmup)
        # Equal trajectory weighting, same coefficient for V/Q in all arms.
        error=((v-vt).square()+(q-qt).square())*.5/(r_max**2)
        loss=((error*b['mask']).sum(-1)/b['mask'].sum(-1)).mean()+1e-3*(model.weights[0]-initial).square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite value target loss')
        optimizer.zero_grad();loss.backward()
        if not torch.isfinite(model.weights[0].grad).all():
            raise FloatingPointError('Nonfinite value gradient')
        optimizer.step()
    changed=float((model.weights[0]-initial).detach().abs().max())
    if changed<=0:
        raise RuntimeError('No value readout update')
    # Read TEST only after every fixed-budget optimization step is finished.
    test_predictions=predictions(model,test_rows,constant)
    metrics={head:{subset:score_records(test_predictions,head,subset)[0]
                   for subset in ('all','nonterminal')} for head in ('v','q')}
    result=dict(arm=arm,seed=seed,updates=iterations,fit_episodes=len(fit_rows),test_episodes=len(test_rows),
                constant=constant,fit_curve=curve,test_metrics=metrics,test_predictions=test_predictions,
                max_parameter_change=changed)
    return result,snapshots


def load_fresh(run, write_manifest=True):
    protocol=json.loads((run/'target_protocol.json').read_text())
    if hashlib.sha256((run/'train512.parquet').read_bytes()).hexdigest()!=protocol['subset_sha256']:
        raise RuntimeError('Subset changed')
    records=[];delta=None;hashes={}
    for batch in range(1,65):
        for rank in range(2):
            f=run/f'checkpoints/critic_features/batch{batch:03d}_rank{rank}.pt'
            hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
            s=torch.load(f,map_location='cpu',weights_only=False)
            if s['policy_weight_version']!=0 or s['batch']!=batch or s['rank']!=rank:
                raise ValueError('Bad frozen shard metadata')
            if delta is None:
                delta=s['delta'];r_max=s['r_max'];temperature=s['temperature']
            torch.testing.assert_close(s['delta'],delta,atol=0,rtol=0)
            if (s['r_max'],s['temperature'])!=(r_max,temperature):
                raise ValueError('Changed readout scales')
            records.extend(s['records'])
    ids=[r['episode_id'] for r in records]
    expected=set(protocol['fit_episode_ids']+protocol['test_episode_ids'])
    if len(ids)!=512 or len(set(ids))!=512 or set(ids)!=expected or set(ids)&set(protocol['excluded_prior_ids']):
        raise ValueError('Missing/duplicate/non-protocol episodes')
    for r in records:
        n=len(r['target'])
        if n<1 or r['vh'].shape!=(n,len(delta)) or r['qh'].shape!=r['vh'].shape:
            raise ValueError('Invalid feature shape')
        if r['done'][:-1].any() or not r['done'][-1]:
            raise ValueError('Bad terminal boundary')
        for key in ('vh','qh','target','reward'):
            if not torch.isfinite(r[key]).all():
                raise FloatingPointError(f'Nonfinite {key}')
        mc=compute_fixed_gae(r['reward'][None],r['done'][None],torch.ones(1,n,dtype=torch.bool),.99,1.)[0]
        torch.testing.assert_close(mc,r['target'],atol=1e-5,rtol=1e-5)
    if write_manifest:
        write_json(run/'target_feature_sha256.json',hashes)
    fit_ids=set(protocol['fit_episode_ids'])
    return [r for r in records if r['episode_id'] in fit_ids], [r for r in records if r['episode_id'] not in fit_ids], delta,r_max,temperature


def summarize(results):
    aggregate={}
    def improvements(arm,head):
        vectors=[]
        for seed in SEEDS:
            r=next(r for r in results if r['arm']==arm and r['seed']==seed)
            rows=sorted(r['test_predictions'],key=lambda x:x['episode_id'])
            vectors.append(score_records(rows,head)[1])
        return np.stack(vectors).mean(0)
    def interval(values):
        rng=np.random.default_rng(2026)
        return np.quantile(rng.choice(values,(2000,len(values)),replace=True).mean(1),[.025,.975]).tolist()
    for arm in ARMS:
        aggregate[arm]={}
        for head in ('v','q'):
            metrics=[r['test_metrics'][head]['nonterminal'] for r in results if r['arm']==arm]
            gains=improvements(arm,head)
            ci=interval(gains)
            paired=gains-improvements('td1',head)
            aggregate[arm][head]=dict(skill_mean=float(np.mean([m['skill_vs_fit_mean'] for m in metrics])),
                skill_min=float(min(m['skill_vs_fit_mean'] for m in metrics)),
                ev_mean=float(np.mean([m['explained_variance'] for m in metrics])),
                bootstrap95_gain_vs_constant=ci,bootstrap95_gain_vs_td1=interval(paired),
                passes_constant=bool(all(m['skill_vs_fit_mean']>.05 and m['explained_variance']>.02 for m in metrics) and ci[0]>0))
    promising=[arm for arm in ARMS if arm!='td1' and all(aggregate[arm][h]['passes_constant'] for h in ('v','q'))
               and aggregate[arm]['q']['bootstrap95_gain_vs_td1'][0]>0]
    return dict(status='promising_for_further_validation' if promising else 'not_passed',
                promising_arms=promising,aggregate=aggregate,policy_optimizer_steps=0,
                benchmark_episodes_used=0,automatic_formal_training=False,
                limitation='Paired episode bootstrap; 3 seeds are not 3 independent datasets. Four-arm screening, no multiple-comparison correction. Not navigation SR evidence.')


def smoke(run):
    # Reuse already-seen features ONLY for code-path checks, never final scores.
    records=[]
    for rank in range(2):
        s=torch.load(SOURCE/f'checkpoints/critic_features/batch001_rank{rank}.pt',weights_only=False,map_location='cpu')
        records.extend(s['records'])
    for r in records:
        if 'reward' not in r:
            r['reward']=torch.zeros_like(r['target']);r['reward'][-1]=r['target'][-1]
    output=[]
    for arm in ARMS:
        result,snapshots=fit_one(records[:6],records[6:],s['delta'],s['r_max'],s['temperature'],arm,2026,6,3)
        output.append(dict(arm=arm,changed=result['max_parameter_change'],snapshots=list(snapshots)))
    write_json(run/'target_math_smoke.json',dict(passed=True,checks=output))
    print('TARGET_MATH_SMOKE_PASS',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['prepare','smoke','fit'],required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    run=args.run_dir.resolve()
    if not run.is_relative_to('/userdata/chenkq') or not run.is_dir():
        raise ValueError('Existing user-owned experiment directory required')
    torch.set_num_threads(2)
    if args.phase=='prepare':
        prepare(run);return
    if args.phase=='smoke':
        smoke(run);return
    hashes=json.loads((run/'source_sha256.json').read_text())
    root=Path(__file__).resolve().parents[1]
    for f in ('tools/sapo_target_probe.py','tools/sapo_readout_cv.py','tools/analyze_sapo_critic_probe.py','verl/trainer/ppo/sapo.py'):
        if hashlib.sha256((root/f).read_bytes()).hexdigest()!=hashes[f]:
            raise RuntimeError(f'Source changed while collecting: {f}')
    fit,test,delta,r_max,temp=load_fresh(run)
    dest=run/'target_fits';dest.mkdir(exist_ok=False)
    results=[]
    for arm in ARMS:
        for seed in SEEDS:
            start=time.monotonic()
            result,snapshots=fit_one(fit,test,delta,r_max,temp,arm,seed)
            result['seconds']=time.monotonic()-start
            file=dest/f'{arm}_seed{seed}'
            torch.save(dict(snapshots=snapshots,r_max=r_max,temperature=temp,arm=arm,seed=seed),file.with_suffix('.pt'))
            saved=torch.load(file.with_suffix('.pt'),weights_only=True)
            for step,state in snapshots.items():
                for key,value in state.items():
                    torch.testing.assert_close(saved['snapshots'][step][key],value,atol=0,rtol=0)
            write_json(file.with_suffix('.json'),result);results.append(result)
            write_json(run/'target_progress.json',dict(completed=len(results),total=12,last_arm=arm,last_seed=seed))
            print('TARGET_FIT_DONE',arm,seed,f'{result["seconds"]:.1f}s',flush=True)
    report=summarize(results)
    report.update(fit_episodes=len(fit),test_episodes=len(test),fit_successes=sum(r['success'] for r in fit),
                  test_successes=sum(r['success'] for r in test),
                  test_nonterminal_episodes=sum(len(r['target'])>1 for r in test))
    # Refuse a favorable label with an accidentally degenerate confirmation set.
    if min(report['test_successes'],len(test)-report['test_successes'])<10 or report['test_nonterminal_episodes']<100:
        report.update(status='inconclusive_class_counts',promising_arms=[])
    write_json(run/'target_probe_report.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
