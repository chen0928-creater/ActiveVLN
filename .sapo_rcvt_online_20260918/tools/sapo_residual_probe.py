"""Cached-data exploratory residual/transport comparison; no policy changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from tools.sapo_cvt_probe import fit_one, make_model, evaluate, SEEDS
from tools.sapo_readout_cv import score_records, write_json
from tools.sapo_target_probe import load_fresh
from verl.trainer.ppo.sapo_residual_transport import ResidualOutcomeCritic

SOURCE=Path('/userdata/chenkq/rae_vln/logs/activevln_sapo/cvt_ablations_0123_20260917/fresh512')
ARMS=('independent_mc','cvt_mc','cvt_transport','residual_mc','residual_transport',
      'state_only_transport','residual_detach_transport')


def factory_for(name):
    if name not in ARMS:raise ValueError(name)
    def factory(arm,delta,scale,constant,prior):
        if name in ('independent_mc','cvt_mc','cvt_transport'):
            return make_model(arm,delta,scale,constant,prior)
        return ResidualOutcomeCritic(scale,prior,use_action=name!='state_only_transport',
                                     detach_state=name=='residual_detach_transport')
    return factory


def base_arm(name):
    return name if name in ('independent_mc','cvt_mc','cvt_transport') else (
        'cvt_mc' if name=='residual_mc' else 'cvt_transport')


def load_model(checkpoint,name):
    c=checkpoint
    model=factory_for(name)(base_arm(name),c['delta'],c['scale'],c['constant'],c['prior'])
    model.load_state_dict(c['model'],strict=True)
    return model


@torch.no_grad()
def action_sensitivity(model,rows,constant):
    # Same-time post-action features from other heldout trajectories. This is an
    # OFF-MANIFOLD negative control, not alternate-action environment evaluation.
    swapped=[]
    for i,row in enumerate(rows):
        other=rows[(i+1)%len(rows)]
        indices=torch.arange(len(row['target'])).clamp_max(len(other['target'])-1)
        swapped.append({**row,'qh':other['qh'][indices]})
    original,_=evaluate(model,rows,constant,'cpu')
    perturbed,_=evaluate(model,swapped,constant,'cpu')
    q_differences=[]
    for a,b in zip(original,perturbed):
        torch.testing.assert_close(torch.tensor(a['v']),torch.tensor(b['v']),atol=0,rtol=0)
        mask=~torch.tensor(a['done'])
        if mask.any():
            q_differences.append(float((torch.tensor(a['q'])[mask]-torch.tensor(b['q'])[mask]).abs().mean()))
    return dict(q_mean_absolute_change=float(np.mean(q_differences)),
                q_mse_shuffled_minus_original=score_records(perturbed,'q')[0]['mse']-score_records(original,'q')[0]['mse'],
                limitation='Off-manifold feature permutation; not proof of a causal action effect')


def summarize(results):
    summary={}
    def episode_gains(name,head):
        return np.stack([score_records(sorted(r['predictions'],key=lambda x:x['episode_id']),head)[1]
                         for r in results if r['name']==name]).mean(0)
    def interval(values):
        rng=np.random.default_rng(20260919)
        return np.quantile(rng.choice(values,(2000,len(values)),replace=True).mean(1),[.025,.975]).tolist()
    for name in ARMS:
        rows=[r for r in results if r['name']==name]
        heads={}
        for head in ('v','q'):
            heads[head]=dict(skill_mean=float(np.mean([r['metrics'][head]['nonterminal']['skill_vs_fit_mean'] for r in rows])),
                paired_mse_gain_vs_independent_mc_ci95=interval(episode_gains(name,head)-episode_gains('independent_mc',head)),
                paired_mse_gain_vs_cvt_transport_ci95=interval(episode_gains(name,head)-episode_gains('cvt_transport',head)))
            if name=='residual_transport':
                heads[head]['paired_gain_vs_residual_mc_ci95']=interval(episode_gains(name,head)-episode_gains('residual_mc',head))
                heads[head]['paired_gain_vs_state_only_ci95']=interval(episode_gains(name,head)-episode_gains('state_only_transport',head))
        dist=[m for r in rows for m in r['distribution_metrics'] if 'js_mean' in m]
        reliability=None
        if dist:
            js=np.array([m['js_mean'] for m in dist]);err=np.array([m['q_mc_mse'] for m in dist])
            reliability=dict(js_error_pearson=float(np.corrcoef(js,err)[0,1]) if min(js.std(),err.std())>1e-12 else 0.,
                             js_mean=float(js.mean()),validated_for_adaptive_lambda=False)
        summary[name]=dict(heads=heads,reliability=reliability,
            action_sensitivity={key:float(np.mean([r['action_sensitivity'][key] for r in rows]))
                                for key in ('q_mean_absolute_change','q_mse_shuffled_minus_original')})
    return dict(phase='complete',arms=summary,exploratory=True,policy_optimizer_steps=0,
        benchmark_episodes_used=0,adaptive_lambda_enabled=False,automatic_policy_training=False,
        limitation='Same512 data already inspected. Descriptive unadjusted paired episode bootstrap; not independent confirmation. No causal identification or SR claim.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Run CPU-only; preserve active GPU experiment')
    run=args.run_dir.resolve()
    if not run.is_relative_to('/userdata/chenkq') or run.exists():raise ValueError('New user-owned run directory required')
    run.mkdir(parents=True)
    torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[1]
    names=['tools/sapo_residual_probe.py','tools/sapo_cvt_probe.py','tools/sapo_target_probe.py',
           'tools/sapo_readout_cv.py','tools/analyze_sapo_critic_probe.py','verl/trainer/ppo/sapo_residual_transport.py',
           'verl/trainer/ppo/sapo_cvt.py']
    hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
    for name in names:
        path=run/'source_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((root/name).read_bytes())
    write_json(run/'protocol.json',dict(arms=ARMS,seeds=SEEDS,source=str(SOURCE),source_sha256=hashes,
        updates=6 if args.smoke else 300,lr=1e-4,transport_weight=.1,warmup=3 if args.smoke else 100,
        detached_backbone=True,policy_optimizer_steps=0,python=sys.executable,exploratory=True,
        limitation='Already-seen512; do not treat heldout as a new untouched confirmation set',
        architecture='Centered action-conditioned logit residual, same reward/time atoms and MC/transport losses'))
    try:
        fit,test,delta,_,_=load_fresh(SOURCE,write_manifest=False)
        if args.smoke:fit,test=fit[:8],test[:4]
        results=[]
        for name in ARMS:
            for seed in (SEEDS[:1] if args.smoke else SEEDS):
                write_json(run/'status.json',dict(phase='fitting',arm=name,seed=seed,completed=len(results),utc=time.time()))
                print('FIT',name,seed,flush=True)
                report,checkpoint=fit_one(fit,test,delta,base_arm(name),seed,updates=6 if args.smoke else 300,
                    warmup=3 if args.smoke else 100,model_factory=factory_for(name))
                report['name']=name;checkpoint['residual_arm']=name
                model=load_model(checkpoint,name)
                report['action_sensitivity']=action_sensitivity(model,test,checkpoint['constant'])
                path=run/f'{name}_seed{seed}.pt';torch.save(checkpoint,path)
                loaded=torch.load(path,map_location='cpu',weights_only=False)
                replica=load_model(loaded,name)
                for a,b in zip(model(test[0]['vh'],test[0]['qh']),replica(test[0]['vh'],test[0]['qh'])):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
                write_json(run/f'{name}_seed{seed}.json',report)
                results.append(report)
                print('DONE',name,seed,{h:report['metrics'][h]['nonterminal']['skill_vs_fit_mean'] for h in ('v','q')},flush=True)
        report=dict(phase='smoke_complete',passed=True,jobs=len(results)) if args.smoke else summarize(results)
        write_json(run/'report.json',report)
        write_json(run/'status.json',dict(phase='complete',jobs=len(results),policy_optimizer_steps=0))
    except BaseException as error:
        write_json(run/'status.json',dict(phase='failed_outputs_preserved',error=repr(error)))
        raise


if __name__=='__main__':main()
