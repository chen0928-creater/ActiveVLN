"""Cached official350 train-only feature experiment; exploratory, not fresh confirmation.

Fixed384/128 episode split already used previously. No actor/GPU/benchmark use.
Do not call it unseen-confirmation or use this report alone to auto-launch RL.
"""
import argparse
import json
import hashlib
from pathlib import Path
import time
import numpy as np
import torch

from tools.sapo_target_probe import load_fresh,pack_padded
from verl.workers.actor.rcvt_v2_critic import ReturnAlignedCritic
from verl.workers.actor.rcvt_critic import RCVTCritic


def evaluate(critic,records,constant,clock):
    result=[]
    with torch.no_grad():
        for row in records:
            h=row['vh'][None];mask=torch.ones(h.shape[:2],dtype=torch.bool)
            v,q=critic.forward(h,row['qh'][None],mask)
            y=row['target'];nonterminal=~row['done']
            use=nonterminal if nonterminal.any() else torch.ones_like(nonterminal)
            timeprior=torch.tensor([clock[min(t,len(clock)-1)] for t in range(len(y))])
            result.append(dict(id=row['episode_id'],v_mse=float((v[0,use]-y[use]).square().mean()),
                q_mse=float((q[0,use]-y[use]).square().mean()),mean_mse=float((constant-y[use]).square().mean()),
                clock_mse=float((timeprior[use]-y[use]).square().mean()),
                v_mean=float(v[0,use].mean()),target_mean=float(y[use].mean())))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True);args=p.parse_args()
    if args.run_dir.exists():raise FileExistsError('New probe output required')
    args.run_dir.mkdir(parents=True)
    torch.set_num_threads(2)
    from hydra import initialize_config_dir,compose
    from omegaconf import OmegaConf
    root=Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base=None,config_dir=str(root/'examples/vlnce')):
        cfg=OmegaConf.to_container(compose(config_name='rcvt_v2').rcvt,resolve=True)
        oldcfg=OmegaConf.to_container(compose(config_name='rcvt').rcvt,resolve=True)
    fit,test,_,_,_=load_fresh(args.source,write_manifest=False)
    # Fixed train-derived predictors; labels from TEST are never used in fitting.
    constant=float(np.mean([float(r['target'].mean()) for r in fit]))
    clock=[float(np.mean([float(r['target'][t]) for r in fit if len(r['target'])>t])) for t in range(max(len(r['target']) for r in fit))]
    data=pack_padded(fit)
    protocol=dict(source=str(args.source),exploratory=True,previously_seen_split=True,fit_episodes=384,test_episodes=128,
        actor_updates=0,benchmark_episodes=0,config=cfg,seeds=[2026,2027,2028],online_batches=100,batch_episodes=8,
        arms=['v1_1update','v2_1update','v2_4updates'],constant=constant,
        preliminary_thresholds=dict(v_skill=.15,q_skill=0.),selection='fixed final update only; no test-based early stopping')
    (args.run_dir/'protocol.json').write_text(json.dumps(protocol,indent=2))
    (args.run_dir/'status.json').write_text(json.dumps(dict(phase='fitting')))
    results=[]
    for arm in protocol['arms']:
        for seed in protocol['seeds']:
            rng=np.random.default_rng(seed)
            critic=RCVTCritic(data['vh'].shape[-1],oldcfg) if arm.startswith('v1') else ReturnAlignedCritic(data['vh'].shape[-1],{**cfg,'seed':seed})
            # v1 constructor fixed seed is intentional as old code; random batch orders differ.
            critic.to('cpu');curve=[];start=time.monotonic()
            for batch in range(100):
                ids=rng.choice(len(fit),8,replace=False)
                d={k:v[ids] for k,v in data.items()}
                b=dict(sapo_turn_mask=d['mask'],sapo_rewards=d['reward'],sapo_dones=d['done'],
                    sapo_mc_return=d['y'],task_success=(d['reward'].sum(-1)>0)[:,None])
                with torch.no_grad():
                    critic.forward(d['vh'],d['qh'],d['mask'])
                    b['rcvt_old_pv']=critic.probabilities[0].detach().clone()
                for _ in range(4 if arm.endswith('4updates') else 1):
                    v,q=critic.forward(d['vh'],d['qh'],d['mask'])
                    loss=critic.loss_per_episode(v,q,b).mean()
                    if not torch.isfinite(loss):raise FloatingPointError('Probe nonfinite loss')
                    loss.backward();norm=critic.step()
                if (batch+1)%20==0:curve.append(dict(batch=batch+1,loss=float(loss.detach()),grad_norm=norm,head_updates=critic.online_steps))
            predictions=evaluate(critic,test,constant,clock)
            fit_predictions=evaluate(critic,fit,constant,clock)
            stats={k:float(np.mean([r[k] for r in predictions])) for k in ('v_mse','q_mse','mean_mse','clock_mse','v_mean','target_mean')}
            stats.update({f'{head}_skill':1-stats[f'{head}_mse']/stats['mean_mse'] for head in ('v','q')})
            row=dict(arm=arm,seed=seed,seconds=time.monotonic()-start,stats=stats,
                fit_mse={head:float(np.mean([r[f'{head}_mse'] for r in fit_predictions])) for head in ('v','q')},
                curve=curve,test_predictions=predictions)
            results.append(row)
            critic.save(args.run_dir/f'{arm}_seed{seed}.pt')
            (args.run_dir/f'{arm}_seed{seed}.json').write_text(json.dumps(row,indent=2))
            print(json.dumps({k:v for k,v in row.items() if k not in ('test_predictions','curve')}),flush=True)
    groups={}
    for arm in protocol['arms']:
        subset=[r for r in results if r['arm']==arm]
        groups[arm]={k:float(np.mean([r['stats'][k] for r in subset])) for k in subset[0]['stats']}
        groups[arm]['passes_all_seeds']=all(r['stats']['v_skill']>.15 and r['stats']['q_skill']>0 for r in subset)
    report=dict(phase='complete',exploratory=True,arms=groups,automatic_RL_allowed=False,
        next_action='Fresh train-only confirmation required if preliminary gate passes; otherwise diagnose before any full RL')
    (args.run_dir/'report.json').write_text(json.dumps(report,indent=2))
    (args.run_dir/'status.json').write_text(json.dumps(dict(phase='complete')))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
