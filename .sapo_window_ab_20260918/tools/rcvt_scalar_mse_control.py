"""Supplementary loss-matched scalar check: MSE targets means, Huber need not.

Same cached exploratory split. Keeps the requested raw-Huber matrix intact.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from tools.sapo_target_probe import load_fresh,pack_padded
from tools.rcvt_representation_probe import ValueProbe,ARMS,evaluation


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args()
    if a.run_dir.exists():raise FileExistsError('New MSE-control directory required')
    a.run_dir.mkdir(parents=True);torch.set_num_threads(2)
    fit,test,_,_,_=load_fresh(a.source,write_manifest=False)
    constant=float(np.mean([float(r['target'].mean()) for r in fit]))
    clock=[float(np.mean([float(r['target'][t]) for r in fit if len(r['target'])>t])) for t in range(max(len(r['target']) for r in fit))]
    d=pack_padded(fit);rows=[]
    arms=['scalar_w32_d1','scalar_w256_d2','scalar_clock_residual_w32']
    (a.run_dir/'protocol.json').write_text(json.dumps(dict(arms=arms,epochs=[5,10,20],seeds=[2026,2027,2028],loss='raw MSE',lr=1e-4,
        batch_episodes=8,grad_clip=1.,exploratory=True,policy_updates=0,reason='Raw Huber can target a robust center, not conditional mean; avoid confusing objective mismatch with feature insufficiency.'),indent=2))
    for name in arms:
        for seed in (2026,2027,2028):
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            m=ValueProbe(d['vh'].shape[-1],ARMS[name],constant,clock);opt=torch.optim.Adam(m.parameters(),lr=1e-4)
            curve=[]
            for epoch in range(1,21):
                order=rng.permutation(len(fit))
                for start in range(0,len(order),8):
                    ix=order[start:start+8];b={k:v[ix] for k,v in d.items()};v=m(b['vh'])
                    loss=(((v-b['y']).square()*b['mask']).sum(-1)/b['mask'].sum(-1)).mean()
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite MSE loss')
                    opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                    if not torch.isfinite(norm):raise FloatingPointError('Nonfinite MSE gradient')
                    opt.step()
                if epoch in (5,10,20):
                    train,_=evaluation(m,fit,constant,clock);hold,pred=evaluation(m,test,constant,clock)
                    curve.append(dict(epoch=epoch,train=train,test=hold,predictions=pred))
            row=dict(arm=name,seed=seed,curve=curve);rows.append(row)
            (a.run_dir/f'{name}_{seed}.json').write_text(json.dumps(row,indent=2))
            print(json.dumps(dict(arm=name,seed=seed,curve=[dict(epoch=c['epoch'],train=c['train'],test=c['test']) for c in curve])),flush=True)
    summary={name:{epoch:dict(train_mse=float(np.mean([next(c for c in r['curve'] if c['epoch']==epoch)['train']['v_mse'] for r in rows if r['arm']==name])),
        test_mse=float(np.mean([next(c for c in r['curve'] if c['epoch']==epoch)['test']['v_mse'] for r in rows if r['arm']==name]))) for epoch in (5,10,20)} for name in arms}
    (a.run_dir/'report.json').write_text(json.dumps(dict(phase='complete',aggregate=summary,automatic_rl_allowed=False),indent=2))


if __name__=='__main__':main()
