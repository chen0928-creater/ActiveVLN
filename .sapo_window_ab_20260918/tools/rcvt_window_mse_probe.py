"""Precommitted MSE counterpart to the six raw-Huber window arms.

CPU-only waits for complete frozen capture, then fits without policy updates.
Preregister before new holdout results are available; report all final20 cells.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from tools.sapo_target_probe import load_fresh
from tools.rcvt_window_probe import WINDOW_ARMS,WindowValue,window_batch,evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--collection',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only window fitting')
    root=a.run_dir.resolve()
    if not root.is_relative_to('/userdata/chenkq') or root.exists():raise ValueError('New user-owned run directory required')
    root.mkdir(parents=True);torch.set_num_threads(2)
    def write(name,value):(root/name).write_text(json.dumps(value,indent=2,allow_nan=False))
    code=Path(__file__).resolve().parents[1]
    sources=['tools/rcvt_window_mse_probe.py','tools/rcvt_window_probe.py','tools/rcvt_representation_probe.py','tools/sapo_target_probe.py']
    hashes={f:hashlib.sha256((code/f).read_bytes()).hexdigest() for f in sources}
    write('protocol.json',dict(arms=WINDOW_ARMS,loss='raw MSE',seeds=[2026,2027,2028],epochs=20,batch_episodes=8,
        lr=1e-4,grad_clip=1.,policy_updates=0,source_sha256=hashes,collection=str(a.collection),
        reason='Preregister MSE counterpart before fresh holdout is accessed. Raw Huber does not generally elicit conditional mean.',
        test_usage='Only final20; all six arms reported. No test-based early stop or auto-RL.',familywise_candidates=12))
    write('status.json',dict(phase='waiting_for_frozen_collection'))
    start=time.monotonic()
    while True:
        statepath=a.collection/'status.json'
        state=json.loads(statepath.read_text()) if statepath.exists() else {}
        if str(state.get('phase','')).startswith('failed'):
            write('status.json',dict(phase='blocked_upstream_failure',upstream=state));raise RuntimeError('Collection failed')
        if state.get('phase') in ('fitting_frozen_critic','critic_cvt_probe_complete'):break
        if time.monotonic()-start>3*3600:raise TimeoutError('Frozen collection wait exceeded3h')
        time.sleep(15)
    if any(hashlib.sha256((code/f).read_bytes()).hexdigest()!=h for f,h in hashes.items()):raise RuntimeError('Preregistered sources changed')
    fit,test,_,_,_=load_fresh(a.collection,write_manifest=False)
    constant=float(np.mean([float(r['target'].mean()) for r in fit]))
    clock=[float(np.mean([float(r['target'][t]) for r in fit if len(r['target'])>t])) for t in range(max(len(r['target']) for r in fit))]
    results=[];begin=time.monotonic()
    for arm,spec in WINDOW_ARMS.items():
        for seed in (2026,2027,2028):
            write('status.json',dict(phase='fitting',arm=arm,seed=seed,completed=len(results),total=18))
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            model=WindowValue(fit[0]['vh'].shape[-1],spec,constant,clock);opt=torch.optim.Adam(model.parameters(),lr=1e-4);curve=[]
            for epoch in range(1,21):
                order=rng.permutation(len(fit))
                for start in range(0,len(order),8):
                    d,w,m=window_batch([fit[i] for i in order[start:start+8]])
                    v=model(w,m);loss=(((v-d['y']).square()*d['mask']).sum(-1)/d['mask'].sum(-1)).mean()
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite MSE window loss')
                    opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    if not torch.isfinite(norm):raise FloatingPointError('Nonfinite MSE window gradient')
                    opt.step()
                if epoch in (5,10,20):
                    training=evaluate(model,fit,constant,clock)
                    curve.append(dict(epoch=epoch,train_mse=float(np.mean([r['mse'] for r in training]))))
            predictions=evaluate(model,test,constant,clock)
            mse=float(np.mean([r['mse'] for r in predictions]));cm=float(np.mean([r['clock_mse'] for r in predictions]))
            row=dict(arm=arm,seed=seed,mse=mse,clock_mse=cm,skill=1-mse/cm,train_curve=curve,predictions=predictions)
            results.append(row);write(f'{arm}_seed{seed}.json',row)
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),constant=constant,clock=clock),root/f'{arm}_seed{seed}.pt')
            print(json.dumps({k:v for k,v in row.items() if k!='predictions'}),flush=True)
    aggregate={}
    for arm in WINDOW_ARMS:
        rows=[r for r in results if r['arm']==arm]
        gains=np.array([[x['clock_mse']-x['mse'] for x in sorted(r['predictions'],key=lambda x:x['id'])] for r in rows]).mean(0)
        rng=np.random.default_rng(2026);ci=np.quantile(rng.choice(gains,(10000,len(gains)),replace=True).mean(1),[.025/12,1-.025/12]).tolist()
        aggregate[arm]=dict(mse=float(np.mean([r['mse'] for r in rows])),clock_mse=rows[0]['clock_mse'],
            min_seed_skill=min(r['skill'] for r in rows),familywise_gain_ci=ci,passes=all(r['skill']>.15 for r in rows) and ci[0]>0)
    write('report.json',dict(phase='complete',arms=aggregate,seconds=time.monotonic()-begin,automatic_rl_allowed=False))
    write('status.json',dict(phase='complete',report=str(root/'report.json')))


if __name__=='__main__':main()
