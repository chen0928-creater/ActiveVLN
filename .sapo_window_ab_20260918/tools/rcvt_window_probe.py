"""New TRAIN episode capture protocol and preregistered window-readout comparison.

No policy optimizer, no val613. New holdout opened only for final20-epoch scores.
Window matrix is preregistered, not an independent confirmation of a postselected winner.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.sapo_target_probe import TRAIN,load_fresh,pack_padded
from tools.rcvt_representation_probe import ValueProbe,ARMS

BASE=Path('/userdata/chenkq/rae_vln/logs/activevln_sapo')
WINDOW_ARMS={'single_scalar32':dict(k=1,clock=False),'single_clock32':dict(k=1,clock=True),
    'mean8_clock32':dict(k=8,clock=True),'mean16_clock32':dict(k=16,clock=True),
    'attention8_clock32':dict(k=8,clock=True,attention=True),'attention16_clock32':dict(k=16,clock=True,attention=True)}


def prepare(run):
    import pyarrow.parquet as pq
    previous=json.loads((BASE/'cvt_ablations_0123_20260917/fresh512/target_protocol.json').read_text())
    excluded=set(previous['excluded_prior_ids']+previous['fit_episode_ids']+previous['test_episode_ids'])
    for name in ('residual_official350_100_0123_20260917','rcvt_official350_100_0123_20260918'):
        p=BASE/name/'formal100/checkpoints/rollout.jsonl'
        if p.exists():
            for line in p.open():
                excluded.update(str(r['episode_id']) for r in json.loads(line)['info'])
    table=pq.read_table(TRAIN);info=table.column('extra_info').to_pylist()
    eligible=[i for i,r in enumerate(info) if r['split']=='train' and str(r['episode_id']) not in excluded]
    rng=np.random.default_rng(2026091803);selected=rng.permutation(eligible)[:512].tolist()
    ids=[str(info[i]['episode_id']) for i in selected]
    if len(ids)!=512 or len(set(ids))!=512:raise RuntimeError('Need512 distinct unexamined train episodes')
    if (run/'target_protocol.json').exists():raise FileExistsError('Do not overwrite selection')
    pq.write_table(table.take(rng.permutation(selected).tolist()),run/'train512.parquet')
    protocol=dict(fit_episode_ids=ids[:384],test_episode_ids=ids[384:],excluded_prior_ids=sorted(excluded),
        subset_sha256=hashlib.sha256((run/'train512.parquet').read_bytes()).hexdigest(),source_parquet=str(TRAIN),
        source_sha256=hashlib.sha256(TRAIN.read_bytes()).hexdigest(),policy_optimizer_steps=0,benchmark_episodes=0,
        window_tokens=16,window_arms=WINDOW_ARMS,epochs=20,seeds=[2026,2027,2028],readout='frozen official350 final-layer pre-action hidden',
        gate='V MSE < .85 clock MSE on all3 seeds AND familywise bootstrap lower gain bound>0',
        selection='Final20 only; six preregistered candidates on new holdout; report all, no adaptive early stop')
    (run/'target_protocol.json').write_text(json.dumps(protocol,indent=2))
    print(f'PREPARED new512 train episodes excluding{len(excluded)} previously examined IDs',flush=True)


class WindowValue(nn.Module):
    def __init__(self,dim,spec,constant,clock):
        super().__init__();self.spec=spec
        arm=ARMS['scalar_clock_residual_w32'] if spec['clock'] else ARMS['scalar_w32_d1']
        self.value=ValueProbe(dim,arm,constant,clock)
        self.query=nn.Parameter(torch.zeros(dim)) if spec.get('attention') else None

    def forward(self,w,mask):
        k=self.spec['k'];w=w[:,:,-k:].float();mask=mask[:,:,-k:]
        if self.query is None:
            h=(w*mask[...,None]).sum(-2)/mask.sum(-1).clamp_min(1)[...,None]
        else:
            normalized=w*torch.rsqrt(w.square().mean(-1,keepdim=True)+1e-6)
            score=(normalized*self.query).sum(-1)/np.sqrt(w.shape[-1])
            score=score.masked_fill(~mask,-1e9)
            weights=score.softmax(-1)*mask
            h=(weights[...,None]*w).sum(-2)
        return self.value(h)


def window_batch(records):
    d=pack_padded(records);n,t,dim=d['vh'].shape
    w=torch.zeros(n,t,16,dim,dtype=torch.float16);m=torch.zeros(n,t,16,dtype=torch.bool)
    for i,r in enumerate(records):
        length=len(r['target']);w[i,:length]=r['vwindow'];m[i,:length]=r['window_mask']
    return d,w,m


@torch.no_grad()
def evaluate(model,records,constant,clock):
    result=[]
    for start in range(0,len(records),8):
        rows=records[start:start+8];d,w,m=window_batch(rows);v=model(w,m)
        for i,r in enumerate(rows):
            use=~r['done']
            if not use.any():use=torch.ones_like(use)
            y=r['target'];n=len(y)
            cp=torch.tensor(clock)[torch.arange(n).clamp_max(len(clock)-1)]
            result.append(dict(id=r['episode_id'],mse=float((v[i,:n][use]-y[use]).square().mean()),
                clock_mse=float((cp[use]-y[use]).square().mean()),mean_mse=float((constant-y[use]).square().mean())))
    return result


def fit(run):
    out=run/'window_fits';out.mkdir()
    fitrows,test,_,_,_=load_fresh(run,write_manifest=False);torch.set_num_threads(2)
    if any('vwindow' not in r for r in fitrows+test):raise RuntimeError('Missing captured windows')
    constant=float(np.mean([float(r['target'].mean()) for r in fitrows]))
    clock=[float(np.mean([float(r['target'][t]) for r in fitrows if len(r['target'])>t])) for t in range(max(len(r['target']) for r in fitrows))]
    allresults=[]
    for name,spec in WINDOW_ARMS.items():
        for seed in (2026,2027,2028):
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            model=WindowValue(fitrows[0]['vh'].shape[-1],spec,constant,clock)
            opt=torch.optim.Adam(model.parameters(),lr=1e-4);curve=[];begin=time.monotonic()
            for epoch in range(1,21):
                order=rng.permutation(len(fitrows))
                for start in range(0,len(order),8):
                    rows=[fitrows[i] for i in order[start:start+8]];d,w,m=window_batch(rows)
                    v=model(w,m);loss=((F.huber_loss(v,d['y'],reduction='none')*d['mask']).sum(-1)/d['mask'].sum(-1)).mean()
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite window loss')
                    opt.zero_grad(set_to_none=True);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    if not torch.isfinite(norm):raise FloatingPointError('Nonfinite window gradient')
                    opt.step()
                if epoch in (5,10,20):
                    errors=evaluate(model,fitrows,constant,clock)
                    curve.append(dict(epoch=epoch,train_mse=float(np.mean([r['mse'] for r in errors]))))
            predictions=evaluate(model,test,constant,clock)
            mse=float(np.mean([r['mse'] for r in predictions]));cm=float(np.mean([r['clock_mse'] for r in predictions]))
            row=dict(arm=name,seed=seed,mse=mse,clock_mse=cm,skill=1-mse/cm,train_curve=curve,seconds=time.monotonic()-begin,predictions=predictions)
            allresults.append(row);(out/f'{name}_seed{seed}.json').write_text(json.dumps(row,indent=2))
            torch.save(model.state_dict(),out/f'{name}_seed{seed}.pt')
            print(json.dumps({k:v for k,v in row.items() if k!='predictions'}),flush=True)
    aggregate={}
    for name in WINDOW_ARMS:
        rows=[r for r in allresults if r['arm']==name]
        gains=np.array([[p['clock_mse']-p['mse'] for p in sorted(r['predictions'],key=lambda p:p['id'])] for r in rows]).mean(0)
        rng=np.random.default_rng(2026)
        ci=np.quantile(rng.choice(gains,(10000,len(gains)),replace=True).mean(1),[.025/len(WINDOW_ARMS),1-.025/len(WINDOW_ARMS)]).tolist()
        aggregate[name]=dict(mse=float(np.mean([r['mse'] for r in rows])),clock_mse=rows[0]['clock_mse'],
            min_seed_skill=min(r['skill'] for r in rows),familywise_gain_ci=ci,
            passes=all(r['skill']>.15 for r in rows) and ci[0]>0)
    report=dict(phase='complete',arms=aggregate,actor_updates=0,benchmark_episodes=0,automatic_rl_allowed=False,
        caveat='New train-episode holdout, not navigation or unseen-scene evaluation. Window only tests nearby final-layer context.')
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','smoke','fit'],required=True)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--source',type=Path);p.add_argument('--device');a=p.parse_args()
    if a.phase=='prepare':prepare(a.run_dir)
    elif a.phase=='fit':fit(a.run_dir)
    else:
        from tests.trainer.test_representation_probe import TestRepresentationProbe
        import unittest
        result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(TestRepresentationProbe))
        if not result.wasSuccessful():raise RuntimeError('Window unit tests failed')


if __name__=='__main__':main()
