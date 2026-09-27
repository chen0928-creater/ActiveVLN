"""Predeclared frozen-feature diagnostic matrix. No actor or environment update.

Cached holdout is exploratory. Report every5/10/20-epoch result, never select
an early checkpoint using test labels. Subsequent confirmation needs freshIDs.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.sapo_target_probe import load_fresh,pack_padded
from verl.trainer.ppo.return_support import ReturnSupport
from verl.workers.actor.rcvt_v2_critic import ReturnAlignedCritic


ARMS={
    'scalar_w32_d1':dict(width=32,depth=1),
    'scalar_w33_d1_matched':dict(width=33,depth=1),
    'scalar_w128_d1':dict(width=128,depth=1),
    'scalar_w256_d1':dict(width=256,depth=1),
    'scalar_w32_d2':dict(width=32,depth=2),
    'scalar_w128_d2':dict(width=128,depth=2),
    'scalar_w256_d2':dict(width=256,depth=2),
    'scalar_position_w32':dict(width=32,depth=1,position=True),
    'scalar_clock_residual_w32':dict(width=32,depth=1,clock_residual=True),
    'categorical_vonly_w32':dict(width=32,depth=1,categorical=True),
    'categorical_vonly_w128':dict(width=128,depth=1,categorical=True),
    'vq_no_transport_w32':dict(joint=True,transport=0.),
    'vq_transport_w32':dict(joint=True,transport=.1),
    'vq_transport_w32_fourupdates':dict(joint=True,transport=.1,updates=4),
}


class ValueProbe(nn.Module):
    def __init__(self,dim,arm,constant,clock):
        super().__init__()
        self.arm=arm;self.support=ReturnSupport()
        self.register_buffer('clock',torch.tensor(clock,dtype=torch.float32))
        layers=[nn.Linear(dim+int(arm.get('position',False)),arm['width']),nn.SiLU()]
        if arm['depth']==2:layers.extend([nn.Linear(arm['width'],arm['width']),nn.SiLU()])
        layers.append(nn.Linear(arm['width'],51 if arm.get('categorical') else 1))
        self.net=nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        if not arm.get('categorical') and not arm.get('clock_residual'):
            nn.init.constant_(self.net[-1].bias,constant)

    def forward(self,h):
        x=h.float()*torch.rsqrt(h.float().square().mean(-1,keepdim=True)+1e-6)
        pos=torch.arange(h.shape[1],device=h.device).expand(h.shape[:2])
        if self.arm.get('position'):x=torch.cat([x,pos[...,None]/40.],-1)
        out=self.net(x)
        if self.arm.get('categorical'):
            self.p=out.softmax(-1);return self.support.mean(self.p)
        value=out.squeeze(-1)
        if self.arm.get('clock_residual'):value=value+self.clock[pos.clamp_max(len(self.clock)-1)]
        return value


def evaluation(model,records,constant,clock,joint=False):
    rows=[]
    with torch.no_grad():
        for start in range(0,len(records),16):
            source=records[start:start+16];d=pack_padded(source)
            if joint:v,q=model.forward(d['vh'],d['qh'],d['mask'])
            else:v=model(d['vh']);q=None
            for i,row in enumerate(source):
                n=len(row['target']);y=row['target'];keep=~row['done']
                if not keep.any():keep=torch.ones_like(keep)
                t=torch.arange(n).clamp_max(len(clock)-1)
                cp=torch.tensor(clock)[t]
                item=dict(id=row['episode_id'],v_mse=float((v[i,:n][keep]-y[keep]).square().mean()),
                    allturn_v_mse=float((v[i,:n]-y).square().mean()),
                    mean_mse=float((constant-y[keep]).square().mean()),clock_mse=float((cp[keep]-y[keep]).square().mean()))
                if q is not None:item['q_mse']=float((q[i,:n][keep]-y[keep]).square().mean())
                rows.append(item)
    stats={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='id'}
    stats['skill_vs_clock']=1-stats['v_mse']/stats['clock_mse']
    return stats,rows


def fit_arm(fit,test,arm,seed,cfg,constant,clock,epochs=20):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);spec=ARMS[arm]
    data=pack_padded(fit)
    joint=spec.get('joint',False)
    if joint:
        model=ReturnAlignedCritic(data['vh'].shape[-1],{**cfg,'seed':seed,'transport_coef':spec['transport']});model.to('cpu')
        module=model.model;optimizer=model.optimizer
    else:
        model=ValueProbe(data['vh'].shape[-1],spec,constant,clock)
        module=model;optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    initial={k:v.detach().clone() for k,v in module.state_dict().items()}
    curve=[];count=0;seen=np.zeros(len(fit),dtype=int)
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(fit))
        for start in range(0,len(order),8):
            ids=order[start:start+8];seen[ids]+=1
            d={k:v[ids] for k,v in data.items()}
            b=dict(sapo_turn_mask=d['mask'],sapo_mc_return=d['y'],sapo_rewards=d['reward'],sapo_dones=d['done'])
            if joint:
                with torch.no_grad():
                    model.forward(d['vh'],d['qh'],d['mask'])
                    b['rcvt_old_pv']=model.probabilities[0].clone()
            for _ in range(spec.get('updates',1)):
                optimizer.zero_grad(set_to_none=True)
                if joint:
                    v,q=model.forward(d['vh'],d['qh'],d['mask'])
                    loss=model.loss_per_episode(v,q,b).mean()
                else:
                    v=model(d['vh'])
                    if spec.get('categorical'):
                        label=model.support.labels(d['y'])
                        error=-(label*model.p.clamp_min(1e-12).log()).sum(-1)+F.huber_loss(v/15.,d['y']/15.,reduction='none')
                    else:error=F.huber_loss(v,d['y'],reduction='none',delta=1.)
                    loss=((error*d['mask']).sum(-1)/d['mask'].sum(-1)).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite diagnostic loss')
                loss.backward()
                if joint:norm=model.step()
                else:
                    norm=float(torch.nn.utils.clip_grad_norm_(module.parameters(),1.))
                    if not np.isfinite(norm):raise FloatingPointError('Nonfinite diagnostic gradient')
                    optimizer.step()
                count+=1
        if epoch in (5,10,20) or epoch==epochs:
            train_stats,_=evaluation(model,fit,constant,clock,joint)
            test_stats,predictions=evaluation(model,test,constant,clock,joint)
            curve.append(dict(epoch=epoch,updates=count,loss=float(loss.detach()),train=train_stats,test=test_stats,
                predictions=predictions,minimum_episode_visits=int(seen.min()),maximum_episode_visits=int(seen.max())))
    change=max(float((v-initial[k]).abs().max()) for k,v in module.state_dict().items())
    if change<=0:raise RuntimeError('Probe parameters did not learn')
    return dict(arm=arm,seed=seed,parameters=sum(p.numel() for p in module.parameters()),curve=curve,
        maximum_parameter_change=change),module.state_dict()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args();root=args.run_dir.resolve()
    if not root.is_relative_to('/userdata/chenkq') or root.exists():raise ValueError('New user-owned directory required')
    root.mkdir(parents=True);torch.set_num_threads(2)
    def write(name,obj):(root/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
    from hydra import initialize_config_dir,compose
    from omegaconf import OmegaConf
    code=Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base=None,config_dir=str(code/'examples/vlnce')):
        cfg=OmegaConf.to_container(compose(config_name='rcvt_v2').rcvt,resolve=True)
    write('protocol.json',dict(source=str(args.source),arms=ARMS,seeds=[2026,2027,2028],epochs=[5,10,20],
        batch_episodes=8,learning_rate=1e-4,shuffle='complete permutation each epoch',actor_steps=0,
        mode='exploratory cached384fit/128test',selection='No early stopping. Report all cells; any winner needs freshID confirmation.',
        thresholds=dict(skill_over_clock=.15),window_pooling='Requires new capture, not present in old cache',
        scalar_loss='raw Huber delta1; not identical to categorical objective',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    fit,test,_,_,_=load_fresh(args.source,write_manifest=False)
    constant=float(np.mean([float(r['target'].mean()) for r in fit]))
    clock=[float(np.mean([float(r['target'][t]) for r in fit if len(r['target'])>t])) for t in range(max(len(r['target']) for r in fit))]
    # Reproduce the exact previous sampling algorithm, report actual coverage.
    coverage={}
    for seed in (2026,2027,2028):
        rng=np.random.default_rng(seed);used=np.zeros(len(fit),dtype=int)
        for _ in range(100):used[rng.choice(len(fit),8,replace=False)]+=1
        coverage[str(seed)]=dict(unseen=int((used==0).sum()),min_visits=int(used.min()),max_visits=int(used.max()))
    write('sampling_coverage.json',dict(old_sampling=coverage,expected_unseen=384*(1-8/384)**100,
        new_20epoch_visits_per_episode=20))
    results=[];begin=time.monotonic()
    for arm in ARMS:
        for seed in (2026,2027,2028):
            write('status.json',dict(phase='fitting',arm=arm,seed=seed,completed=len(results),total=len(ARMS)*3))
            row,state=fit_arm(fit,test,arm,seed,cfg,constant,clock)
            results.append(row);write(f'{arm}_seed{seed}.json',row)
            torch.save(dict(model=state,arm=arm,seed=seed,constant=constant,clock=clock),root/f'{arm}_seed{seed}.pt')
            print(json.dumps(dict(arm=arm,seed=seed,parameters=row['parameters'],curve=[{k:v for k,v in c.items() if k!='predictions'} for c in row['curve']])),flush=True)
    aggregate={}
    for arm in ARMS:
        members=[r for r in results if r['arm']==arm];aggregate[arm]={}
        for epoch in (5,10,20):
            cells=[next(c for c in m['curve'] if c['epoch']==epoch) for m in members]
            vector=np.array([[r['clock_mse']-r['v_mse'] for r in sorted(c['predictions'],key=lambda r:r['id'])] for c in cells]).mean(0)
            rng=np.random.default_rng(2026)
            ci=np.quantile(rng.choice(vector,(2000,len(vector)),replace=True).mean(1),[.025,.975]).tolist()
            aggregate[arm][epoch]=dict(train_mse=float(np.mean([c['train']['v_mse'] for c in cells])),
                test_mse=float(np.mean([c['test']['v_mse'] for c in cells])),clock_mse=cells[0]['test']['clock_mse'],
                skill_vs_clock=float(np.mean([c['test']['skill_vs_clock'] for c in cells])),
                min_seed_skill=min(c['test']['skill_vs_clock'] for c in cells),gain_ci95_exploratory=ci,
                parameters=members[0]['parameters'])
    report=dict(phase='complete',seconds=time.monotonic()-begin,aggregate=aggregate,
        exploratory=True,automatic_rl_allowed=False,provisional_candidates=[a for a in aggregate if aggregate[a][20]['min_seed_skill']>.15],
        limitations=['Same previously inspected holdout; unadjusted intervals are exploratory, not familywise significance.',
                     'Raw-Huber scalar vs CE categorical changes both target representation and loss.',
                     'Plateaus cannot alone prove no information in Qwen; optimization/noise/extraction remain alternatives.'])
    write('report.json',report)
    with (root/'curves.csv').open('w') as f:
        out=csv.writer(f);out.writerow(['arm','epoch','parameters','train_mse','test_mse','clock_mse','skill_vs_clock'])
        for arm,curve in aggregate.items():
            for epoch,r in curve.items():out.writerow([arm,epoch,*[r[k] for k in ('parameters','train_mse','test_mse','clock_mse','skill_vs_clock')]])
    text='# Frozen official350 representation diagnostics\n\nExploratory cached train split, not navigationSR or fresh confirmation.\n\n|Arm|Train@5|Test@5|Train@20|Test@20|Skill over clock@20|\n|---|---:|---:|---:|---:|---:|\n'
    for arm,c in aggregate.items():text+=f'|{arm}|{c[5]["train_mse"]:.2f}|{c[5]["test_mse"]:.2f}|{c[20]["train_mse"]:.2f}|{c[20]["test_mse"]:.2f}|{c[20]["skill_vs_clock"]:.1%}|\n'
    (root/'REPORT.md').write_text(text)
    write('status.json',dict(phase='complete',report=str(root/'REPORT.md'),provisional_candidates=report['provisional_candidates']))


if __name__=='__main__':main()
