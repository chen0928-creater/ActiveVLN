"""Replicated FP32 selected critic; deliberately outside FSDP/vLLM parameters.

The navigation backbone receives PPO gradients. Critic heads learn on detached
current features, with explicit averaged gradient synchronization. This is a
decoupled online transfer experiment, not the original joint SAPO objective.
"""
import hashlib
from pathlib import Path

import torch
import torch.distributed as dist

from tools.sapo_online_factory import make_model, ARMS
from verl.trainer.ppo.sapo_cvt import OutcomeCritic, categorical_kl


class SelectedCritic:
    def __init__(self, path, expected_sha):
        path=Path(path).resolve()
        if not path.is_relative_to('/userdata/chenkq'):
            raise ValueError('Selected critic must be a local user-owned checkpoint')
        self.sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if self.sha!=expected_sha:
            raise ValueError('Selected critic checksum mismatch')
        self.initial=torch.load(path,map_location='cpu',weights_only=False)
        self.arm=self.initial['arm']
        if self.arm not in ARMS or self.initial['seed']!=2026:
            raise ValueError('Require a declared candidate with preselected seed2026')
        s=self.initial
        self.model=make_model(self.arm,s['delta'],s['scale'],s['constant'],s['prior']).float()
        self.model.load_state_dict(s['model'],strict=True)
        self.anchor={k:p.detach().clone() for k,p in self.model.named_parameters()}
        # Fresh optimizer is intentional; do not transfer offline minibatch momentum.
        self.optimizer=None
        self.online_steps=0
        self.probabilities=None
        self.rho=0.

    def to(self,device):
        if self.optimizer is not None and next(self.model.parameters()).device!=device:
            raise RuntimeError('Do not move an initialized selected-critic optimizer')
        self.model.to(device)
        if self.optimizer is None:
            self.optimizer=torch.optim.Adam(self.model.parameters(),lr=1e-4)
        return self

    def forward(self,vh,qh,mask):
        if self.arm=='rcvt':
            from verl.trainer.ppo.rcvt import scale_gradient
            vh,qh=scale_gradient(vh,self.rho),scale_gradient(qh,self.rho)
        elif vh.requires_grad or qh.requires_grad:
            raise RuntimeError('Selected critic must receive detached backbone features')
        self.to(vh.device)
        with torch.autocast(device_type=vh.device.type,enabled=False):
            if isinstance(self.model,OutcomeCritic):
                self.probabilities=self.model.distributions(vh.float(),qh.float())
                v,q=[self.model.support.mean(p) for p in self.probabilities]
            else:
                self.probabilities=None
                v,q=self.model(vh.float(),qh.float())
        return v*mask,q*mask

    def loss_per_episode(self,v,q,b):
        mask=b['sapo_turn_mask'].bool()
        if self.arm in ('shared_td1','independent_td1','independent_n5'):
            # n5's first100 offline updates already happened (checkpoint300).
            vt,qt=b['sapo_v_target'].detach(),b['sapo_q_target'].detach()
        else:
            vt=qt=b['sapo_mc_return'].detach()
        error=.5*((v-vt).square()+(q-qt).square())/225
        if isinstance(self.model,OutcomeCritic):
            pv,pq=self.probabilities
            labels=torch.zeros_like(pv)
            for i in range(len(v)):
                n=int(mask[i].sum())
                rewards=b['sapo_rewards'][i,:n]
                if n<1 or (rewards[:-1]!=0).any():
                    raise ValueError('Expected nonempty terminal-only reward trajectory')
                labels[i,:n]=self.model.support.labels(rewards[-1].expand(n),
                    torch.arange(n-1,-1,-1,device=v.device),
                    b['task_success'][i].bool().reshape(()).expand(n))
                torch.testing.assert_close(self.model.support.mean(labels[i,:n]),
                    b['sapo_mc_return'][i,:n],atol=1e-5,rtol=1e-5)
            error=error-.5*(labels*(pv.clamp_min(1e-12).log()+pq.clamp_min(1e-12).log())).sum(-1)
        loss=(error*mask).sum(-1)/mask.sum(-1)
        if self.arm in ('cvt_transport','residual_transport','rcvt'):
            pv,pq=self.probabilities
            source=b['rcvt_old_pv'] if self.arm=='rcvt' else pv
            teacher=self.model.support.shift(source[:,1:].detach())
            valid=mask[:,:-1]&mask[:,1:]&~b['sapo_dones'][:,:-1].bool()
            loss=loss+.1*(categorical_kl(teacher,pq[:,:-1])*valid).sum(-1)/valid.sum(-1).clamp_min(1)
        penalty=sum((p-self.anchor[k].to(p.device)).square().sum() for k,p in self.model.named_parameters())
        return loss+1e-3*penalty

    def step(self):
        world=dist.get_world_size() if dist.is_initialized() else 1
        for p in self.model.parameters():
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise FloatingPointError('Missing/nonfinite selected critic gradient')
            if world>1:
                dist.all_reduce(p.grad)
                p.grad.div_(world)
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        if not torch.isfinite(norm) or norm<=0:
            raise FloatingPointError('Invalid/zero selected critic gradient norm')
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.online_steps+=1
        if world>1:
            for p in self.model.parameters():
                expected=p.detach().clone()
                dist.broadcast(expected,src=0)
                if not torch.equal(expected,p.detach()):
                    raise RuntimeError('Selected critic replicas diverged after averaged update')
        self.probabilities=None
        return float(norm)

    def max_change(self):
        return max(float((p.detach()-self.anchor[k].to(p.device)).abs().max())
                   for k,p in self.model.named_parameters())

    def save(self,path):
        state=dict(source_sha=self.sha,arm=self.arm,online_steps=self.online_steps,
            model={k:v.detach().cpu() for k,v in self.model.state_dict().items()},
            optimizer=self.optimizer.state_dict(),anchor=self.anchor,initial=self.initial)
        torch.save(state,path)

    def load(self,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state['source_sha']!=self.sha or state['arm']!=self.arm:
            raise ValueError('Critic reload provenance mismatch')
        self.model.load_state_dict(state['model'],strict=True)
        self.to(next(self.model.parameters()).device)
        self.optimizer.load_state_dict(state['optimizer'])
        self.anchor=state['anchor']
        self.online_steps=state['online_steps']
