"""Return-aligned RCVT, fresh uniform prior; old RCVT class unchanged."""
import hashlib
import json
import torch
from torch import nn
from torch.nn import functional as F

from verl.trainer.ppo.return_support import ReturnSupport
from verl.trainer.ppo.sapo_cvt import OutcomeCritic,categorical_kl
from verl.workers.actor.rcvt_critic import RCVTCritic


class ReturnCritic(OutcomeCritic):
    def __init__(self,dim,cfg):
        nn.Module.__init__(self)
        self.support=ReturnSupport(cfg['return_atoms'],cfg['r_max'],cfg['gamma'])
        width=cfg['critic_width']
        self.projector=nn.Sequential(nn.Linear(dim,width),nn.SiLU())
        self.state=nn.Linear(width,self.support.atoms)
        self.residual=nn.Sequential(nn.Linear(width*2,width),nn.SiLU(),nn.Linear(width,self.support.atoms))
        for layer in (self.state,self.residual[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.residual_norm=None

    def distributions(self,vh,qh):
        if vh.shape!=qh.shape or vh.ndim!=3:
            raise ValueError('Require batched causal features')
        rms=lambda x:x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)
        u,v=self.projector(rms(vh)),self.projector(rms(qh))
        lv=self.state(u)
        residual=self.residual(torch.cat([u,v-u],-1))
        self.residual_norm=(residual-residual.mean(-1,keepdim=True)).detach().norm(dim=-1)
        return lv.softmax(-1),(lv.detach()+residual).softmax(-1)

    def prior_logits(self,positions):
        # Compatibility diagnostic: uniform constant prior, NOT a learned clock baseline.
        return torch.zeros(*positions.shape,self.support.atoms,device=positions.device)


class ReturnAlignedCritic(RCVTCritic):
    def __init__(self,dim,cfg):
        self.cfg=dict(cfg)
        self.sha=hashlib.sha256(json.dumps(dict(dim=dim,cfg=self.cfg),sort_keys=True).encode()).hexdigest()
        self.arm='rcvt'
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(cfg.get('seed',2026)))
            self.model=ReturnCritic(dim,cfg).float()
        self.initial=dict(dim=dim,cfg=self.cfg,arm='return_aligned_rcvt')
        self.anchor={k:p.detach().clone() for k,p in self.model.named_parameters()}
        self.optimizer=None;self.online_steps=0;self.probabilities=None;self.rho=0.;self.loss_metrics={}

    def loss_per_episode(self,v,q,b):
        mask=b['sapo_turn_mask'].bool()
        if (~mask.any(-1)).any():raise ValueError('Empty critic episode')
        reward=b['sapo_rewards'];done=b['sapo_dones'].bool()
        if (reward[mask&~done]!=0).any():raise ValueError('This protocol remains terminal-only')
        y=b['sapo_mc_return'].detach()
        labels=self.model.support.labels(y)
        torch.testing.assert_close(self.model.support.mean(labels)[mask],y[mask],atol=2e-5,rtol=2e-5)
        pv,pq=self.probabilities
        mean=lambda x:(x*mask).sum(-1)/mask.sum(-1)
        nllv=-(labels*pv.clamp_min(1e-12).log()).sum(-1)
        nllq=-(labels*pq.clamp_min(1e-12).log()).sum(-1)
        # Huber delta=1 on normalized returns. Its scale is reported, not claimed
        # equivalent to raw MSE or guaranteed to dominate cross entropy.
        huber=F.huber_loss(v/15,y/15,reduction='none',delta=1.)+F.huber_loss(q/15,y/15,reduction='none',delta=1.)
        valid=mask[:,:-1]&mask[:,1:]&~done[:,:-1]
        teacher=self.model.support.bellman_project(b['rcvt_old_pv'][:,1:].detach(),reward[:,:-1],done[:,:-1])
        trans=(categorical_kl(teacher,pq[:,:-1])*valid).sum(-1)/valid.sum(-1).clamp_min(1)
        loss=self.cfg['return_ce_coef']*mean(nllv+nllq)+self.cfg['mean_coef']*mean(huber)+self.cfg['transport_coef']*trans
        with torch.no_grad():
            self.loss_metrics={k:float(x.mean()) for k,x in dict(return_nll_v=mean(nllv),return_nll_q=mean(nllq),
                mean_huber=mean(huber),mean_mse_v=mean((v-y).square()),mean_mse_q=mean((q-y).square()),
                transport_kl=trans,q_minus_v=mean(q-v),residual_logit_norm=mean(self.model.residual_norm)).items()}
        return loss
