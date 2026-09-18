"""Fresh RMS-normalized outcome critic; never registered in the VLM/FSDP."""
import hashlib
import json
import torch
from torch import nn

from verl.trainer.ppo.sapo_cvt import OutcomeCritic, OutcomeSupport, categorical_kl
from verl.workers.actor.selected_critic import SelectedCritic


class RCVTOutcomeCritic(OutcomeCritic):
    def __init__(self, dim, cfg):
        nn.Module.__init__(self)
        self.support=OutcomeSupport(horizon=cfg['horizon'], reward_bins=cfg['reward_bins'],
                                    r_max=cfg['r_max'], gamma=cfg['gamma'])
        self.success_mass=float(cfg['prior_success_mass'])
        if not 0 < self.success_mass < 1:
            raise ValueError('Invalid pessimistic prior')
        w=cfg['critic_width']
        self.projector=nn.Sequential(nn.Linear(dim,w),nn.SiLU())
        self.state=nn.Linear(w,self.support.atoms)
        self.residual=nn.Sequential(nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,self.support.atoms))
        for layer in (self.state,self.residual[-1]):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        self.residual_norm=None

    def prior_logits(self, positions):
        n=(self.support.horizon-positions+1)*self.support.reward_bins
        logits=torch.log(self.success_mass/n.float())[...,None].expand(*positions.shape,self.support.atoms).clone()
        logits[...,0]=torch.log(torch.tensor(1-self.success_mass,device=positions.device))
        return self.support.mask_logits(logits,positions)

    def distributions(self, vh, qh):
        if vh.shape!=qh.shape or vh.ndim!=3:
            raise ValueError('Aligned batched causal features required')
        rms=lambda h: h.float()*torch.rsqrt(h.float().square().mean(-1,keepdim=True)+1e-6)
        u,v=self.projector(rms(vh)),self.projector(rms(qh))
        positions=torch.arange(vh.shape[1],device=vh.device).expand(vh.shape[:2])
        lv=self.prior_logits(positions)+self.state(u)
        residual=self.residual(torch.cat([u,v-u],-1))
        self.residual_norm=(residual-residual.mean(-1,keepdim=True)).detach().norm(dim=-1)
        lq=lv.detach()+residual
        return [self.support.mask_logits(x,positions).softmax(-1) for x in (lv,lq)]


class RCVTCritic(SelectedCritic):
    def __init__(self, dim, cfg):
        self.cfg=dict(cfg)
        self.sha=hashlib.sha256(json.dumps(dict(dim=dim,cfg=self.cfg),sort_keys=True).encode()).hexdigest()
        self.arm='rcvt'
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            self.model=RCVTOutcomeCritic(dim,self.cfg).float()
        self.initial=dict(dim=dim,cfg=self.cfg,seed=2026,arm='rcvt')
        self.anchor={k:p.detach().clone() for k,p in self.model.named_parameters()}
        self.optimizer=None
        self.online_steps=0
        self.probabilities=None
        self.rho=0.
        self.loss_metrics={}

    def loss_per_episode(self,v,q,b):
        mask=b['sapo_turn_mask'].bool()
        pv,pq=self.probabilities
        labels=torch.zeros_like(pv)
        for i in range(len(v)):
            n=int(mask[i].sum())
            r=b['sapo_rewards'][i,:n]
            if n<1 or (r[:-1]!=0).any():
                raise ValueError('RCVT v1 requires terminal-only reward')
            labels[i,:n]=self.model.support.labels(r[-1].expand(n),
                torch.arange(n-1,-1,-1,device=v.device),b['task_success'][i].bool().reshape(()).expand(n))
        torch.testing.assert_close(self.model.support.mean(labels)[mask],b['sapo_mc_return'][mask],atol=1e-5,rtol=1e-5)
        mean=lambda x:(x*mask).sum(-1)/mask.sum(-1)
        nllv=-(labels*pv.clamp_min(1e-12).log()).sum(-1)
        nllq=-(labels*pq.clamp_min(1e-12).log()).sum(-1)
        mv=(v-b['sapo_mc_return'].detach()).square()
        mq=(q-b['sapo_mc_return'].detach()).square()
        valid=mask[:,:-1]&mask[:,1:]&~b['sapo_dones'][:,:-1].bool()
        teacher=self.model.support.shift(b['rcvt_old_pv'][:,1:].detach())
        trans=(categorical_kl(teacher,pq[:,:-1])*valid).sum(-1)/valid.sum(-1).clamp_min(1)
        loss=self.cfg['outcome_coef']*mean(nllv+nllq)+self.cfg['mean_coef']*mean((mv+mq)/(2*self.cfg['r_max']**2))+self.cfg['transport_coef']*trans
        with torch.no_grad():
            self.loss_metrics={k:float(x.mean()) for k,x in dict(outcome_nll_v=mean(nllv),outcome_nll_q=mean(nllq),
                mean_mse_v=mean(mv),mean_mse_q=mean(mq),transport_kl=trans,
                success_prob_v=mean(1-pv[...,0]),success_prob_q=mean(1-pq[...,0]),
                q_minus_v=mean(q-v),residual_logit_norm=mean(self.model.residual_norm)).items()}
        return loss
