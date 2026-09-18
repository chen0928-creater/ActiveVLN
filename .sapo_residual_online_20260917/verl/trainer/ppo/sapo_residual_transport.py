"""Action-conditioned logit residual critic; NOT a causal-effect estimator.

Autoregressive pre/post-action states are observational features. Their
difference is not an environment-state delta, and Q-V is not identified as a
counterfactual action effect from these single-action trajectories.
"""
import torch
from torch import nn

from verl.trainer.ppo.sapo_cvt import OutcomeCritic, OutcomeSupport, js_divergence


class ResidualOutcomeCritic(OutcomeCritic):
    """pQ=softmax(lV+residual(hV,hQ-hV)); initialized with pQ==pV.

    detach_state=True is an ablation isolating Q-loss feedback into the V head.
    use_action=False retains identical parameter count but removes action input.
    """
    def __init__(self, scale, prior, horizon=40, width=16, *, use_action=True, detach_state=False,
                 shared_encoder=True):
        nn.Module.__init__(self)
        self.support=OutcomeSupport(horizon=horizon)
        if prior.shape!=(self.support.atoms,) or not torch.isfinite(prior).all() or (prior<=0).any():
            raise ValueError('Positive finite FIT-only prior required')
        if not torch.isfinite(scale).all() or (scale<=0).any():
            raise ValueError('Positive finite FIT-only feature scales required')
        self.register_buffer('scale',scale.clone())
        self.use_action,self.detach_state=use_action,detach_state
        self.encoder=nn.Sequential(nn.Linear(len(scale),width),nn.SiLU()) if shared_encoder else nn.Identity()
        encoded_dim=width if shared_encoder else len(scale)
        self.state=nn.Sequential(nn.Linear(encoded_dim,width),nn.SiLU(),nn.Linear(width,self.support.atoms))
        self.residual=nn.Sequential(nn.Linear(2*encoded_dim,width),nn.SiLU(),nn.Linear(width,self.support.atoms))
        nn.init.zeros_(self.state[-1].weight)
        with torch.no_grad():self.state[-1].bias.copy_((prior/prior.sum()).log())
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def distributions(self,vh,qh):
        if vh.shape!=qh.shape or vh.ndim<2:
            raise ValueError('Aligned pre/post-action features required')
        with torch.autocast(device_type=vh.device.type,enabled=False):
            x=self.encoder(vh.float()/self.scale)
            diff=self.encoder(qh.float()/self.scale)-x if self.use_action else torch.zeros_like(x)
            lv=self.state(x)
            residual=self.residual(torch.cat([x,diff],-1))
            # Softmax logits have a constant-offset gauge; center the residual
            # for interpretable scale diagnostics, not to claim causal identity.
            residual=residual-residual.mean(-1,keepdim=True)
            lq=(lv.detach() if self.detach_state else lv)+residual
            positions=torch.arange(vh.shape[-2],device=vh.device).expand(vh.shape[:-1])
            return [self.support.mask_logits(logits,positions).softmax(-1) for logits in (lv,lq)]


@torch.no_grad()
def disagreement_lambda(js,mask,*,validated=False,base=.95,minimum=.95,maximum=1.,tau=.1):
    """Diagnostic candidate only. Defaults to fixed lambda until validated.

    A low JS is consistency, NOT calibration. Production actors do not call
    this function. Terminal/padding handling remains the responsibility of GAE.
    """
    if tau<=0 or not 0<=minimum<=base<=maximum<=1 or js.shape!=mask.shape:
        raise ValueError('Invalid reliability parameters')
    if not torch.isfinite(js[mask]).all() or (js[mask]<-1e-6).any():
        raise ValueError('Nonfinite/negative JS')
    values=minimum+(1-torch.exp(-js.clamp_min(0)/tau))*(maximum-minimum)
    return (values if validated else torch.full_like(js,base))*mask
