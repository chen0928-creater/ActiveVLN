"""V-first readiness. Every gate still uses PREVIOUS completed batches."""
import math
import torch
from verl.trainer.ppo.return_support import ReturnSupport
from verl.trainer.ppo.sapo_cvt import js_divergence


def gates(state,required_skill=.2,min_batches=10):
    result=dict(v=0.,q=0.,transport=0.,v_skill=0.,q_skill=0.)
    if not state:return result
    base=min(state['zero_mse'],state['mean_mse'])
    for name in ('v','q'):
        skill=1-state[f'{name}_mse']/(base+1e-8)
        result[f'{name}_skill']=skill
        if state['batches']>=min_batches and base>1e-8:
            result[name]=min(1.,max(0.,skill/required_skill))
    result['transport']=min(result['v'],result['q'])
    return result


@torch.no_grad()
def controlled_credit_v2(rewards,dones,mask,old_v,old_pv,old_pq,cfg):
    from verl.trainer.ppo.sapo import compute_ra_gae
    r=cfg['rcvt'];s=ReturnSupport(r['return_atoms'],r['r_max'],r['gamma']).to(old_v.device)
    gate=cfg['_rcvt_gates']
    for p in (old_pv,old_pq):
        if p.shape!=(*old_v.shape,s.atoms) or not torch.isfinite(p).all() or (p<0).any():raise ValueError('Invalid return distribution')
        torch.testing.assert_close(p.sum(-1),torch.ones_like(old_v),atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(s.mean(old_pv)[mask],old_v[mask],atol=2e-5,rtol=2e-5)
    valid=mask[:,:-1]&mask[:,1:]&~dones[:,:-1].bool()
    teacher=s.bellman_project(old_pv[:,1:],rewards[:,:-1],dones[:,:-1])
    js=torch.zeros_like(old_v)
    js[:,:-1]=js_divergence(old_pq[:,:-1],teacher).clamp_min(0)/math.log(2)*valid
    agreement=torch.exp(-js/r['js_tau'])
    ready=cfg['lambda_max']-agreement*(cfg['lambda_max']-cfg['lambda_min'])
    lam=(1-gate['transport'])*cfg['lambda_base']+gate['transport']*ready
    veff=gate['v']*old_v
    nxt=torch.zeros_like(veff);nxt[:,:-1]=veff[:,1:]
    delta=(rewards+cfg['gamma']*(~dones.bool())*nxt-veff)*mask
    return compute_ra_gae(delta,dones,mask,cfg['gamma'],lam),delta,lam,gate['transport']*agreement,js,veff
