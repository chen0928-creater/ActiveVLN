"""Delayed, pre-update calibration for reliability-controlled critic usage.

No evaluation labels, no fitted-current-batch predictions, no JS-as-accuracy.
Statistics weight episodes equally, then turns equally within each episode.
"""
import math
from collections import defaultdict

import torch


def readiness(state, required_skill=.20, min_batches=10):
    if not state or state['batches'] < min_batches:
        return 0.
    base = min(state[k] for k in ('zero_mse', 'mean_mse'))
    if base <= 1e-8:
        return 0.
    skill = 1 - .5*(state['v_mse']+state['q_mse']) / (base+1e-8)
    return min(1., max(0., skill / required_skill))


def update_readiness(state, evidence, decay=.95):
    if not 0 <= decay < 1 or not evidence:
        raise ValueError('Invalid readiness update')
    historical_mean = state['return_mean'] if state else 0.
    groups = defaultdict(list)
    for row in evidence:
        groups[row['trajectory_id']].append(row)
    stats = defaultdict(float)
    for rows in groups.values():
        for r in rows:
            y = r['mc_return']
            values = dict(return_mean=y, zero_mse=y*y,
                mean_mse=(y-historical_mean)**2, clock_mse=(y-r['clock_value'])**2,
                v_mse=(y-r['v_old'])**2, q_mse=(y-r['q_old'])**2)
            for k, v in values.items():
                if not math.isfinite(v):
                    raise ValueError('Nonfinite readiness evidence')
                stats[k] += v / len(rows) / len(groups)
    result = {k: decay*state[k]+(1-decay)*v if state else v for k,v in stats.items()}
    result['batches'] = (state['batches'] if state else 0) + 1
    result['episodes'] = (state['episodes'] if state else 0) + len(groups)
    prior_count = state['episodes'] if state else 0
    result['return_mean'] = (historical_mean*prior_count+stats['return_mean']*len(groups))/result['episodes']
    return result


def scale_gradient(x, rho):
    if not 0 <= rho <= .1:
        raise ValueError('Critic gradient scale outside supported range')
    return x.detach() + float(rho) * (x - x.detach())


@torch.no_grad()
def controlled_credit(rewards, dones, mask, old_v, old_pv, old_pq, cfg):
    if cfg['rcvt'].get('version',1)==2:
        from verl.trainer.ppo.rcvt_v2 import controlled_credit_v2
        return controlled_credit_v2(rewards,dones,mask,old_v,old_pv,old_pq,cfg)
    from verl.trainer.ppo.sapo import compute_ra_gae
    from verl.trainer.ppo.sapo_cvt import OutcomeSupport, js_divergence
    gate = float(cfg['_critic_readiness_gate'])
    if not 0 <= gate <= 1:
        raise ValueError('Readiness gate out of range')
    support = OutcomeSupport(reward_bins=int(cfg['rcvt']['reward_bins'])).to(old_v.device)
    if float(cfg['gamma']) != support.gamma:
        raise ValueError('Critic support/GAE discount mismatch')
    for p in (old_pv, old_pq):
        if p.shape != (*old_v.shape, support.atoms) or not torch.isfinite(p).all() or (p < 0).any():
            raise ValueError('Invalid frozen outcome distribution')
        torch.testing.assert_close(p.sum(-1), torch.ones_like(old_v), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(support.mean(old_pv)[mask], old_v[mask], atol=2e-5, rtol=2e-5)
    valid = mask[:, :-1] & mask[:, 1:] & ~dones[:, :-1].bool()
    js = torch.zeros_like(old_v)
    js[:, :-1] = js_divergence(old_pq[:, :-1], support.shift(old_pv[:, 1:])).clamp_min(0) / math.log(2) * valid
    agreement = torch.exp(-js / float(cfg['rcvt']['js_tau']))
    ready_lambda = float(cfg['lambda_max'])-agreement*(float(cfg['lambda_max'])-float(cfg['lambda_min']))
    lambdas = (1-gate)*float(cfg['lambda_base'])+gate*ready_lambda
    confidence = gate*agreement
    effective_v = gate * old_v
    next_v = torch.zeros_like(effective_v)
    next_v[:, :-1] = effective_v[:, 1:]
    delta = (rewards + float(cfg['gamma']) * (~dones.bool()) * next_v - effective_v) * mask
    advantage = compute_ra_gae(delta, dones, mask, cfg['gamma'], lambdas)
    return advantage, delta, lambdas, confidence, js, effective_v


def prepare_rcvt_batch(data, cfg, step, state):
    """Build credit before update, return pending state to commit AFTER update."""
    from verl.trainer.ppo.sapo import prepare_sapo_batch
    for info in data.non_tensor_batch['info']:
        for turn in info['sapo_turns']:
            if turn['termination_type']=='environment_failure' and turn.get('environment_reason')=='unexpected format.':
                turn['termination_type']='invalid_action_failure'
    cfg = dict(cfg)
    cfg['_critic_readiness_gate'] = readiness(state, cfg['rcvt']['readiness_full_skill'], cfg['rcvt']['readiness_min_batches'])
    v2=cfg['rcvt'].get('version',1)==2
    if v2:
        from verl.trainer.ppo.rcvt_v2 import gates
        cfg['_rcvt_gates']=gates(state,cfg['rcvt']['readiness_full_skill'],cfg['rcvt']['readiness_min_batches'])
        cfg['_critic_readiness_gate']=cfg['_rcvt_gates']['transport']
    metrics, evidence = prepare_sapo_batch(data, cfg, step)
    for row in evidence:
        if row['termination_type'] in ('timeout', 'environment_failure'):
            raise RuntimeError('Infrastructure failure is NOT a negative reward example; stop and recover rollout')
    next_state = update_readiness(state, evidence, cfg['rcvt']['readiness_ema'])
    for k,v in next_state.items():
        metrics[f'rcvt/readiness_next_{k}'] = v
    base = min(next_state['zero_mse'], next_state['mean_mse'])
    metrics['rcvt/skill_next'] = 1-.5*(next_state['v_mse']+next_state['q_mse'])/(base+1e-8)
    metrics['rcvt/gate_used'] = cfg['_critic_readiness_gate']
    metrics['rcvt/gate_next'] = readiness(next_state, cfg['rcvt']['readiness_full_skill'], cfg['rcvt']['readiness_min_batches'])
    metrics['rcvt/previous_batches'] = state['batches'] if state else 0
    if v2:
        following=gates(next_state,cfg['rcvt']['readiness_full_skill'],cfg['rcvt']['readiness_min_batches'])
        metrics.update({f'rcvt/gate_{k}' if k in ('v','q','transport') else f'rcvt/{k}':v for k,v in cfg['_rcvt_gates'].items()})
        metrics.update({f'rcvt/next_{k}':v for k,v in following.items()})
        metrics['rcvt/gate_next']=following['transport']
    from verl.trainer.ppo.sapo_cvt import categorical_kl
    b=data.batch
    mask=b['sapo_turn_mask'].bool()
    qvkl=categorical_kl(b['rcvt_old_pq'],b['rcvt_old_pv'])
    actions=defaultdict(list)
    near_fail=loops=0
    for i,info in enumerate(data.non_tensor_batch['info']):
        sequence=[]
        for t,turn in enumerate(info['sapo_turns']):
            kinds=turn.get('executed_actions',[])
            sequence.extend(kinds)
            for kind in set(map(str,kinds)):
                actions[kind].append((float(b['sapo_old_q'][i,t]-b['sapo_old_v'][i,t]),float(qvkl[i,t]),float(b['rcvt_old_residual_norm'][i,t])))
        loops+=any(sequence[j:j+3]==[sequence[j]]*3 and ('left' in str(sequence[j]).lower() or 'right' in str(sequence[j]).lower()) for j in range(len(sequence)-2))
        near_fail+=any(t.get('distance_to_goal',float('inf'))<3 for t in info['sapo_turns']) and not bool(b['task_success'][i])
    for kind,rows in actions.items():
        safe=''.join(c for c in kind if c.isalnum() or c=='_')
        for j,key in enumerate(('q_minus_v','qv_kl','residual_norm')):
            metrics[f'rcvt/action_{safe}_{key}']=sum(r[j] for r in rows)/len(rows)
        metrics[f'rcvt/action_{safe}_turns']=len(rows)
    metrics['rcvt/rotation_repeat3_episode_rate']=loops/len(data)
    metrics['rcvt/ever_near_goal_final_failure_rate']=near_fail/len(data)
    return metrics,evidence,next_state
