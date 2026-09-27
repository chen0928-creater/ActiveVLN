"""Single-rollout SAPO and reliability-adaptive GAE. No learned reward or critic.

Rows are whole trajectories; the second dimension is chronological turns.
GAE is computed on the driver BEFORE distributed/minibatch shuffling.
"""
import json
import math
from pathlib import Path

import torch


def validate_value_tokens(model_path, positive_id, negative_id):
    """Only accept existing LM vocabulary slots absent from the tokenizer."""
    root = Path(model_path)
    cfg = json.loads((root / 'config.json').read_text())
    tok = json.loads((root / 'tokenizer.json').read_text())
    used = set(tok['model']['vocab'].values()) | {t['id'] for t in tok.get('added_tokens', [])}
    vocab_size = int(cfg.get('vocab_size', cfg.get('text_config', {}).get('vocab_size', 0)))
    ids = [int(positive_id), int(negative_id)]
    if len(set(ids)) != 2 or any(i in used or not 0 <= i < vocab_size for i in ids):
        raise ValueError('SAPO requires two verified unused existing vocabulary slots; no architecture fallback')
    return {'value_token_ids': ids, 'model_vocab_size': vocab_size, 'tokenizer_max_id': max(used)}


class ReservedValueLogitsProcessor:
    """Picklable vLLM processor; hard exclusion, not a finite logit penalty."""
    def __init__(self, token_ids):
        self.token_ids = tuple(int(i) for i in token_ids)

    def __call__(self, past_tokens, logits):
        for i in self.token_ids:
            if i < logits.shape[-1]:
                logits[..., i] = -torch.inf
        return logits


def assert_no_value_tokens(token_ids, reserved_ids):
    if set(map(int, token_ids)).intersection(map(int, reserved_ids)):
        raise RuntimeError('Reserved value token reached the action boundary; refusing Habitat.step')


def value_readout(logits, positive_id, negative_id, temperature, r_max):
    if temperature <= 0 or r_max <= 0:
        raise ValueError('value_temperature and r_max must be positive')
    return float(r_max) * ((logits[..., positive_id].float() - logits[..., negative_id].float())
                           / float(temperature)).clamp(-1, 1)


def action_statistics(logits, labels, reserved_ids, temperature=1.0):
    """Float32 masked action softmax; zero policy gradient into value logits."""
    if temperature <= 0:
        raise ValueError('Policy scoring requires positive temperature')
    scores = logits.float() / float(temperature)
    allowed = torch.ones(scores.shape[-1], dtype=torch.bool, device=scores.device)
    allowed[list(reserved_ids)] = False
    scores = scores.masked_fill(~allowed, -torch.inf)
    log_z = torch.logsumexp(scores, dim=-1)
    log_probs = scores.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1) - log_z
    probs = torch.softmax(scores, dim=-1)
    entropy = log_z - (probs * scores.masked_fill(~allowed, 0)).sum(-1)
    return log_probs, entropy


def gather_boundaries(logits, starts, ends, turn_mask, cfg):
    """Exclusive action end: V from start-1; Q from end-1, not end."""
    if torch.any(turn_mask & ((starts < 1) | (ends <= starts) | (ends > logits.shape[1]))):
        raise ValueError('Invalid causal action boundaries')
    rows = torch.arange(logits.shape[0], device=logits.device)[:, None]
    v = value_readout(logits[rows, (starts - 1).clamp_min(0)],
                      cfg['value_positive_token_id'], cfg['value_negative_token_id'],
                      cfg['value_temperature'], cfg['r_max'])
    q = value_readout(logits[rows, (ends - 1).clamp_min(0)],
                      cfg['value_positive_token_id'], cfg['value_negative_token_id'],
                      cfg['value_temperature'], cfg['r_max'])
    return v * turn_mask, q * turn_mask


@torch.no_grad()
def compute_fixed_gae(delta, dones, mask, gamma, lam):
    return compute_ra_gae(delta, dones, mask, gamma, torch.full_like(delta.float(), float(lam)))


@torch.no_grad()
def compute_ra_gae(delta, dones, mask, gamma, lambdas):
    result = torch.zeros_like(delta, dtype=torch.float32)
    carry = torch.zeros_like(result[:, 0])
    for t in range(delta.shape[1] - 1, -1, -1):
        carry = (delta[:, t].float() + float(gamma) * lambdas[:, t].float()
                 * (~dones[:, t].bool()).float() * carry) * mask[:, t]
        result[:, t] = carry
    return result


@torch.no_grad()
def compute_sarsa_targets(rewards, dones, old_q, gamma):
    next_q = torch.zeros_like(old_q, dtype=torch.float32)
    next_q[:, :-1] = old_q[:, 1:].detach().float()
    return rewards.detach().float() + float(gamma) * (~dones.bool()).float() * next_q


@torch.no_grad()
def compute_value_targets(old_v, advantages):
    return old_v.detach().float() + advantages.detach().float()


@torch.no_grad()
def compute_critic_consistency(rewards, dones, old_v, old_q, gamma, r_max, tau_rel):
    next_v = torch.zeros_like(old_v, dtype=torch.float32)
    next_v[:, :-1] = old_v[:, 1:].detach().float()
    bellman = rewards.detach().float() + float(gamma) * (~dones.bool()).float() * next_v
    error = (old_q.detach().float() - bellman).abs()
    reliability = torch.exp(-error / (float(r_max) + 1e-6) / float(tau_rel))
    return bellman, error, reliability


@torch.no_grad()
def compute_adaptive_lambda(reliability, cfg, global_step):
    base = float(cfg['lambda_base'])
    effective = reliability.detach().float() * float(cfg.get('_critic_readiness_gate', 1.0))
    raw = float(cfg['lambda_min']) + (1 - effective) * (float(cfg['lambda_max']) - float(cfg['lambda_min']))
    warmup, ramp = int(cfg['warmup_steps']), int(cfg['ramp_steps'])
    if warmup < 0 or ramp <= 0:
        raise ValueError('warmup_steps must be nonnegative and ramp_steps positive')
    alpha = min(1.0, max(0.0, (int(global_step) - warmup) / ramp))
    return (1 - alpha) * base + alpha * raw, raw, alpha


def critic_readiness_gate(state, required_skill=.25):
    """Only PREVIOUS training batches determine the gate for this batch."""
    if not state or state['zero_mse'] <= 1e-8:
        return 0.0
    skill = 1 - state['critic_mse'] / state['zero_mse']
    return min(1.0, max(0.0, skill / float(required_skill)))


def update_critic_readiness(state, turn_evidence, decay=.95):
    """EMA diagnostic MC error of both V/Q vs zero. No evaluation labels."""
    zero = sum(t['mc_return'] ** 2 for t in turn_evidence) / len(turn_evidence)
    mse = sum(((t['v_old']-t['mc_return']) ** 2 + (t['q_old']-t['mc_return']) ** 2) / 2
              for t in turn_evidence) / len(turn_evidence)
    if state is None:
        return {'critic_mse': mse, 'zero_mse': zero, 'batches': 1}
    return {'critic_mse': decay * state['critic_mse'] + (1-decay) * mse,
            'zero_mse': decay * state['zero_mse'] + (1-decay) * zero,
            'batches': state['batches'] + 1}


@torch.no_grad()
def compute_targets(rewards, dones, mask, old_v, old_q, cfg, global_step=0, old_pv=None, old_pq=None):
    """B2-B6/C1-C4: all targets and reliability use frozen predictions only."""
    rewards, old_v, old_q = [t.detach().float() for t in (rewards, old_v, old_q)]
    mask, dones = mask.bool(), dones.bool()
    if not (rewards.shape == dones.shape == mask.shape == old_v.shape == old_q.shape):
        raise ValueError('Turn tensor shapes differ')
    if not torch.isfinite(torch.stack([rewards, old_v, old_q])).all():
        raise ValueError('Non-finite rewards/old predictions')
    if torch.any(mask[:, 1:] & ~mask[:, :-1]) or torch.any(mask.sum(-1) == 0):
        raise ValueError('Turn masks must be nonempty contiguous prefixes')
    last = mask.sum(-1) - 1
    rows = torch.arange(mask.shape[0], device=mask.device)
    if not torch.all(dones[rows, last]):
        raise ValueError('Unfinished rollout: no terminal/bootstrap state supplied; refuse silent zero bootstrap')
    if torch.any(dones[:, :-1] & mask[:, 1:]):
        raise ValueError('A trajectory contains turns after done')
    gamma = float(cfg['gamma'])
    base, lo, hi = [float(cfg[k]) for k in ('lambda_base', 'lambda_min', 'lambda_max')]
    tau, scale = float(cfg['tau_rel']), float(cfg['r_max'])
    if not (0 <= gamma <= 1 and 0 <= base <= 1 and 0 <= lo <= hi <= 1 and tau > 0 and scale > 0):
        raise ValueError('Invalid SAPO gamma/lambda/reliability parameters')
    bellman, error, reliability = compute_critic_consistency(rewards, dones, old_v, old_q, gamma, scale, tau)
    delta = (bellman - old_v) * mask
    adaptive_lambda, raw_lambda, alpha = compute_adaptive_lambda(reliability, cfg, global_step)
    fixed = compute_fixed_gae(delta, dones, mask, gamma, base)
    adaptive = compute_ra_gae(delta, dones, mask, gamma, adaptive_lambda)
    mode = cfg['advantage_mode']
    if mode not in ('fixed_sapo', 'reliability_adaptive'):
        raise ValueError(f'Unknown SAPO advantage_mode: {mode}')
    advantage = fixed if mode == 'fixed_sapo' else adaptive
    used_lambda = torch.full_like(delta, base) if mode == 'fixed_sapo' else adaptive_lambda
    rcvt = cfg.get('rcvt', {}).get('enabled', False)
    extra = {}
    if rcvt:
        from verl.trainer.ppo.rcvt import controlled_credit
        advantage,delta,used_lambda,reliability,js,effective_v = controlled_credit(
            rewards,dones,mask,old_v,old_pv,old_pq,cfg)
        fixed=compute_fixed_gae(delta,dones,mask,gamma,base)
        adaptive=advantage
        raw_lambda=used_lambda
        extra=dict(transition_js=js,effective_v=effective_v)
    mc_return = compute_fixed_gae(rewards, dones, mask, gamma, 1.0)
    if torch.any(mc_return[mask].abs() > scale + 1e-5):
        raise ValueError(f'Observed discounted return exceeds configured R_max={scale}')
    mc_advantage = (mc_return - old_v) * mask
    valid = advantage[mask]
    normalized = ((advantage - valid.mean()) / (valid.std(unbiased=False) + float(cfg['normalization_eps']))) * mask
    return {**extra, 'delta': delta, 'fixed_gae': fixed, 'ra_gae': adaptive,
            'advantage': advantage, 'normalized_advantage': normalized,
            'v_target': (mc_return if rcvt else compute_value_targets(old_v, advantage)) * mask,
            'q_target': compute_sarsa_targets(rewards, dones, old_q, gamma) * mask,
            'consistency_error': error * mask, 'reliability': reliability * mask,
            'lambda': used_lambda * mask, 'lambda_raw': raw_lambda * mask,
            'ramp_alpha': torch.full_like(delta, alpha) * mask,
            'mc_return': mc_return, 'mc_advantage': mc_advantage,
            'mc_value_abs_error': (old_v - mc_return).abs() * mask,
            'fixed_mc_sign_disagreement': (fixed.sign() != mc_advantage.sign()).float() * mask,
            'ra_mc_sign_disagreement': (adaptive.sign() != mc_advantage.sign()).float() * mask,
            'sign_disagreement': ((old_q - old_v).sign() != delta.sign()).float() * mask}


def clipped_value_loss(current, old, target, r_max, clip_range):
    """B4/B5: regression in normalized value space; caller averages by turns."""
    p, p_old, y = current.float() / r_max, old.detach().float() / r_max, target.detach().float() / r_max
    clipped = p_old + (p - p_old).clamp(-clip_range, clip_range)
    raw, clipped_error = (p - y).square(), (clipped - y).square()
    return 0.5 * torch.maximum(raw, clipped_error), (clipped_error > raw).float()


def broadcast_turns(values, starts, ends, turn_mask, action_mask, prompt_length):
    result = torch.zeros_like(action_mask, dtype=values.dtype)
    covered = torch.zeros_like(action_mask, dtype=torch.bool)
    for b, t in turn_mask.nonzero(as_tuple=False).tolist():
        start, end = int(starts[b, t]) - prompt_length, int(ends[b, t]) - prompt_length
        if not (0 <= start < end <= result.shape[1]) or covered[b, start:end].any():
            raise ValueError('Overlapping/out-of-range action turn')
        if not action_mask[b, start:end].bool().all():
            raise ValueError('Turn contains observation or masked action tokens')
        result[b, start:end] = values[b, t]
        covered[b, start:end] = True
    if not torch.equal(covered, action_mask.bool()):
        raise ValueError('Turn boundaries do not cover exactly the policy mask')
    return result


def prepare_sapo_batch(data, cfg, global_step):
    """Called once on the complete training batch before actor minibatching."""
    b = data.batch
    mask = b['sapo_turn_mask'].bool()
    result = compute_targets(b['sapo_rewards'], b['sapo_dones'], mask,
                             b['sapo_old_v'], b['sapo_old_q'], cfg, global_step,
                             b.get('rcvt_old_pv', None), b.get('rcvt_old_pq', None))
    window_metrics = {}
    if cfg.get('window_mc', {}).get('enabled', False):
        zero = torch.zeros_like(b['sapo_old_v'])
        control = compute_targets(b['sapo_rewards'], b['sapo_dones'], mask, zero, zero, cfg, global_step)
        active = bool(cfg['window_mc']['use_for_advantage'])
        predicted_advantage = result['normalized_advantage'].clone()
        if not active:
            result = control
        result['effective_v'] = b['sapo_old_v'] if active else zero
        window_metrics = {
            'sapo/window_critic_active': float(active),
            'sapo/window_candidate_advantage_change': float((predicted_advantage-control['normalized_advantage'])[mask].abs().mean()),
            'sapo/window_used_advantage_change': float((result['normalized_advantage']-control['normalized_advantage'])[mask].abs().mean()),
        }
    if cfg.get('rcvt', {}).get('enabled', False):
        b['rcvt_gate']=torch.full((len(data),1),float(cfg['_critic_readiness_gate']),device=mask.device)
        if cfg['rcvt'].get('version',1)==2:
            for name in ('v','q','transport'):
                b[f'rcvt_gate_{name}']=torch.full((len(data),1),cfg['_rcvt_gates'][name],device=mask.device)
    action_mask = b['response_mask']
    prompt_length = b['input_ids'].shape[1] - b['responses'].shape[1]
    b['advantages'] = broadcast_turns(result['normalized_advantage'], b['sapo_action_start'],
                                     b['sapo_action_end'], mask, action_mask, prompt_length)
    b['returns'] = broadcast_turns(result['v_target'], b['sapo_action_start'],
                                  b['sapo_action_end'], mask, action_mask, prompt_length)
    b['sapo_v_target'], b['sapo_q_target'] = result['v_target'], result['q_target']
    b['sapo_mc_return'] = result['mc_return']
    # Assert the existing reward manager has not transformed the environment rewards.
    if not torch.allclose(b['token_level_rewards'].sum(-1), (b['sapo_rewards'] * mask).sum(-1), atol=1e-5):
        raise ValueError('SAPO reward mismatch: rewards must remain the existing environment rewards')
    metrics = {'sapo/critic_readiness_gate': float(cfg.get('_critic_readiness_gate', 1.0)), **window_metrics}
    tensors = {'v_old': b['sapo_old_v'], 'q_old': b['sapo_old_q'], **result}
    for key, tensor in tensors.items():
        vals = tensor[mask].detach().float()
        for suffix, val in [('mean', vals.mean()), ('std', vals.std(unbiased=False)),
                            ('min', vals.min()), ('max', vals.max())]:
            metrics[f'sapo/{key}_{suffix}'] = float(val)
        for quantile in [0.1, 0.5, 0.9, 0.99]:
            metrics[f'sapo/{key}_p{int(quantile * 100)}'] = float(torch.quantile(vals, quantile))
    metrics['sapo/trajectory_turns_mean'] = float(mask.sum(-1).float().mean())
    metrics['sapo/valid_turns'] = int(mask.sum())
    metrics['sapo/environment_actions_batch'] = int(b['sapo_env_actions'].sum())
    metrics['sapo/delta_abs_mean'] = float(result['delta'][mask].abs().mean())
    metrics['sapo/v_saturation_fraction'] = float((b['sapo_old_v'][mask].abs() >= float(cfg['r_max']) * .999).float().mean())
    metrics['sapo/q_saturation_fraction'] = float((b['sapo_old_q'][mask].abs() >= float(cfg['r_max']) * .999).float().mean())
    metrics['sapo/v_exact_zero_fraction'] = float((b['sapo_old_v'][mask] == 0).float().mean())
    metrics['sapo/q_exact_zero_fraction'] = float((b['sapo_old_q'][mask] == 0).float().mean())
    mc = result['mc_return'][mask]
    metrics['sapo/value_mse_vs_zero_ratio'] = float((b['sapo_old_v'][mask] - mc).square().mean() / (mc.square().mean() + 1e-8))
    metrics['sapo/lambda_near_min_fraction'] = float((result['lambda'][mask] <= float(cfg['lambda_min']) + .01).float().mean())
    metrics['sapo/lambda_near_max_fraction'] = float((result['lambda'][mask] >= float(cfg['lambda_max']) - .01).float().mean())
    lengths = mask.sum(-1).float()
    metrics['sapo/trajectory_turns_median'] = float(lengths.median())
    metrics['sapo/trajectory_turns_max'] = float(lengths.max())
    metrics['sapo/success_rate_rollout'] = float(b['task_success'].float().mean())
    errors, mc_errors = result['consistency_error'][mask], result['mc_value_abs_error'][mask]
    if errors.std(unbiased=False) > 0 and mc_errors.std(unbiased=False) > 0:
        metrics['sapo/consistency_mc_error_pearson'] = float(torch.corrcoef(torch.stack([errors, mc_errors]))[0, 1])
    evidence = []
    infos = data.non_tensor_batch['info']
    from collections import Counter
    terminations = Counter(info['sapo_turns'][-1]['termination_type'] for info in infos)
    for kind in ('success', 'stop_failure', 'max_turn_truncation', 'max_step_truncation',
                 'dynamic_early_stop', 'timeout', 'environment_failure'):
        metrics[f'sapo/termination_{kind}_rate'] = terminations[kind] / len(infos)
    for row, t in mask.nonzero(as_tuple=False).tolist():
        entry = {'trajectory_id': infos[row]['sapo_trajectory_id'], 'turn_id': t,
                 'reward': float(b['sapo_rewards'][row, t]), 'done': bool(b['sapo_dones'][row, t]),
                 'termination_type': infos[row]['sapo_turns'][t]['termination_type'],
                 'action_start': int(b['sapo_action_start'][row, t]), 'action_end': int(b['sapo_action_end'][row, t])}
        entry.update({k: float(v[row, t]) for k, v in tensors.items()})
        if 'rcvt_clock_v' in b:
            entry['clock_value']=float(b['rcvt_clock_v'][row,t])
        evidence.append(entry)
    return metrics, evidence
