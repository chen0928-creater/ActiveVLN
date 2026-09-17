"""Chronological action-boundary bookkeeping, independent of environment logic."""
import torch


def termination_type(done, info):
    if not done:
        return 'ongoing'
    reason = str(info.get('end_reason', info.get('reason', ''))).lower()
    if info.get('task_success', False):
        return 'success'
    if 'rotation' in reason or 'early_stop' in reason:
        return 'dynamic_early_stop'
    if 'turn' in reason and 'exceed' in reason:
        return 'max_turn_truncation'
    if 'step' in reason and 'exceed' in reason:
        return 'max_step_truncation'
    if 'stop' in reason or 'goal not reached' in reason:
        return 'stop_failure'
    if 'timeout' in reason:
        return 'timeout'
    return 'environment_failure'


def pack_turns(records, max_turns, device, infos, step, r_max):
    """No sorting by task/return: each row remains its original trajectory."""
    shape = (len(records), max_turns)
    result = {k: torch.zeros(shape, dtype=dtype, device=device) for k, dtype in [
        ('sapo_action_start', torch.long), ('sapo_action_end', torch.long),
        ('sapo_turn_mask', torch.bool), ('sapo_dones', torch.bool),
        ('sapo_rewards', torch.float32), ('sapo_env_actions', torch.long)]}
    for b, turns in enumerate(records):
        if not turns or len(turns) > max_turns:
            raise ValueError('Missing or overlong SAPO turn history')
        if not turns[-1]['done']:
            raise ValueError('Rollout loop exited without environment terminal/horizon marker')
        episode = infos[b].get('episode_id', infos[b].get('initial_normal_episode_id', 'unknown'))
        infos[b]['sapo_trajectory_id'] = f'{step}:{episode}:{b}'
        infos[b]['sapo_turns'] = turns
        for t, row in enumerate(turns):
            if row['turn_id'] != t:
                raise ValueError('Temporal turn order was changed')
            for key, field in [('sapo_action_start', 'action_start'), ('sapo_action_end', 'action_end'),
                               ('sapo_dones', 'done'), ('sapo_rewards', 'reward'), ('sapo_env_actions', 'env_actions')]:
                result[key][b, t] = row[field]
            result['sapo_turn_mask'][b, t] = True
    return result
