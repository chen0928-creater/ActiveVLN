"""Fail-closed constraints for the independent SAPO branch."""
from omegaconf import OmegaConf


def validate_sapo_config(config):
    select = lambda key, default=False: OmegaConf.select(config, key, default=default)
    rcvt=config.sapo.get('rcvt', {}).get('enabled',False)
    window=config.sapo.get('window_mc', {}).get('enabled',False)
    expected_readout = 'window_mc' if window else ('rcvt' if rcvt else ('selected_head' if config.sapo.get('selected_critic_checkpoint') else 'two_token'))
    if not config.sapo.enabled or config.sapo.value_readout_type != expected_readout:
        raise ValueError('SAPO requires the explicitly configured readout, no implicit fallback')
    if not config.sapo.treat_truncation_as_terminal:
        raise ValueError('Nonterminal horizon bootstrap is not implemented; use faithful finite-horizon terminal')
    if int(config.actor_rollout_ref.rollout.n) != 1:
        raise ValueError('SAPO requires one trajectory per task')
    forbidden = [
        'algorithm.use_kl_in_reward', 'algorithm.structural_milestone.enable',
        'algorithm.residual_credit.enable', 'algorithm.risk_set_flow.enable',
        'algorithm.causal_ract.enable', 'algorithm.pac_anchor.enable', 'data.length_frontier.enable',
        'actor_rollout_ref.rollout.agent.enable_dynamic_sampling',
        'actor_rollout_ref.rollout.agent.enable_fallback', 'actor_rollout_ref.rollout.agent.unmask_gt_actions',
        'actor_rollout_ref.rollout.agent.enable_warmup', 'actor_rollout_ref.rollout.agent.random_drop',
        'actor_rollout_ref.rollout.agent.recovery_sampling.enable',
        'actor_rollout_ref.rollout.agent.rbs.online.enable', 'actor_rollout_ref.rollout.agent.rbs.mining.enable',
        'actor_rollout_ref.rollout.agent.causal_ract.enable',
        'actor_rollout_ref.rollout.agent.state_action_imitation.enable',
        'actor_rollout_ref.rollout.agent.sgca.state_aux.enable',
        'actor_rollout_ref.rollout.agent.structural_milestones.enable',
        'actor_rollout_ref.actor.frontier_gradient_guard.enable',
        'actor_rollout_ref.actor.structural_gradient_guard.enable',
        'actor_rollout_ref.actor.ract_gradient_repair.enable',
        'actor_rollout_ref.model.use_remove_padding', 'actor_rollout_ref.model.use_fused_kernels',
    ]
    active = [key for key in forbidden if select(key)]
    if active:
        raise ValueError('SAPO forbids unrelated interventions: ' + ', '.join(active))
    reward = config.actor_rollout_ref.rollout.agent.reward
    if (reward.reward_type != 'weighted_success_ndtw' or reward.success_reward_base != 15
            or reward.ndtw_reward_base != 0):
        raise ValueError('This SAPO experiment preserves the current ActiveVLN reward: weighted success15, ndtw0')
    if config.sapo.r_max < 15:
        raise ValueError('R_max must cover the existing terminal reward bound15')
    if config.sapo.c_invalid != 0:
        raise ValueError('Initial SAPO branch does not add invalid-action penalties')
    if config.actor_rollout_ref.actor.ppo_epochs != 1:
        raise ValueError('Initial shared SAPO implementation uses one PPO epoch per rollout batch')
    if config.actor_rollout_ref.actor.ulysses_sequence_parallel_size != 1:
        raise ValueError('SAPO requires sequence parallel size1 in this first implementation')
    if int(config.sapo.log_interval) <= 0:
        raise ValueError('SAPO log_interval must be positive')
    expected = 'reliability_adaptive' if config.ra_sapo.enabled else 'fixed_sapo'
    if config.sapo.advantage_mode != expected:
        raise ValueError('RA enabled flag and advantage_mode disagree')
    if config.sapo.get('integrity_checks', False):
        if (not rcvt and not window and not config.sapo.get('fp32_value_contrast', False)) or config.actor_rollout_ref.actor.strategy != 'fsdp2':
            raise ValueError('Lifecycle guard requires FP32 SAPO/FSDP2')
    if config.sapo.get('critic_probe_only', False):
        if not config.sapo.get('integrity_checks', False):
            raise ValueError('Frozen critic probe requires lifecycle checks')
        if config.trainer.test_freq > 0 or config.trainer.val_before_train:
            raise ValueError('Frozen critic probe must not evaluate validation episodes')
        if config.trainer.resume_mode != 'disable':
            raise ValueError('Frozen critic probe starts from model-only initialization')
    if config.sapo.get('selected_critic_checkpoint'):
        if (not config.sapo.get('integrity_checks', False) or config.sapo.get('critic_probe_only', False)
                or config.ra_sapo.enabled or config.trainer.resume_mode != 'disable'
                or config.sapo.lambda_base != .95 or not config.sapo.get('selected_critic_sha256')):
            raise ValueError('Selected critic requires checked fresh model-only fixed-lambda0.95 training')
    if window:
        if (rcvt or config.sapo.fp32_value_contrast or config.sapo.critic_readiness_enabled
                or config.sapo.value_loss_coef != 0 or config.sapo.q_loss_coef != 0):
            raise ValueError('Window pilot requires detached MSE, fixed GAE and no other value losses')
    if rcvt:
        r=config.sapo.rcvt
        if config.sapo.get('selected_critic_checkpoint') or config.sapo.fp32_value_contrast:
            raise ValueError('RCVT must use fresh heads and generic capture')
        if not config.sapo.integrity_checks or config.sapo.critic_readiness_enabled:
            raise ValueError('RCVT requires lifecycle checks and its own delayed readiness')
        if (r.gamma!=config.sapo.gamma or r.r_max!=config.sapo.r_max or r.horizon!=40
            or (r.get('version',1)==1 and r.reward_bins not in (2,6)) or r.critic_lr!=1e-4 or r.critic_grad_clip!=1.
            or not 0<=r.backbone_grad_rho_max<=.1):
            raise ValueError('Unsupported RCVT support/optimizer configuration')
        if r.get('version',1)==2 and (r.return_atoms!=51 or r.head_updates_per_batch!=4 or r.backbone_grad_rho_max!=.02):
            raise ValueError('RCVT-v2 pilot requires predeclared51 atoms/4head updates/rho.02')
