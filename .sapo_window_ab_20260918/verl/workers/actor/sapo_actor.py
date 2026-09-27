"""Opt-in shared-backbone SAPO actor; existing PPO actor remains unchanged."""
import math
import copy
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from verl.trainer.ppo.sapo import action_statistics, clipped_value_loss, gather_boundaries
from verl.workers.actor.dp_actor import DataParallelPPOActor


def iter_trajectory_batches(data, batch_size):
    """Slice DataProto (not TensorDict), preserving multimodal rows and metadata."""
    if batch_size <= 0:
        raise ValueError('SAPO batch_size must be positive')
    for start in range(0, len(data), batch_size):
        yield data[start:start + batch_size]


class SAPOActor(DataParallelPPOActor):
    def __init__(self, config, actor_module, actor_optimizer=None):
        super().__init__(config, actor_module, actor_optimizer)
        self.sapo = config.sapo
        self.selected_critic = None
        if actor_optimizer is not None and self.sapo.get('window_mc', {}).get('enabled', False):
            from verl.workers.actor.window_mc_critic import WindowMCCritic
            self.selected_critic = WindowMCCritic(self.sapo.selected_critic_checkpoint,
                                                  self.sapo.selected_critic_sha256)
        elif actor_optimizer is not None and self.sapo.get('rcvt', {}).get('enabled', False):
            from verl.workers.actor.rcvt_critic import RCVTCritic
            from omegaconf import OmegaConf
            factory=RCVTCritic
            if self.sapo.rcvt.get('version',1)==2:
                from verl.workers.actor.rcvt_v2_critic import ReturnAlignedCritic
                factory=ReturnAlignedCritic
            self.selected_critic = factory(actor_module.config.hidden_size, OmegaConf.to_container(self.sapo.rcvt, resolve=True))
        elif actor_optimizer is not None and self.sapo.get('selected_critic_checkpoint'):
            from verl.workers.actor.selected_critic import SelectedCritic
            self.selected_critic = SelectedCritic(self.sapo.selected_critic_checkpoint,
                                                   self.sapo.selected_critic_sha256)
        if self.use_remove_padding or self.use_fused_kernels or self.ulysses_sequence_parallel_size != 1:
            raise ValueError('First SAPO implementation requires padded, unfused logits and sequence_parallel_size=1')
        if bool(config.get('use_dynamic_bsz', False)):
            raise ValueError('SAPO currently uses explicit equal-count microbatches')

    def _forward_sapo(self, data, temperature):
        micro = {**data.batch, **data.non_tensor_batch}
        response_length = micro['responses'].shape[1]
        prompt_length = micro['input_ids'].shape[1] - response_length
        # Trim only trailing masked padding, retaining all actual RGB/history tokens.
        length = int(micro['attention_mask'].nonzero()[:, 1].max()) + 1
        input_ids = micro['input_ids'][:, :length]
        positions = micro['position_ids'][..., :length]
        if positions.ndim == 3:
            positions = positions.transpose(0, 1)
        mm = {}
        if 'multi_modal_inputs' in micro:
            for key in micro['multi_modal_inputs'][0]:
                mm[key] = torch.cat([row[key] for row in micro['multi_modal_inputs']], dim=0).to(input_ids.device)
        precision = self.actor_optimizer is not None and bool(self.sapo.get('fp32_value_contrast', False))
        selected = getattr(self, 'selected_critic', None)
        rcvt = selected is not None and selected.arm == 'rcvt'
        window_mc = selected is not None and selected.arm == 'window_mc'
        capture = handle = None
        if window_mc:
            from verl.workers.actor.window_mc_critic import WindowCapture
            capture = WindowCapture(micro['sapo_action_start'], micro['attention_mask'][:, :length],
                                     micro['sapo_turn_mask'].bool())
            handle = self.actor_module.get_output_embeddings().register_forward_pre_hook(capture)
        elif rcvt:
            from verl.workers.actor.rcvt_capture import BoundaryCapture
            capture = BoundaryCapture(micro['sapo_action_start'], micro['sapo_action_end'], micro['sapo_turn_mask'].bool())
            head = self.actor_module.get_output_embeddings()
            handle = head.register_forward_pre_hook(capture)
            gate = micro.get('rcvt_gate_transport' if self.sapo.rcvt.get('version',1)==2 else 'rcvt_gate')
            selected.rho = float(self.sapo.rcvt.backbone_grad_rho_max) * (float(gate[0]) if gate is not None else 0.)
            if gate is not None and not torch.all(gate == gate[0]):
                raise RuntimeError('Readiness must be global and frozen for the whole rollout batch')
        elif precision:
            head = self.actor_module.get_output_embeddings()
            if self.actor_module.config.tie_word_embeddings and self.actor_module.get_input_embeddings().weight is not head.weight:
                raise RuntimeError('SAPO forward has untied embedding/head parameters')
            head._sapo_readout_context = (micro['sapo_action_start'], micro['sapo_action_end'],
                                          micro['sapo_turn_mask'].bool(), self.sapo)
            head._sapo_capture_selected = selected is not None
        try:
            with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
                output = self.actor_module(input_ids=input_ids, attention_mask=micro['attention_mask'][:, :length],
                                           position_ids=positions, use_cache=False, **mm)
            if window_mc:
                if capture.features is None:
                    raise RuntimeError('Window features were not captured')
                v, q = selected.forward_window(*capture.features, micro['sapo_turn_mask'].bool())
                capture.features = None
            elif rcvt:
                if capture.features is None:
                    raise RuntimeError('RCVT hidden capture did not execute')
                if torch.is_grad_enabled() and self.sapo.rcvt.get('version',1)==2:
                    self._rcvt_detached_features=tuple(x.detach().float().cpu() for x in capture.features)
                v,q = selected.forward(*capture.features, micro['sapo_turn_mask'].bool())
                capture.features=None
                self._rcvt_capture = capture
            elif precision:
                v, q = head._sapo_readout
                if selected is not None:
                    v, q = selected.forward(*head._sapo_selected_features, micro['sapo_turn_mask'].bool())
                if torch.is_grad_enabled() and (not v.requires_grad or not q.requires_grad):
                    raise RuntimeError('FP32 value readout is detached; refusing policy-only training')
        finally:
            if handle is not None:
                handle.remove()
            if precision and not rcvt:
                head._sapo_readout_context = None
                head._sapo_readout = None
                head._sapo_capture_selected = False
                head._sapo_selected_features = None
        logits = output.logits
        if not precision and not rcvt and not window_mc:
            v, q = gather_boundaries(logits, micro['sapo_action_start'], micro['sapo_action_end'],
                                     micro['sapo_turn_mask'].bool(), self.sapo)
        used = length - prompt_length
        action_logits = logits[:, prompt_length - 1:length - 1]
        labels = micro['responses'][:, :used]
        reserved = (int(self.sapo.value_positive_token_id), int(self.sapo.value_negative_token_id))
        logps, entropies = [], []
        for start in range(0, used, int(self.sapo.logit_chunk_size)):
            end = min(used, start + int(self.sapo.logit_chunk_size))
            def score(z, ids):
                return action_statistics(z, ids, reserved, temperature)
            if torch.is_grad_enabled():
                lp, ent = checkpoint(score, action_logits[:, start:end], labels[:, start:end], use_reentrant=False)
            else:
                lp, ent = score(action_logits[:, start:end], labels[:, start:end])
            logps.append(lp)
            entropies.append(ent)
        return (F.pad(torch.cat(logps, 1), (0, response_length - used)),
                F.pad(torch.cat(entropies, 1), (0, response_length - used)), v, q)

    @torch.no_grad()
    def compute_sapo_log_prob(self, data, calculate_entropy=True):
        if self.actor_optimizer is not None and self.sapo.get('integrity_checks', False):
            model = self.actor_module
            if getattr(model, '_sapo_rollout_version', -1) != getattr(model, '_sapo_weight_version', 0):
                raise RuntimeError('SAPO rollout/old-policy weight version mismatch')
        self.actor_module.eval()
        outputs = [[], [], [], []]
        distributions = [[], []]
        residual_norms=[]
        rcvt = getattr(self, 'selected_critic', None) is not None and self.selected_critic.arm == 'rcvt'
        for micro in iter_trajectory_batches(data, int(data.meta_info['micro_batch_size'])):
            values = self._forward_sapo(micro, float(data.meta_info['temperature']))
            for dest, value in zip(outputs, values):
                dest.append(value.detach())
            if rcvt:
                residual_norms.append(self.selected_critic.model.residual_norm.detach())
                for dest,p in zip(distributions,self.selected_critic.probabilities):
                    dest.append(p.detach())
                self._rcvt_capture=None
        result = dict(zip(['old_log_probs', 'entropys', 'sapo_old_v', 'sapo_old_q'],
                        [torch.cat(parts, dim=0) for parts in outputs]))
        if rcvt:
            result.update(dict(zip(['rcvt_old_pv','rcvt_old_pq'],[torch.cat(p) for p in distributions])))
            support=self.selected_critic.model.support
            positions=torch.arange(result['sapo_old_v'].shape[1],device=result['sapo_old_v'].device)
            clock=support.mean(self.selected_critic.model.prior_logits(positions).softmax(-1))
            result['rcvt_clock_v']=clock.expand_as(result['sapo_old_v']).clone()
            result['rcvt_old_residual_norm']=torch.cat(residual_norms)
        return result

    def compute_log_prob(self, data, calculate_entropy=False):
        # Reference policy uses the same restricted action vocabulary.
        result = self.compute_sapo_log_prob(data, calculate_entropy)
        return result['old_log_probs'], result['entropys'] if calculate_entropy else None

    def update_policy(self, data):
        if self.sapo.get('critic_probe_only', False):
            from verl.workers.actor.sapo_critic_probe import collect_frozen_features
            return collect_frozen_features(self, data)
        self.actor_module.train()
        cfg = self.sapo
        temperature = float(data.meta_info['temperature'])
        world = dist.get_world_size() if dist.is_initialized() else 1
        local_mini = int(self.config.ppo_mini_batch_size)
        if len(data) % local_mini:
            raise ValueError('SAPO requires complete equal-sized distributed minibatches')
        # The FSDP worker deliberately sends CPU data, after loading actor params
        # onto its GPU. Transfer one microbatch at a time, like the parent actor.
        device = next(self.actor_module.parameters()).device
        integrity = bool(cfg.get('integrity_checks', False))
        if integrity and not hasattr(self, '_integrity_probe'):
            # Fixed TRAINING trajectory, selected once; no evaluation data.
            index = int(data.batch['sapo_mc_return'].sum(-1).argmax())
            self._integrity_probe = copy.deepcopy(data[index:index+1].to('cpu'))
            self._integrity_initial = self.evaluate_integrity_probe()
        totals = torch.zeros(13, dtype=torch.float64, device=device)
        ratio_samples, grad_norms = [], []
        selected = getattr(self, 'selected_critic', None)
        selected_norms, selected_losses = [], []
        rcvt_gradients = []
        rcvt_losses = []
        if selected is not None:
            selected.to(device)
        for epoch in range(int(self.config.ppo_epochs)):
            ordered = data
            if self.config.get('shuffle', False):
                ordered = data[torch.randperm(len(data)).tolist()]
            for mini in iter_trajectory_batches(ordered, local_mini):
                head_cache=[]
                counts = torch.stack([mini.batch['response_mask'].sum(), mini.batch['sapo_turn_mask'].sum()]).to(device=device, dtype=torch.float64)
                if dist.is_initialized():
                    dist.all_reduce(counts)
                if torch.any(counts <= 0):
                    raise ValueError('SAPO minibatch contains no valid actions/turns')
                token_denom, turn_denom = counts
                self.actor_optimizer.zero_grad(set_to_none=True)
                if selected is not None:
                    selected.optimizer.zero_grad(set_to_none=True)
                for micro in iter_trajectory_batches(mini, int(self.config.ppo_micro_batch_size_per_gpu)):
                    micro = micro.to(device)
                    b = micro.batch
                    logp, entropy, v, q = self._forward_sapo(micro, temperature)
                    action_mask, turn_mask = b['response_mask'].bool(), b['sapo_turn_mask'].bool()
                    ratio = (logp - b['old_log_probs'].detach()).exp()
                    if not torch.isfinite(ratio[action_mask]).all():
                        raise FloatingPointError('Nonfinite SAPO importance ratio')
                    lo = float(self.config.clip_ratio_low or self.config.clip_ratio)
                    hi = float(self.config.clip_ratio_high or self.config.clip_ratio)
                    unclipped = ratio * b['advantages'].detach()
                    clipped = ratio.clamp(1 - lo, 1 + hi) * b['advantages'].detach()
                    policy_sum = -torch.minimum(unclipped, clipped)[action_mask].sum()
                    vl, vc = clipped_value_loss(v, b['sapo_old_v'], b['sapo_v_target'],
                                                float(cfg.r_max), float(cfg.value_clip_range))
                    ql, qc = clipped_value_loss(q, b['sapo_old_q'], b['sapo_q_target'],
                                                float(cfg.r_max), float(cfg.q_clip_range))
                    entropy_sum = entropy[action_mask].sum()
                    kl_sum = logp.sum() * 0
                    if 'ref_log_prob' in b:
                        # Same nonnegative sample KL estimator used by the parent actor.
                        from verl.trainer.ppo.core_algos import kl_penalty
                        kl_sum = kl_penalty(logp, b['ref_log_prob'], self.config.kl_loss_type)[action_mask].sum()
                    elif self.config.use_kl_loss:
                        raise ValueError('Requested reference KL but ref_log_prob is missing')
                    loss = world * ((policy_sum + float(self.config.kl_loss_coef) * kl_sum
                                     - float(self.config.entropy_coeff) * entropy_sum) / token_denom
                                    + (float(cfg.value_loss_coef) * vl[turn_mask].sum()
                                       + float(cfg.q_loss_coef) * ql[turn_mask].sum()) / turn_denom)
                    if selected is not None:
                        critic_loss = selected.loss_per_episode(v, q, b).sum() / local_mini
                        if selected.arm=='rcvt':
                            rcvt_losses.append(selected.loss_metrics)
                            if cfg.rcvt.get('version',1)==2:
                                keys=('sapo_turn_mask','sapo_rewards','sapo_dones','sapo_mc_return','rcvt_old_pv')
                                cached={k:b[k].detach().cpu().clone() for k in keys}
                                head_cache.append((self._rcvt_detached_features,cached))
                                self._rcvt_detached_features=None
                        # Backbone: PPO only. Tiny replicated heads: detached-feature
                        # objective, equal episode weights, explicit gradient averaging.
                        loss = world * (policy_sum + float(self.config.kl_loss_coef)*kl_sum
                                        - float(self.config.entropy_coeff)*entropy_sum) / token_denom + critic_loss
                        selected_losses.append(float(critic_loss.detach()))
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite SAPO joint loss')
                    # One joint backward per microbatch; no separate critic/gradient projection.
                    loss.backward()
                    if selected is not None and selected.arm=='rcvt':
                        observed=self._rcvt_capture.metrics
                        if not observed or not all(math.isfinite(v) for v in observed.values()):
                            raise FloatingPointError('Missing/nonfinite RCVT gradient evidence')
                        if selected.rho==0 and observed['critic_hidden_grad_norm']!=0:
                            raise RuntimeError('Closed readiness gate leaked critic gradient')
                        rcvt_gradients.append({**observed,'rho':selected.rho})
                        self._rcvt_capture=None
                    with torch.no_grad():
                        totals += torch.stack([policy_sum.detach(), vl[turn_mask].sum(), ql[turn_mask].sum(),
                                              entropy_sum.detach(), kl_sum.detach(),
                                              (clipped < unclipped)[action_mask].float().sum(),
                                              vc[turn_mask].sum(), qc[turn_mask].sum(),
                                              action_mask.sum(), turn_mask.sum(), loss.detach(),
                                              v[turn_mask].sum(), q[turn_mask].sum()]).double()
                        ratio_samples.extend(ratio[action_mask].detach().float().cpu().tolist())
                norm = self._optimizer_step()
                if selected is not None:
                    selected_norms.append(selected.step())
                    if selected.arm=='rcvt' and cfg.rcvt.get('version',1)==2:
                        # SAME pre-actor-update features and frozen teacher. No
                        # Qwen forward/backward or current advantage recomputation.
                        from verl.workers.actor.rcvt_head_replay import replay_head
                        norms=replay_head(selected,head_cache,local_mini,int(cfg.rcvt.head_updates_per_batch)-1,device)
                        selected_norms.extend(norms)
                if integrity:
                    from verl.workers.actor.sapo_precision import refresh_expected_rows
                    refresh_expected_rows(self.actor_module, cfg)
                    self.actor_module._sapo_weight_version = getattr(self.actor_module, '_sapo_weight_version', 0) + 1
                if not math.isfinite(float(norm)):
                    raise FloatingPointError('Nonfinite SAPO gradient norm')
                grad_norms.append(float(norm))
        if dist.is_initialized():
            dist.all_reduce(totals)
            gathered = [None] * world
            dist.all_gather_object(gathered, ratio_samples)
            ratio_samples = [v for rank in gathered for v in rank]
        ratios = torch.tensor(ratio_samples)
        tokens, turns = float(totals[8]), float(totals[9])
        metrics = {
            'actor/pg_loss': float(totals[0]) / tokens, 'sapo/value_loss': float(totals[1]) / turns,
            'sapo/q_loss': float(totals[2]) / turns, 'actor/entropy': float(totals[3]) / tokens,
            'sapo/reference_kl': float(totals[4]) / tokens,
            'sapo/reference_kl_measured': float('ref_log_prob' in data.batch),
            'actor/pg_clipfrac': float(totals[5]) / tokens,
            'sapo/value_clip_fraction': float(totals[6]) / turns,
            'sapo/q_clip_fraction': float(totals[7]) / turns,
            'sapo/v_current_mean': float(totals[11]) / turns,
            'sapo/q_current_mean': float(totals[12]) / turns,
            'sapo/ratio_mean': float(ratios.mean()),
            'actor/grad_norm': sum(grad_norms) / len(grad_norms),
            'sapo/ratio_fraction_below_0_8': float((ratios < .8).float().mean()),
            'sapo/ratio_fraction_above_1_2': float((ratios > 1.2).float().mean()),
        }
        for quantile in [.1, .5, .9]:
            metrics[f'sapo/ratio_p{int(quantile * 100)}'] = float(torch.quantile(ratios, quantile))
        if selected is not None:
            metrics.update({'selected_critic/grad_norm':sum(selected_norms)/len(selected_norms),
                            'selected_critic/loss':sum(selected_losses)/len(grad_norms),
                            'selected_critic/max_change':selected.max_change(),
                            'selected_critic/online_steps':selected.online_steps})
            if selected.arm=='rcvt' and cfg.rcvt.get('version',1)==2:
                metrics['rcvt/head_updates_per_batch']=int(cfg.rcvt.head_updates_per_batch)
                metrics['rcvt/head_only_updates']=len(selected_norms)-len(grad_norms)
        if rcvt_gradients:
            metrics.update({f'rcvt/{k}':sum(r[k] for r in rcvt_gradients)/len(rcvt_gradients) for k in rcvt_gradients[0]})
            metrics.update({f'rcvt/{k}':sum(r[k] for r in rcvt_losses)/len(rcvt_losses) for k in rcvt_losses[0]})
        self.actor_optimizer.zero_grad(set_to_none=True)
        if integrity:
            version = self.actor_module._sapo_weight_version
            metrics['sapo/integrity_weight_version'] = version
            metrics['sapo/integrity_forward_checks'] = self.actor_module.get_output_embeddings()._sapo_forward_checks
            if version <= 3 or version % int(cfg.integrity_probe_interval) == 0:
                current = self.evaluate_integrity_probe()
                action_mask = self._integrity_probe.batch['response_mask'].bool()
                metrics['sapo/probe_policy_logp_max_change'] = float(
                    (current['logp']-self._integrity_initial['logp'])[action_mask].abs().max())
                self._integrity_last = current
                mask = self._integrity_probe.batch['sapo_turn_mask'].bool()
                target = self._integrity_probe.batch['sapo_mc_return']
                zero_mse = target[mask].square().mean()
                metrics['sapo/probe_positive_return'] = float(zero_mse > 0)
                for name in ('v', 'q'):
                    initial_mse = (self._integrity_initial[name][mask] - target[mask]).square().mean()
                    mse = (current[name][mask] - target[mask]).square().mean()
                    metrics[f'sapo/probe_{name}_mse_ratio'] = float(mse / (zero_mse + 1e-8))
                    metrics[f'sapo/probe_{name}_mse_improvement'] = float((initial_mse-mse) / (zero_mse+1e-8))
                    metrics[f'sapo/probe_{name}_max_change'] = float((current[name]-self._integrity_initial[name])[mask].abs().max())
                    if (current[name][mask].abs() >= float(cfg.r_max)*.999).float().mean() > .5:
                        raise RuntimeError('SAPO fixed probe value readout is mostly saturated')
        return metrics

    @torch.no_grad()
    def evaluate_integrity_probe(self):
        training = self.actor_module.training
        self.actor_module.eval()
        data = copy.deepcopy(self._integrity_probe).to(next(self.actor_module.parameters()).device)
        lp, entropy, v, q = self._forward_sapo(data, float(data.meta_info['temperature']))
        result = {k: x.detach().cpu() for k, x in zip(('logp', 'entropy', 'v', 'q'), (lp, entropy, v, q))}
        self.actor_module.train(training)
        return result

    def save_integrity_probe(self, local_path, global_step):
        current = self.evaluate_integrity_probe()
        rank = dist.get_rank() if dist.is_initialized() else 0
        if getattr(self, 'selected_critic', None) is not None:
            self.selected_critic.save(Path(local_path)/f'selected_critic_rank{rank}.pt')
        torch.save({'data': self._integrity_probe, 'initial': self._integrity_initial,
                    'expected': current, 'step': global_step,
                    'head_rows': self.actor_module.get_output_embeddings()._sapo_expected_rows,
                    'head_ids': self.actor_module.get_output_embeddings()._sapo_probe_ids},
                   Path(local_path) / f'integrity_probe_rank{rank}.pt')
