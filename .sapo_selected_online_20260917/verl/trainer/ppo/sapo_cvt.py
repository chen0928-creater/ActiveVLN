"""Experimental outcome/time critic, independent of the production SAPO actor.

Atoms are FAIL and (remaining decision turns, terminal reward). The reward grid
is interpolated, not rounded, preserving ActiveVLN's distance-weighted reward.
State-position masks enforce the known rollout horizon, not observed future
trajectory length. Thus a next-state distribution shifts without truncation.
"""
import torch
from torch import nn


class OutcomeSupport(nn.Module):
    def __init__(self, horizon=40, r_max=15., reward_bins=6, gamma=.99):
        super().__init__()
        if horizon < 1 or reward_bins < 2 or r_max <= 0 or not 0 < gamma <= 1:
            raise ValueError('Invalid distributional support')
        self.horizon, self.r_max = horizon, r_max
        self.reward_bins, self.gamma = reward_bins, gamma
        rewards = torch.linspace(0, r_max, reward_bins)
        values = gamma**torch.arange(horizon+1)[:, None]*rewards[None, :]
        self.register_buffer('values', torch.cat([torch.zeros(1), values.flatten()]))

    @property
    def atoms(self):
        return 1+(self.horizon+1)*self.reward_bins

    def mean(self, probabilities):
        return probabilities @ self.values

    def mask_logits(self, logits, positions):
        if positions.min() < 0 or positions.max() > self.horizon:
            raise ValueError('Position outside declared decision-turn horizon')
        k = torch.arange(self.horizon+1, device=logits.device).repeat_interleave(self.reward_bins)
        invalid = k > (self.horizon-positions[..., None])
        invalid = torch.cat([torch.zeros_like(positions[..., None], dtype=torch.bool), invalid], -1)
        return logits.masked_fill(invalid, torch.finfo(logits.dtype).min)

    def labels(self, reward, remaining, success):
        if (not torch.isfinite(reward).all() or (reward < 0).any() or
                (reward > self.r_max+1e-5).any() or (remaining < 0).any() or
                (remaining > self.horizon).any() or remaining.is_floating_point()):
            raise ValueError('Invalid terminal reward or remaining-turn labels')
        if (reward[~success.bool()] != 0).any():
            raise ValueError('Nonzero failure reward is outside this protocol')
        x = reward.clamp(0, self.r_max)*(self.reward_bins-1)/self.r_max
        lo, hi = x.floor().long(), x.ceil().long()
        alpha = x-lo
        target = reward.new_zeros(*reward.shape, self.atoms)
        base = 1+remaining*self.reward_bins
        target.scatter_add_(-1, (base+lo)[..., None], ((1-alpha)*success)[..., None])
        target.scatter_add_(-1, (base+hi)[..., None], (alpha*success)[..., None])
        target[..., 0] = ~success.bool()
        return target

    def shift(self, next_probabilities):
        """One decision-turn Bellman transport; caller handles done separately.

        Horizon masking must remove the last bin at the NEXT state. Refuse
        overflow rather than silently drop/clip probability mass.
        """
        shape = next_probabilities.shape
        p = next_probabilities[..., 1:].reshape(*shape[:-1], self.horizon+1, self.reward_bins)
        if (p[..., -1, :].abs() > 1e-7).any():
            raise ValueError('Transport overflow: missing next-state horizon mask')
        shifted = torch.cat([torch.zeros_like(p[..., :1, :]), p[..., :-1, :]], -2)
        return torch.cat([next_probabilities[..., :1], shifted.flatten(-2)], -1)


def categorical_kl(target, prediction):
    return (target*(target.clamp_min(1e-12).log()-prediction.clamp_min(1e-12).log())).sum(-1)


def js_divergence(p, q):
    midpoint = (p+q)*.5
    return .5*(categorical_kl(p, midpoint)+categorical_kl(q, midpoint))


class OutcomeCritic(nn.Module):
    """Independent small V/Q heads; FP32, no language-model parameter changes."""
    def __init__(self, scale, prior, horizon=40, width=16):
        super().__init__()
        self.support = OutcomeSupport(horizon=horizon)
        if prior.shape != (self.support.atoms,) or (prior <= 0).any():
            raise ValueError('Use a strictly positive FIT-only atom prior')
        self.register_buffer('scale', scale.clone())
        self.heads = nn.ModuleList()
        for _ in range(2):
            net = nn.Sequential(nn.Linear(len(scale), width), nn.SiLU(), nn.Linear(width, self.support.atoms))
            nn.init.zeros_(net[-1].weight)
            with torch.no_grad():
                net[-1].bias.copy_(prior.log())
            self.heads.append(net)

    def distributions(self, vh, qh):
        positions = torch.arange(vh.shape[-2], device=vh.device)
        positions = positions.expand(vh.shape[:-1])
        return [self.support.mask_logits(head(h.float()/self.scale), positions).softmax(-1)
                for head, h in zip(self.heads, (vh, qh))]

    def forward(self, vh, qh):
        return [self.support.mean(p) for p in self.distributions(vh, qh)]


class MeanCritic(nn.Module):
    """Matched 16-wide hidden layers with scalar MC supervision control."""
    def __init__(self, scale, mean, width=16):
        super().__init__()
        self.register_buffer('scale', scale.clone())
        self.heads = nn.ModuleList()
        for _ in range(2):
            net = nn.Sequential(nn.Linear(len(scale), width), nn.SiLU(), nn.Linear(width, 1))
            nn.init.zeros_(net[-1].weight)
            nn.init.constant_(net[-1].bias, float(torch.logit(torch.tensor(mean/15.).clamp(.001, .999))))
            self.heads.append(net)

    def forward(self, vh, qh):
        return [15*head(h.float()/self.scale).squeeze(-1).sigmoid()
                for head, h in zip(self.heads, (vh, qh))]
