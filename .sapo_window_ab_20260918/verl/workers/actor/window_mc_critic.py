"""Detached FP32 causal-window MC value head for the bounded online A/B pilot."""
import hashlib
from pathlib import Path

import torch

from tools.rcvt_window_probe import WindowValue, WINDOW_ARMS
from verl.workers.actor.selected_critic import SelectedCritic


class WindowMCCritic(SelectedCritic):
    def __init__(self, path, expected_sha):
        path = Path(path).resolve()
        if not path.is_relative_to('/userdata/chenkq'):
            raise ValueError('User-owned critic checkpoint required')
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.sha != expected_sha:
            raise ValueError('Window critic checksum mismatch')
        self.initial = torch.load(path, map_location='cpu', weights_only=False)
        state = self.initial['model']
        dim = state['value.net.0.weight'].shape[1]
        # Same architecture/normalization/clock as the offline mean16 seed2026 arm.
        # Offline Adam momentum is deliberately not transferred.
        with torch.random.fork_rng(devices=[]):
            self.model = WindowValue(dim, WINDOW_ARMS['mean16_clock32'],
                                     self.initial['constant'], self.initial['clock']).float()
        self.model.load_state_dict(state, strict=True)
        self.anchor = {k: p.detach().clone() for k, p in self.model.named_parameters()}
        self.arm = 'window_mc'
        self.optimizer = None
        self.online_steps = 0
        self.probabilities = None
        self.rho = 0.

    def forward_window(self, window, window_mask, turn_mask):
        if window.requires_grad:
            raise RuntimeError('Window critic requires detached backbone features')
        self.to(window.device)
        with torch.autocast(device_type=window.device.type, enabled=False):
            v = self.model(window.float(), window_mask.bool()) * turn_mask
        if not torch.isfinite(v).all():
            raise FloatingPointError('Nonfinite window value')
        # q is an interface alias, NOT a learned/action-conditioned Q head.
        return v, v

    def loss_per_episode(self, v, q, batch):
        mask = batch['sapo_turn_mask'].bool()
        target = batch['sapo_mc_return'].detach()
        return ((v - target).square() * mask).sum(-1) / mask.sum(-1)


class WindowCapture:
    def __init__(self, starts, attention_mask, turn_mask):
        self.starts, self.attention_mask, self.turn_mask = starts, attention_mask, turn_mask
        self.features = None

    def __call__(self, module, inputs):
        from verl.workers.actor.causal_window_probe import gather_window
        if self.features is not None:
            raise RuntimeError('Repeated window capture')
        with torch.no_grad():
            hidden = inputs[0].detach()
            self.features = gather_window(hidden, self.starts, self.attention_mask,
                                          self.turn_mask, k=16)
