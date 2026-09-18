"""Hidden capture independent of the two-token contrast/FP32 value readout.

Hook sees normal LM-head inputs. No parameter replacement or cached FSDP views.
Gradient diagnostics are at the hidden interface, NOT parameter norm bounds.
"""
import torch


class BoundaryCapture:
    def __init__(self, starts, ends, mask):
        self.starts, self.ends, self.mask = starts, ends, mask
        self.features = None
        self.branch_grads = {}
        self.metrics = {}

    def __call__(self, module, inputs):
        h = inputs[0]
        if self.features is not None:
            raise RuntimeError('Unexpected repeated LM-head capture')
        if torch.any(self.mask & ((self.starts < 1) | (self.ends <= self.starts) | (self.ends > h.shape[1]))):
            raise ValueError('Invalid RCVT causal boundaries')
        rows = torch.arange(h.shape[0], device=h.device)[:, None]
        indices = [(self.starts-1).clamp_min(0), (self.ends-1).clamp_min(0)]
        features = [h[rows, pos].float() for pos in indices]
        self.features = features
        if torch.is_grad_enabled():
            if not h.requires_grad:
                raise RuntimeError('RCVT capture detached before gradient gate')
            for i, x in enumerate(features):
                def record(g, i=i):
                    self.branch_grads[i] = g.detach()
                x.register_hook(record)
            def record_joint(g):
                if len(self.branch_grads) != 2:
                    raise RuntimeError('Critic gradient branch missing from joint backward')
                # Scatter-add accounts for coincident/padded boundary indices.
                critic = torch.zeros_like(g, dtype=torch.float32)
                for i, pos in enumerate(indices):
                    critic.index_put_((rows.expand_as(pos), pos), self.branch_grads[i], accumulate=True)
                joint = g.float()
                policy = joint - critic
                cn, pn = critic.norm(), policy.norm()
                self.metrics = dict(critic_hidden_grad_norm=float(cn), policy_hidden_grad_norm=float(pn),
                    hidden_grad_ratio=float(cn/(pn+1e-12)),
                    hidden_grad_cosine=float((critic*policy).sum()/(cn*pn+1e-12)))
                self.branch_grads.clear()
            h.register_hook(record_joint)
