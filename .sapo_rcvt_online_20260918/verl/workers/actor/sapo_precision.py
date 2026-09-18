"""FP32 contrast of the existing two LM output rows, with unchanged HF keys.

Policy matmul remains under the caller's BF16 autocast. No separate critic or
additional trainable parameter is introduced. Install before FSDP wrapping.
"""
from types import MethodType
import torch
import torch.nn.functional as F


@torch.no_grad()
def sharded_rows(weight, ids):
    """Gather only probe rows, not the multi-GB vocabulary matrix."""
    from torch.distributed.tensor import DTensor, Shard
    if not isinstance(weight, DTensor):
        return weight.detach()[ids].clone()
    if len(weight.placements) != 1 or weight.placements[0] != Shard(0):
        raise RuntimeError('SAPO integrity requires one-dimensional row sharding')
    mesh = weight.device_mesh
    if weight.shape[0] % mesh.size():
        raise RuntimeError('SAPO integrity requires evenly sharded vocabulary')
    local = weight.to_local()
    start = mesh.get_local_rank() * local.shape[0]
    out = torch.zeros((len(ids), weight.shape[1]), device=local.device, dtype=local.dtype)
    for i, token in enumerate(ids):
        if start <= token < start + local.shape[0]:
            out[i].copy_(local[token-start])
    torch.distributed.all_reduce(out, group=mesh.get_group())
    return out


@torch.no_grad()
def refresh_expected_rows(model, cfg):
    head = model.get_output_embeddings()
    if getattr(model, '_rcvt_lifecycle', False):
        model.reshard()
    if hasattr(head, 'reshard'):
        head.reshard()
    ids = sorted(set([0, min(100, head.weight.shape[0]-1),
                      int(cfg.value_positive_token_id), int(cfg.value_negative_token_id)]))
    head._sapo_probe_ids = ids
    head._sapo_expected_rows = sharded_rows(head.weight, ids).cpu()
    head._sapo_forward_checks = getattr(head, '_sapo_forward_checks', 0)


def install_rcvt_lifecycle_guard(model):
    """Read-only dtype-preserving probe; no precision readout or FSDP group."""
    head=model.get_output_embeddings()
    head._rcvt_boundary=True
    model._rcvt_lifecycle=True
    model._sapo_safe_fsdp2_transfer=True
    def check(module, inputs):
        expected=getattr(module,'_sapo_expected_rows',None)
        if expected is not None:
            actual=module.weight.detach()[module._sapo_probe_ids]
            if not torch.equal(actual,expected.to(device=actual.device,dtype=actual.dtype)):
                raise RuntimeError('RCVT stale LM-head forward weights')
            module._sapo_forward_checks+=1
    head.register_forward_pre_hook(check)


def contrast_readout(hidden, weight, starts, ends, mask, cfg):
    if weight.dtype != torch.float32:
        raise RuntimeError('SAPO precision readout requires unrounded FP32 head weights')
    rows = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
    if torch.any(mask & ((starts < 1) | (ends <= starts) | (ends > hidden.shape[1]))):
        raise ValueError('Invalid SAPO precision readout boundaries')
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        # Subtract weights before the dot product; avoid cancellation of two
        # independently rounded, nearly equal BF16 logits.
        delta = weight[int(cfg.value_positive_token_id)] - weight[int(cfg.value_negative_token_id)]
        vh = hidden[rows, (starts - 1).clamp_min(0)].float()
        qh = hidden[rows, (ends - 1).clamp_min(0)].float()
        v = float(cfg.r_max) * (F.linear(vh, delta) / float(cfg.value_temperature)).clamp(-1, 1)
        q = float(cfg.r_max) * (F.linear(qh, delta) / float(cfg.value_temperature)).clamp(-1, 1)
    return v * mask, q * mask


def _precision_forward(self, hidden):
    expected = getattr(self, '_sapo_expected_rows', None)
    if expected is not None:
        actual = self.weight.detach()[self._sapo_probe_ids]
        if not torch.equal(actual, expected.to(actual.device)):
            raise RuntimeError('SAPO STALE FORWARD: LM head differs from post-optimizer master rows')
        self._sapo_forward_checks += 1
    context = self._sapo_readout_context
    if context is not None:
        starts, ends, mask, cfg = context
        self._sapo_readout = contrast_readout(hidden, self.weight, starts, ends, mask, cfg)
        if getattr(self, '_sapo_capture_selected', False):
            rows = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
            self._sapo_selected_features = (
                hidden[rows, (starts-1).clamp_min(0)].detach().float(),
                hidden[rows, (ends-1).clamp_min(0)].detach().float())
        if getattr(self, '_sapo_capture_features', False):
            rows = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
            self._sapo_features = (
                hidden[rows, (starts - 1).clamp_min(0)].detach().float().cpu(),
                hidden[rows, (ends - 1).clamp_min(0)].detach().float().cpu(),
            )
    return F.linear(hidden, self.weight, self.bias)


def install_precision_head(model):
    head = model.get_output_embeddings()
    if not isinstance(head, torch.nn.Linear) or head.bias is not None:
        raise ValueError('Precision readout requires a bias-free Linear LM head')
    if model.config.tie_word_embeddings and model.get_input_embeddings().weight is not head.weight:
        raise ValueError('Model declares tied embeddings but its parameter aliases differ')
    if hasattr(head, '_sapo_readout_context'):
        raise RuntimeError('Precision head already installed')
    head.to(dtype=torch.float32)
    head._sapo_readout_context = None
    head._sapo_readout = None
    # Readouts are captured outside the normal logits return. Reentrant activation
    # checkpointing of this tiny readout boundary would detach those side outputs.
    head._sapo_fp32_readout = True
    head.forward = MethodType(_precision_forward, head)
    return head
