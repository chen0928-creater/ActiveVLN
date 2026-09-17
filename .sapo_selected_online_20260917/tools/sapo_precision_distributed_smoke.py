"""Bounded two-rank FSDP2 test of the FP32 LM-head readout and gradients."""
import os
from types import SimpleNamespace
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
from omegaconf import OmegaConf
from verl.workers.actor.sapo_precision import install_precision_head


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=True)
        self.embedding = torch.nn.Embedding(16, 8)
        self.backbone = torch.nn.Linear(8, 8)
        self.lm_head = torch.nn.Linear(8, 16, bias=False)
        self.lm_head.weight = self.embedding.weight

    def get_output_embeddings(self): return self.lm_head
    def get_input_embeddings(self): return self.embedding

    def forward(self, x): return self.lm_head(self.backbone(self.embedding(x)))


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    mesh = init_device_mesh('cuda', (dist.get_world_size(),))
    torch.manual_seed(1)
    model = Tiny().cuda()
    head = install_precision_head(model)
    fully_shard([model.embedding, head], mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32,
                                                             cast_forward_inputs=False), reshard_after_forward=False)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model.backbone, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    cfg = OmegaConf.create(dict(value_positive_token_id=14, value_negative_token_id=15, value_temperature=5., r_max=15.))
    x = torch.tensor([[1, 2, 3, 4]], device='cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    losses = []
    for _ in range(8):
        head._sapo_readout_context = (torch.tensor([[2]], device='cuda'), torch.tensor([[3]], device='cuda'),
                                     torch.tensor([[True]], device='cuda'), cfg)
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model(x)
        v, q = head._sapo_readout
        assert v.dtype == torch.float32
        loss = (v-2).square().mean() + (q-3).square().mean() + z[..., :14].float().square().mean() * .01
        head._sapo_readout_context = head._sapo_readout = None
        opt.zero_grad(); loss.backward()
        local = model.lm_head.weight.grad.to_local()
        assert torch.isfinite(local).all() and local.abs().sum() > 0
        opt.step(); losses.append(float(loss))
    assert losses[-1] < losses[0], losses
    assert model.embedding.weight is model.lm_head.weight
    print(f'PASS rank={rank} fp32-head/FSDP2 policy+VQ backward loss={losses[0]}->{losses[-1]}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__': main()
