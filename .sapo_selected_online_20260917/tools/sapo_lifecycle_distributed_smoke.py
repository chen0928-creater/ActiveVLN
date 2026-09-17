"""Bounded two-rank reproduction/regression for eval -> transfer -> update."""
import argparse
import os
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
from omegaconf import OmegaConf
from tools.sapo_precision_distributed_smoke import Tiny
from verl.workers.actor.sapo_precision import install_precision_head, refresh_expected_rows
from verl.utils.fsdp_utils import offload_fsdp2_model_to_cpu, load_fsdp2_model_to_gpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy-negative-control', action='store_true')
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    mesh = init_device_mesh('cuda', (dist.get_world_size(),))
    torch.manual_seed(1)
    model = Tiny().cuda()
    with torch.no_grad():
        model.embedding.weight[15].copy_(model.embedding.weight[14] + 1e-5)
    head = install_precision_head(model)
    model._sapo_safe_fsdp2_transfer = not args.legacy_negative_control
    fully_shard([model.embedding, head], mesh=mesh, mp_policy=MixedPrecisionPolicy(
        param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False), reshard_after_forward=False)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model.backbone, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    cfg = OmegaConf.create(dict(value_positive_token_id=14, value_negative_token_id=15, value_temperature=5., r_max=15.))
    refresh_expected_rows(model, cfg)
    x = torch.tensor([[1, 2, 3, 4]], device='cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    initial_ids = tuple(id(p) for p in model.parameters())
    losses = []

    def transfer():
        offload_fsdp2_model_to_cpu(model)
        load_fsdp2_model_to_gpu(model)

    def forward():
        head._sapo_readout_context = (torch.tensor([[2]], device='cuda'), torch.tensor([[3]], device='cuda'),
                                     torch.tensor([[True]], device='cuda'), cfg)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model(x)
        v, q = head._sapo_readout
        head._sapo_readout_context = head._sapo_readout = None
        return (v-2).square().mean() + (q-3).square().mean() + z[..., :14].float().square().mean()*.01

    caught = False
    try:
        for step in range(8):
            model.eval()
            with torch.no_grad():
                score_loss = forward()
            transfer()  # The missing part of the previous integration test.
            model.train(); opt.zero_grad()
            loss = forward(); loss.backward(); opt.step()
            refresh_expected_rows(model, cfg)
            transfer()
            assert tuple(id(p) for p in model.parameters()) == initial_ids
            assert model.embedding.weight is model.lm_head.weight
            losses.append(float(loss))
    except RuntimeError as error:
        if not args.legacy_negative_control or 'STALE FORWARD' not in str(error):
            raise
        caught = True
    if args.legacy_negative_control:
        assert caught, 'Negative control failed to reproduce stale-forward bug'
        print(f'PASS rank={dist.get_rank()} legacy stale-forward detected', flush=True)
    else:
        assert losses[-1] < losses[0], losses
        print(f'PASS rank={dist.get_rank()} lifecycle/alias/next-forward loss={losses[0]}->{losses[-1]}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__': main()
