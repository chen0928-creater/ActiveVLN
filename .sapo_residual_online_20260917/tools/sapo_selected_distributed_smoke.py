"""Two-process CPU test of detached head gradient averaging and checkpoint reload."""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from tests.trainer.test_selected_critic import checkpoint
from verl.workers.actor.selected_critic import SelectedCritic


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    root=args.run_dir.resolve()
    if not root.is_relative_to('/userdata/chenkq') or not root.is_dir():
        raise ValueError('Existing user-owned test output required')
    torch.set_num_threads(2)
    dist.init_process_group('gloo')
    rank=dist.get_rank()
    checks=[]
    for arm in ('independent_td1','cvt_transport','residual_transport'):
        source=root/f'distributed_{arm}_initial.pt'
        objects=[checkpoint(source,arm) if rank==0 else None]
        dist.broadcast_object_list(objects,src=0)
        critic=SelectedCritic(source,objects[0])
        torch.manual_seed(123+rank)
        vh,qh=torch.randn(1,3,4),torch.randn(1,3,4)
        mask=torch.ones(1,3,dtype=torch.bool)
        r=torch.tensor([[0.,0.,7.+rank]])
        y=r[:,-1,None]*.99**torch.tensor([[2.,1.,0.]])
        b=dict(sapo_turn_mask=mask,sapo_v_target=y,sapo_q_target=y,sapo_mc_return=y,
               sapo_rewards=r,sapo_dones=torch.tensor([[False,False,True]]),task_success=torch.tensor([[True]]))
        for _ in range(3):
            v,q=critic.forward(vh,qh,mask)
            critic.optimizer.zero_grad(set_to_none=True)
            critic.loss_per_episode(v,q,b).mean().backward()
            critic.step() # Includes exact post-update replica equality assertion.
        path=root/f'distributed_{arm}_rank{rank}.pt'
        critic.save(path)
        replica=SelectedCritic(source,objects[0]);replica.load(path)
        for a,e in zip(replica.forward(vh,qh,mask),critic.forward(vh,qh,mask)):
            torch.testing.assert_close(a,e,atol=0,rtol=0)
        checks.append(dict(arm=arm,updates=critic.online_steps,change=critic.max_change()))
    (root/f'distributed_smoke_rank{rank}.json').write_text(json.dumps(dict(passed=True,rank=rank,checks=checks)))
    print('SELECTED_CRITIC_DISTRIBUTED_CPU_PASS',rank,flush=True)
    dist.destroy_process_group()


if __name__=='__main__':main()
