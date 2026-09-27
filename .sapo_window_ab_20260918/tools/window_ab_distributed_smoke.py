"""CPU two-rank gradient averaging and exact reload for the actual window head."""
import argparse
import json
from pathlib import Path
import torch
import torch.distributed as dist
from tests.trainer.test_window_online import source
from verl.workers.actor.window_mc_critic import WindowMCCritic


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run-dir', type=Path, required=True)
    root = p.parse_args().run_dir
    dist.init_process_group('gloo'); rank = dist.get_rank(); torch.set_num_threads(2)
    path = root/'distributed_window_initial.pt'
    objects = [source(path) if rank == 0 else None]
    dist.broadcast_object_list(objects, src=0)
    critic = WindowMCCritic(path, objects[0])
    torch.manual_seed(2026+rank)
    window = torch.randn(2,3,16,4); wm = torch.ones(2,3,16,dtype=torch.bool)
    tm = torch.ones(2,3,dtype=torch.bool)
    batch = dict(sapo_turn_mask=tm, sapo_mc_return=torch.full((2,3),7.+rank))
    for _ in range(3):
        v,q = critic.forward_window(window,wm,tm)
        critic.loss_per_episode(v,q,batch).mean().backward()
        critic.step()  # Asserts averaged-gradient replica equality after each step.
    save = root/f'distributed_window_rank{rank}.pt'; critic.save(save)
    restored = WindowMCCritic(path,objects[0]); restored.load(save)
    for a,b in zip(critic.forward_window(window,wm,tm),restored.forward_window(window,wm,tm)):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    (root/f'distributed_window_rank{rank}.json').write_text(json.dumps(dict(passed=True,steps=3,change=critic.max_change())))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
