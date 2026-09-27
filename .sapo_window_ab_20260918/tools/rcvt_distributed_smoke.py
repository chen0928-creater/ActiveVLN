"""Two-rank actual actor integration + replicated critic optimizer roundtrip."""
import argparse
import json
from pathlib import Path
import torch
import torch.distributed as dist
from tests.trainer.test_rcvt import setup,CFG
from verl.workers.actor.rcvt_critic import RCVTCritic


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--v2',action='store_true');args=p.parse_args()
    dist.init_process_group('gloo');rank=dist.get_rank()
    factory=RCVTCritic;config=CFG;setup_fn=setup
    if args.v2:
        from tests.trainer.test_rcvt_v2 import setup as setup_v2,V2
        from verl.workers.actor.rcvt_v2_critic import ReturnAlignedCritic
        factory=ReturnAlignedCritic;config=V2;setup_fn=setup_v2
    actor,batch,state=setup_fn()
    # Different rank-local examples; averaged head updates must remain identical.
    batch.batch['input_ids'][:,1]=rank+1
    reports=[]
    for step in range(3):
        batch.batch['rcvt_gate'].fill_(0. if step==0 else 1.)
        if args.v2:batch.batch['rcvt_gate_transport'].fill_(0. if step==0 else 1.)
        reports.append(actor.update_policy(batch))
    path=args.run_dir/f'rcvt_rank{rank}.pt'
    actor.selected_critic.save(path)
    copy=factory(4,config);copy.load(path)
    for a,b in zip(copy.model.parameters(),actor.selected_critic.model.parameters()):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    if reports[-1]['rcvt/critic_hidden_grad_norm']<=0:
        raise RuntimeError('Open diagnostic gate failed to reach backbone')
    if args.v2 and copy.online_steps!=12:
        raise RuntimeError('Expected3 batches x4 head updates')
    (args.run_dir/f'rcvt_distributed_rank{rank}.json').write_text(json.dumps(dict(passed=True,rank=rank,updates=reports)))
    dist.destroy_process_group()


if __name__=='__main__':main()
