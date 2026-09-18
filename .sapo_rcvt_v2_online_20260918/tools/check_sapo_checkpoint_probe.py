"""Fresh-process, real FSDP2/HF checkpoint reload versus saved RGB probe."""
import argparse
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.utils.fsdp_utils import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--step', type=int, required=True)
    args = p.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    cfg = OmegaConf.load(args.run_dir / 'resolved_config.yaml')
    checkpoint = args.run_dir / f'checkpoints/global_step_{args.step}/actor'
    cfg.actor_rollout_ref.model.path = str(checkpoint / 'huggingface')
    worker = ActorRolloutRefWorker(cfg.actor_rollout_ref, role='actor')
    worker.init_model()
    rank = dist.get_rank()
    if worker.actor.selected_critic is not None:
        worker.actor.selected_critic.to(torch.device('cuda',int(os.environ['LOCAL_RANK'])))
        worker.actor.selected_critic.load(checkpoint/f'selected_critic_rank{rank}.pt')
        head_updates=int(cfg.rcvt.head_updates_per_batch) if cfg.get('rcvt',{}).get('version',1)==2 else 1
        if worker.actor.selected_critic.online_steps!=args.step*head_updates:
            raise RuntimeError('Selected critic checkpoint step mismatch')
    probe = torch.load(checkpoint / f'integrity_probe_rank{rank}.pt', map_location='cpu', weights_only=False)
    worker.actor._integrity_probe = probe['data']
    load_fsdp_model_to_gpu(worker.actor_module_fsdp)
    if not torch.equal(worker.actor_module_fsdp.get_output_embeddings()._sapo_expected_rows, probe['head_rows']):
        raise RuntimeError('Checkpoint HF head rows differ from pre-save master rows')
    actual = worker.actor.evaluate_integrity_probe()
    metrics = {}
    for key in ('logp', 'v', 'q'):
        mask = probe['data'].batch['response_mask'].bool() if key == 'logp' else probe['data'].batch['sapo_turn_mask'].bool()
        expected = probe['expected'][key][mask]
        current = actual[key][mask]
        torch.testing.assert_close(current, expected, atol=2e-5, rtol=2e-5)
        metrics[f'{key}_reload_max_error'] = float((current-expected).abs().max())
    # Check causal boundaries on the same real RGB sequence: changing actions
    # cannot affect V before the first action; changing later tokens cannot affect Q.
    data = worker.actor._integrity_probe
    original_ids = data.batch['input_ids'].clone()
    start = int(data.batch['sapo_action_start'][0, 0])
    end = int(data.batch['sapo_action_end'][0, 0])
    data.batch['input_ids'][0, start:end] = 100
    changed_action = worker.actor.evaluate_integrity_probe()
    torch.testing.assert_close(changed_action['v'][0, 0], actual['v'][0, 0], atol=2e-5, rtol=2e-5)
    data.batch['input_ids'].copy_(original_ids)
    # Perturb later ACTION tokens only, retaining image-token expansion geometry.
    if int(data.batch['sapo_turn_mask'].sum()) > 1:
        s = int(data.batch['sapo_action_start'][0, 1]); e = int(data.batch['sapo_action_end'][0, 1])
        data.batch['input_ids'][0, s:e] = 100
        later = worker.actor.evaluate_integrity_probe()
        torch.testing.assert_close(later['q'][0, 0], actual['q'][0, 0], atol=2e-5, rtol=2e-5)
        data.batch['input_ids'].copy_(original_ids)
    metrics.update(passed=True, rank=rank, step=args.step, action_start=start, action_end=end,
                   boundary_tokens=original_ids[0, max(0,start-4):end+4].tolist())
    if cfg.sapo.get('rcvt',{}).get('enabled',False):
        import copy
        from verl.trainer.ppo.rcvt import readiness
        saved=json.loads((checkpoint.parent/'sapo_state.json').read_text())['critic_readiness']
        if saved['batches']!=args.step:
            raise RuntimeError('Readiness checkpoint version mismatch')
        metrics['readiness_gate_reload']=readiness(saved)
        norms=[]
        actor=worker.actor
        actor.actor_module.train()
        for rho in (0.,.05,.1):
            actor.sapo.rcvt.backbone_grad_rho_max=rho
            data=copy.deepcopy(actor._integrity_probe).to(torch.device('cuda',int(os.environ['LOCAL_RANK'])))
            data.batch['rcvt_gate'].fill_(1.)
            if cfg.rcvt.get('version',1)==2:
                data.batch['rcvt_gate_transport'].fill_(1.)
            actor.actor_optimizer.zero_grad(set_to_none=True)
            actor.selected_critic.optimizer.zero_grad(set_to_none=True)
            _,_,v,q=actor._forward_sapo(data,float(data.meta_info['temperature']))
            actor.selected_critic.loss_per_episode(v,q,data.batch).mean().backward()
            norm=torch.zeros((),device=v.device,dtype=torch.float64)
            for param in actor.actor_module.parameters():
                if param.grad is not None:
                    grad=param.grad.to_local() if hasattr(param.grad,'to_local') else param.grad
                    norm+=grad.double().square().sum()
            dist.all_reduce(norm)
            norms.append(float(norm.sqrt()))
            actor._rcvt_capture=None
        if norms[0]!=0 or not all(torch.isfinite(torch.tensor(norms))) or norms[1]<=0:
            raise RuntimeError(f'Actual FSDP critic-to-backbone gradient failure: {norms}')
        if abs(norms[2]/norms[1]-2)>.2:
            raise RuntimeError(f'Critic gradient scale not approximately linear: {norms}')
        metrics['diagnostic_backbone_grad_norms_rho_0_005_010']=norms
        metrics['forced_rho_probe_only_no_optimizer_steps']=True
        actor.sapo.rcvt.backbone_grad_rho_max=cfg.rcvt.backbone_grad_rho_max
        actor.actor_optimizer.zero_grad(set_to_none=True)
        actor.selected_critic.optimizer.zero_grad(set_to_none=True)
    (args.run_dir / f'reload_probe_rank{rank}.json').write_text(json.dumps(metrics, indent=2))
    print('SAPO_RELOAD_PASS', json.dumps(metrics), flush=True)
    offload_fsdp_model_to_cpu(worker.actor_module_fsdp)
    dist.destroy_process_group()


if __name__ == '__main__': main()
