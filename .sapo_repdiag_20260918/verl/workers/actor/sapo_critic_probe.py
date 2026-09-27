"""Diagnostic-only frozen policy feature collection. Never steps an optimizer."""
from pathlib import Path

import torch
import torch.distributed as dist


@torch.no_grad()
def collect_frozen_features(actor, data):
    from verl.workers.actor.sapo_actor import iter_trajectory_batches
    model, cfg = actor.actor_module, actor.sapo
    model.eval()
    head = model.get_output_embeddings()
    if not cfg.get('fp32_value_contrast', False):
        raise ValueError('Frozen probe requires the FP32 contrast readout')
    device = next(model.parameters()).device
    rank = dist.get_rank() if dist.is_initialized() else 0
    batch_id = getattr(actor, '_critic_probe_batch', 0) + 1
    out = Path(cfg.critic_probe_dir)
    if not out.resolve().is_relative_to('/userdata/chenkq'):
        raise ValueError('Probe outputs must remain in user storage')
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'batch{batch_id:03d}_rank{rank}.pt'
    if path.exists():
        raise FileExistsError(path)
    records = []
    head._sapo_capture_features = True
    try:
        for micro in iter_trajectory_batches(data, 1):
            micro = micro.to(device)
            captured={};hook=None
            if cfg.get('capture_window',False):
                from verl.workers.actor.causal_window_probe import gather_window
                def capture(module,args):
                    h=args[0];b=micro.batch
                    window,valid=gather_window(h,b['sapo_action_start'],b['attention_mask'][:,:h.shape[1]],b['sapo_turn_mask'].bool())
                    captured['window']=window.detach().to(dtype=torch.float16,device='cpu')
                    captured['valid']=valid.detach().cpu()
                hook=head.register_forward_pre_hook(capture)
            try:
                _, _, v, q = actor._forward_sapo(micro, float(data.meta_info['temperature']))
            finally:
                if hook is not None:hook.remove()
            vh, qh = head._sapo_features
            b = micro.batch
            mask = b['sapo_turn_mask'][0].bool().cpu()
            info = micro.non_tensor_batch['info'][0]
            episode = info.get('episode_id', info.get('initial_normal_episode_id'))
            if episode is None:
                raise ValueError('Missing episode ID: cannot prevent split leakage')
            records.append(dict(
                episode_id=str(episode), data_source=str(info.get('data_source', 'r2r')),
                trajectory_id=str(info['sapo_trajectory_id']),
                success=bool(b['task_success'][0].item()),
                vh=vh[0, mask], qh=qh[0, mask],
                target=b['sapo_mc_return'][0].cpu()[mask],
                reward=b['sapo_rewards'][0].cpu()[mask],
                done=b['sapo_dones'][0].cpu()[mask],
                v=v[0].cpu()[mask], q=q[0].cpu()[mask],
            ))
            if cfg.get('capture_window',False):
                window=captured['window'][0,mask];valid=captured['valid'][0,mask]
                torch.testing.assert_close(window[:,-1].float(),vh[0,mask],atol=.03,rtol=.002)
                records[-1].update(vwindow=window,window_mask=valid)
        # Obtain the initial contrast from the verified small master-row snapshot.
        ids = head._sapo_probe_ids
        rows = head._sapo_expected_rows
        delta = rows[ids.index(int(cfg.value_positive_token_id))] - rows[ids.index(int(cfg.value_negative_token_id))]
        for record in records:
            for name in ('v', 'q'):
                prediction = float(cfg.r_max) * (record[name+'h'] @ delta / float(cfg.value_temperature)).clamp(-1, 1)
                torch.testing.assert_close(prediction, record[name], atol=3e-5, rtol=3e-5)
        if getattr(model, '_sapo_weight_version', 0) != 0:
            raise RuntimeError('Policy was updated during frozen diagnostic')
        torch.save(dict(records=records, delta=delta.clone(), rank=rank, batch=batch_id,
                        r_max=float(cfg.r_max), temperature=float(cfg.value_temperature),
                        policy_weight_version=0), path)
    finally:
        head._sapo_capture_features = False
        head._sapo_features = None
    actor._critic_probe_batch = batch_id
    return {'sapo/critic_probe_only': 1., 'sapo/probe_trajectories_local': float(len(records)),
            'sapo/probe_batches': float(batch_id), 'sapo/integrity_weight_version': 0.,
            'sapo/integrity_forward_checks': float(head._sapo_forward_checks), 'actor/grad_norm': 0.}
