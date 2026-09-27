import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from tests.trainer.test_sapo_actor_integration import actor_and_batch
from verl.trainer.ppo.rcvt import readiness, update_readiness, controlled_credit, prepare_rcvt_batch
from verl.trainer.ppo.sapo_cvt import OutcomeSupport
from verl.trainer.ppo.sapo import compute_fixed_gae
from verl.workers.actor.rcvt_critic import RCVTCritic, RCVTOutcomeCritic


CFG=dict(enabled=True,horizon=40,reward_bins=6,r_max=15.,gamma=.99,critic_width=32,prior_success_mass=.01,
    outcome_coef=1.,transport_coef=.1,mean_coef=.25,critic_lr=1e-4,critic_grad_clip=1.,
    readiness_ema=.95,readiness_min_batches=10,readiness_full_skill=.20,js_tau=.25,backbone_grad_rho_max=.05)


def setup():
    actor,batch=actor_and_batch()
    actor.actor_module.output.bias=None
    actor.actor_module.config=SimpleNamespace(tie_word_embeddings=False)
    actor.actor_module.get_output_embeddings=lambda:actor.actor_module.output
    actor.sapo.rcvt=OmegaConf.create(CFG)
    actor.sapo.lambda_min=.90
    actor.sapo.lambda_max=.98
    actor.selected_critic=RCVTCritic(4,CFG)
    batch.batch.update(actor.compute_sapo_log_prob(batch))
    batch.batch['ref_log_prob']=batch.batch['old_log_probs'].clone()
    _,_,state=prepare_rcvt_batch(batch,OmegaConf.to_container(actor.sapo),1,None)
    return actor,batch,state


class TestRCVT(unittest.TestCase):
    def test_support_labels_transport_overflow(self):
        for bins in (2,6):
            s=OutcomeSupport(reward_bins=bins)
            labels=s.labels(torch.tensor([15.,7.1,0.]),torch.tensor([3,1,0]),torch.tensor([True,True,False]))
            torch.testing.assert_close(s.mean(labels),torch.tensor([15*.99**3,7.1*.99,0.]))
            torch.testing.assert_close(s.mean(s.shift(labels)),s.mean(labels)*.99)
            bad=torch.zeros(1,s.atoms);bad[0,-1]=1
            with self.assertRaises(ValueError):s.shift(bad)
            with self.assertRaises(ValueError):s.labels(torch.tensor([16.]),torch.tensor([0]),torch.tensor([True]))

    def test_prior_zero_residual_and_q_stop_gradient(self):
        m=RCVTOutcomeCritic(4,CFG)
        h=torch.randn(2,4,4)
        pv,pq=m.distributions(h,h+1)
        torch.testing.assert_close(pv,pq,atol=0,rtol=0)
        torch.testing.assert_close(pv[...,0],torch.full((2,4),.99))
        with torch.no_grad():m.residual[-1].weight.normal_(std=.01)
        pv,pq=m.distributions(h,h+1)
        m.support.mean(pq).sum().backward()
        self.assertIsNone(m.state.weight.grad)
        self.assertGreater(float(m.residual[-1].weight.grad.norm()),0)
        self.assertGreater(float(m.projector[0].weight.grad.norm()),0)

    def test_rho_linearity_and_policy_isolation(self):
        actor,batch,_=setup()
        with torch.no_grad():
            actor.selected_critic.model.state.weight.normal_(std=.01)
            actor.selected_critic.model.residual[-1].weight.normal_(std=.01)
        grads=[]
        for rho in (0.,.05,.1):
            actor.sapo.rcvt.backbone_grad_rho_max=rho
            batch.batch['rcvt_gate'].fill_(1.)
            actor.actor_optimizer.zero_grad(set_to_none=True)
            actor.selected_critic.optimizer.zero_grad(set_to_none=True)
            _,_,v,q=actor._forward_sapo(batch,1.2)
            actor.selected_critic.loss_per_episode(v,q,batch.batch).mean().backward()
            grads.append(actor.actor_module.embedding.weight.grad.detach().clone())
            self.assertIsNone(actor.actor_module.output.weight.grad)
            self.assertGreater(float(actor.selected_critic.model.state.weight.grad.norm()),0)
        self.assertEqual(float(grads[0].norm()),0)
        self.assertGreater(float(grads[1].norm()),0)
        torch.testing.assert_close(grads[2],2*grads[1],atol=1e-6,rtol=.02)

    def test_delayed_gate_and_bad_consistency(self):
        evidence=[dict(trajectory_id=str(i),mc_return=float(i*10),v_old=float(i*10),q_old=float(i*10),clock_value=0.) for i in range(2)]
        state=None
        for k in range(10):
            self.assertEqual(readiness(state),0)
            state=update_readiness(state,evidence)
        self.assertGreater(readiness(state),0)
        old=copy.deepcopy(state)
        bad=[dict(trajectory_id='bad',mc_return=10.,v_old=0.,q_old=0.,clock_value=0.)]
        state=None
        for _ in range(20):state=update_readiness(state,bad)
        self.assertEqual(readiness(state),0)
        json.loads(json.dumps(old))
        self.assertGreater(readiness(old),0)

    def test_gate_credit_fallback_and_perfect_agreement(self):
        actor,batch,_=setup()
        b=batch.batch; cfg=OmegaConf.to_container(actor.sapo)
        cfg['_critic_readiness_gate']=0
        output=controlled_credit(b['sapo_rewards'],b['sapo_dones'],b['sapo_turn_mask'],b['sapo_old_v'],b['rcvt_old_pv'],b['rcvt_old_pq'],cfg)
        torch.testing.assert_close(output[2],torch.full((2,2),.95))
        torch.testing.assert_close(output[5],torch.zeros(2,2))
        torch.testing.assert_close(output[0],compute_fixed_gae(b['sapo_rewards'],b['sapo_dones'],b['sapo_turn_mask'],.99,.95))
        cfg['_critic_readiness_gate']=1
        pq=b['rcvt_old_pq'].clone()
        pq[:,:-1]=actor.selected_critic.model.support.shift(b['rcvt_old_pv'][:,1:])
        output=controlled_credit(b['sapo_rewards'],b['sapo_dones'],b['sapo_turn_mask'],b['sapo_old_v'],b['rcvt_old_pv'],pq,cfg)
        torch.testing.assert_close(output[2][:,:-1],torch.full((2,1),.90))

    def test_actual_actor_update_old_teacher_and_roundtrip(self):
        actor,batch,state=setup()
        original=batch.batch['rcvt_old_pv'].clone()
        metrics=actor.update_policy(batch)
        self.assertGreater(metrics['actor/grad_norm'],0)
        self.assertGreater(metrics['selected_critic/max_change'],0)
        self.assertEqual(metrics['rcvt/critic_hidden_grad_norm'],0)
        torch.testing.assert_close(original,batch.batch['rcvt_old_pv'],atol=0,rtol=0)
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as temp:
            path=Path(temp)/'critic.pt'
            actor.selected_critic.save(path)
            restored=RCVTCritic(4,CFG);restored.load(path)
            for a,b in zip(restored.model.parameters(),actor.selected_critic.model.parameters()):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            self.assertEqual(restored.online_steps,1)
            self.assertEqual(readiness(json.loads(json.dumps(state))),readiness(state))

    def test_no_future_observation_or_action_leakage(self):
        actor,batch,_=setup()
        with torch.no_grad():
            actor.selected_critic.model.state.weight.normal_(std=.01)
            actor.selected_critic.model.residual[-1].weight.normal_(std=.01)
        a=actor.compute_sapo_log_prob(batch)
        batch.batch['input_ids'][:,3]=2
        b=actor.compute_sapo_log_prob(batch)
        torch.testing.assert_close(a['sapo_old_v'][:,0],b['sapo_old_v'][:,0],atol=0,rtol=0)
        old=b['sapo_old_q'][:,0].clone()
        batch.batch['input_ids'][:,4:6]=1
        c=actor.compute_sapo_log_prob(batch)
        torch.testing.assert_close(old,c['sapo_old_q'][:,0],atol=0,rtol=0)

    def test_config(self):
        from hydra import initialize_config_dir, compose
        from verl.trainer.ppo.sapo_config import validate_sapo_config
        root=Path(__file__).resolve().parents[2]
        with initialize_config_dir(version_base=None,config_dir=str(root/'examples/vlnce')):
            cfg=compose(config_name='rcvt')
        validate_sapo_config(cfg)
        self.assertFalse(cfg.sapo.fp32_value_contrast)
        self.assertEqual(cfg.sapo.rcvt.critic_width,32)
        self.assertIsNone(cfg.sapo.selected_critic_checkpoint)


if __name__=='__main__':unittest.main()
