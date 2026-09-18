import copy
import tempfile
import unittest
from pathlib import Path
import torch
from omegaconf import OmegaConf
from tests.trainer.test_rcvt import setup as old_setup,CFG
from verl.trainer.ppo.return_support import ReturnSupport
from verl.trainer.ppo.rcvt import prepare_rcvt_batch
from verl.trainer.ppo.rcvt_v2 import gates
from verl.workers.actor.rcvt_v2_critic import ReturnAlignedCritic
from verl.workers.actor.rcvt_head_replay import replay_head

V2={k:v for k,v in CFG.items() if k not in ('reward_bins','prior_success_mass','outcome_coef')}
V2.update(version=2,return_atoms=51,return_ce_coef=1.,mean_coef=1.,head_updates_per_batch=4,backbone_grad_rho_max=.02,seed=2026)


def setup():
    actor,batch,_=old_setup()
    actor.sapo.rcvt=OmegaConf.create(V2)
    actor.selected_critic=ReturnAlignedCritic(4,V2)
    batch.batch.update(actor.compute_sapo_log_prob(batch))
    batch.batch['ref_log_prob']=batch.batch['old_log_probs'].clone()
    _,_,state=prepare_rcvt_batch(batch,OmegaConf.to_container(actor.sapo),1,None)
    return actor,batch,state


class TestReturnAligned(unittest.TestCase):
    def test_twohot_and_bellman_expectation(self):
        s=ReturnSupport();y=torch.tensor([0.,.3,8.17,15.])
        p=s.labels(y)
        torch.testing.assert_close(p.sum(-1),torch.ones(4))
        torch.testing.assert_close(s.mean(p),y)
        for reward,done in ((torch.zeros(4),torch.zeros(4,dtype=torch.bool)),(y,torch.ones(4,dtype=torch.bool))):
            target=s.bellman_project(p,reward,done)
            torch.testing.assert_close(target.sum(-1),torch.ones(4))
            torch.testing.assert_close(s.mean(target),reward+.99*(~done)*y)
        with self.assertRaises(ValueError):s.labels(torch.tensor([15.01]))
        with self.assertRaises(ValueError):s.bellman_project(p,torch.ones(4),torch.zeros(4,dtype=torch.bool))

    def test_uniform_prior_and_separate_v_gate(self):
        actor,batch,_=setup()
        torch.testing.assert_close(batch.batch['rcvt_old_pv'],torch.full((2,2,51),1/51))
        torch.testing.assert_close(batch.batch['sapo_old_v'],torch.full((2,2),7.5))
        state=dict(batches=10,zero_mse=40.,mean_mse=25.,v_mse=20.,q_mse=40.,clock_mse=25.,return_mean=4.,episodes=80)
        g=gates(state)
        self.assertGreater(g['v'],.99);self.assertEqual(g['q'],0);self.assertEqual(g['transport'],0)
        metrics,_,_=prepare_rcvt_batch(batch,OmegaConf.to_container(actor.sapo),11,state)
        self.assertGreater(metrics['sapo/effective_v_mean'],7.49)
        self.assertAlmostEqual(metrics['sapo/lambda_mean'],.95,places=6)
        self.assertEqual(float(batch.batch['rcvt_gate_transport'].max()),0)
        self.assertEqual(state['batches'],10)

    def test_four_updates_and_frozen_credit(self):
        actor,batch,state=setup()
        old_adv=batch.batch['advantages'].clone();old_teacher=batch.batch['rcvt_old_pv'].clone()
        result=actor.update_policy(batch)
        self.assertEqual(result['selected_critic/online_steps'],4)
        self.assertEqual(result['rcvt/head_only_updates'],3)
        self.assertEqual(result['rcvt/critic_hidden_grad_norm'],0)
        torch.testing.assert_close(old_adv,batch.batch['advantages'],atol=0,rtol=0)
        torch.testing.assert_close(old_teacher,batch.batch['rcvt_old_pv'],atol=0,rtol=0)
        self.assertIsNone(actor._rcvt_detached_features)

    def test_replay_does_not_change_actor_and_resume_next_update(self):
        actor,batch,state=setup()
        _,_,v,q=actor._forward_sapo(batch,1.2)
        features=actor._rcvt_detached_features
        keys=('sapo_turn_mask','sapo_rewards','sapo_dones','sapo_mc_return','rcvt_old_pv')
        cache=[(features,{k:batch.batch[k].clone() for k in keys})]
        before={k:p.detach().clone() for k,p in actor.actor_module.named_parameters()}
        replay_head(actor.selected_critic,cache,2,3,'cpu')
        for k,p in actor.actor_module.named_parameters():
            torch.testing.assert_close(before[k],p,atol=0,rtol=0)
            self.assertIsNone(p.grad)
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            path=Path(tmp)/'head.pt';actor.selected_critic.save(path)
            restored=ReturnAlignedCritic(4,V2);restored.load(path)
            for critic in (actor.selected_critic,restored):replay_head(critic,cache,2,1,'cpu')
            for a,b in zip(actor.selected_critic.model.parameters(),restored.model.parameters()):
                torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_detached_replay_rejects_graph(self):
        actor,batch,_=setup()
        bad=torch.randn(2,2,4,requires_grad=True)
        with self.assertRaises(RuntimeError):replay_head(actor.selected_critic,[((bad,bad),dict(batch.batch))],2,1,'cpu')

    def test_config(self):
        from hydra import initialize_config_dir,compose
        from verl.trainer.ppo.sapo_config import validate_sapo_config
        with initialize_config_dir(version_base=None,config_dir=str(Path(__file__).resolve().parents[2]/'examples/vlnce')):
            cfg=compose(config_name='rcvt_v2')
        validate_sapo_config(cfg)
        self.assertEqual(cfg.rcvt.head_updates_per_batch,4)


if __name__=='__main__':unittest.main()
