import copy
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from tests.trainer.test_sapo_actor_integration import actor_and_batch
from tools.sapo_online_factory import ARMS,make_model
from tools.auto_selected_handoff import select,ARMS as CANDIDATES
from verl.workers.actor.selected_critic import SelectedCritic
from verl.workers.actor.sapo_precision import install_precision_head
from verl.trainer.ppo.sapo import prepare_sapo_batch


def checkpoint(path,arm,dim=4):
    torch.manual_seed(2026)
    delta=torch.ones(dim)*.001
    scale=torch.ones(dim)
    prior=torch.ones(247)/247
    model=make_model(arm,delta,scale,3.,prior)
    torch.save(dict(arm=arm,seed=2026,delta=delta,scale=scale,constant=3.,prior=prior,
                    model=model.state_dict()),path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_actor(path,sha):
    actor,batch=actor_and_batch()
    actor.actor_module.output.bias=None
    actor.actor_module.config=SimpleNamespace(tie_word_embeddings=False)
    actor.actor_module.get_output_embeddings=lambda:actor.actor_module.output
    install_precision_head(actor.actor_module)
    actor.sapo.fp32_value_contrast=True
    actor.sapo.advantage_mode='fixed_sapo'
    actor.selected_critic=SelectedCritic(path,sha)
    old=actor.compute_sapo_log_prob(batch)
    batch.batch.update(old)
    batch.batch['ref_log_prob']=old['old_log_probs'].clone()
    prepare_sapo_batch(batch,actor.sapo,1)
    return actor,batch


class TestSelectedCritic(unittest.TestCase):
    def test_training_jsonl_preserves_selected_critic_metrics(self):
        # This persisted stream is the launch gate, not only console output.
        import ast
        source=Path(__file__).resolve().parents[2]/'verl/trainer/ppo/ray_trainer.py'
        tree=ast.parse(source.read_text())
        prefixes=[node.value for node in ast.walk(tree) if isinstance(node,ast.Constant)
                  and node.value=='selected_critic/']
        self.assertTrue(prefixes,'selected critic metrics must survive JSONL prefix filtering')

    def test_all_seven_actual_actor_update_and_serialized_reload(self):
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            for arm in ARMS:
                path=Path(tmp)/f'{arm}.pt'
                sha=checkpoint(path,arm)
                actor,batch=setup_actor(path,sha)
                policy_before=actor.actor_module.output.weight.detach().clone()
                old_v=batch.batch['sapo_old_v'].clone()
                metrics=actor.update_policy(batch)
                self.assertGreater(metrics['actor/grad_norm'],0)
                self.assertGreater(metrics['selected_critic/grad_norm'],0)
                self.assertGreater(metrics['selected_critic/max_change'],0)
                self.assertEqual(metrics['selected_critic/online_steps'],1)
                self.assertFalse(torch.equal(policy_before,actor.actor_module.output.weight))
                torch.testing.assert_close(old_v,batch.batch['sapo_old_v'],atol=0,rtol=0)
                saved=Path(tmp)/f'{arm}_updated.pt'
                actor.selected_critic.save(saved)
                restored=SelectedCritic(path,sha)
                restored.load(saved)
                for k,value in restored.model.state_dict().items():
                    torch.testing.assert_close(value,actor.selected_critic.model.state_dict()[k],atol=0,rtol=0)
                self.assertEqual(restored.online_steps,1)
                expected=actor.compute_sapo_log_prob(batch)
                actor.selected_critic=restored
                actual=actor.compute_sapo_log_prob(batch)
                for k in expected:torch.testing.assert_close(actual[k],expected[k],atol=0,rtol=0)
                self.assertIsNone(actor.actor_module.output._sapo_selected_features)

    def test_finite_sidecar_loss_and_no_backbone_gradient(self):
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            path=Path(tmp)/'critic.pt'
            sha=checkpoint(path,'cvt_transport')
            actor,batch=setup_actor(path,sha)
            actor.actor_optimizer.zero_grad(set_to_none=True)
            _,_,v,q=actor._forward_sapo(batch,1.2)
            loss=actor.selected_critic.loss_per_episode(v,q,batch.batch).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is None for p in actor.actor_module.parameters()))
            self.assertTrue(any(p.grad is not None for p in actor.selected_critic.model.parameters()))
            bad=torch.randn(1,2,4,requires_grad=True)
            with self.assertRaises(RuntimeError):
                actor.selected_critic.forward(bad,bad,torch.ones(1,2,dtype=torch.bool))

    def test_reject_wrong_source_checksum(self):
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            path=Path(tmp)/'critic.pt'
            checkpoint(path,'independent_mc')
            with self.assertRaises(ValueError):SelectedCritic(path,'0'*64)

    def test_fixed_lambda_new_config(self):
        from hydra import compose,initialize_config_dir
        from verl.trainer.ppo.sapo_config import validate_sapo_config
        root=Path(__file__).resolve().parents[2]
        with initialize_config_dir(version_base=None,config_dir=str(root/'examples/vlnce')):
            cfg=compose(config_name='sapo_selected_critic',overrides=[
                'sapo.selected_critic_checkpoint=/userdata/chenkq/test.pt','sapo.selected_critic_sha256=abc'])
        validate_sapo_config(cfg)
        self.assertFalse(cfg.ra_sapo.enabled)
        self.assertEqual(cfg.sapo.lambda_base,.95)
        self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr,1e-6)

    def test_selection_rejects_exploratory_and_no_passing_fallback(self):
        with self.assertRaises(ValueError):select({'phase':'complete','exploratory':True})
        row=dict(skill_mean=.08,skill_min=.07,ev_mean=.04,passes=True,
                 gain_vs_shared_td1_familywise_ci=[.01,.1],gain_vs_fit_constant_ci95=[.01,.2],
                 gain_vs_clock_prior_familywise_ci=[.01,.1],gain_vs_cvt_mc_familywise_ci=[.01,.1])
        report=dict(phase='complete',exploratory=False,policy_optimizer_steps=0,benchmark_episodes_used=0,
                    promising_arms=[],arms={a:dict(promising=False,heads={h:copy.deepcopy(row) for h in ('v','q')}) for a in CANDIDATES})
        self.assertIsNone(select(report))
        report['promising_arms']=['independent_td1','cvt_mc']
        for arm in report['promising_arms']:report['arms'][arm]['promising']=True
        self.assertEqual(select(report),'independent_td1') # Fixed tie order.
        for h in ('v','q'):report['arms']['cvt_mc']['heads'][h]['skill_mean']=.09
        self.assertEqual(select(report),'cvt_mc')
        report['arms']['cvt_mc']['heads']['v']['gain_vs_clock_prior_familywise_ci'][0]=-.01
        self.assertEqual(select(report),'independent_td1')
        report['arms']['independent_td1']['heads']['q']['passes']=False
        self.assertIsNone(select(report))
        json.dumps(report,allow_nan=False)


if __name__=='__main__':unittest.main()
