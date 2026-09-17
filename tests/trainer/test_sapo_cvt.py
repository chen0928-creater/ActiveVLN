import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from verl.trainer.ppo.sapo_cvt import OutcomeSupport, OutcomeCritic, js_divergence, categorical_kl
from tools.sapo_cvt_probe import (ARMS, SEEDS, PREVIOUS, prepare, labeled_pack, fit_one,
                                  summarize, make_model)
from tests.trainer.test_sapo_target_probe import records


class TestCVT(unittest.TestCase):
    def test_labels_preserve_weighted_reward_and_turn_discount(self):
        support=OutcomeSupport()
        reward=torch.tensor([0.,1.37,7.93,14.8,15.,0.])
        k=torch.tensor([0,1,9,39,40,3])
        success=torch.tensor([False,True,True,True,True,True])
        labels=support.labels(reward,k,success)
        torch.testing.assert_close(labels.sum(-1),torch.ones(6))
        torch.testing.assert_close(support.mean(labels),reward*.99**k)
        self.assertEqual(float(labels[0,0]),1.)
        self.assertEqual(float(labels[-1,0]),0.) # Success with zero reward != FAIL.

    def test_transport_mass_mean_failure_and_overflow(self):
        support=OutcomeSupport()
        p=support.labels(torch.tensor([0.,7.4,15.]),torch.tensor([0,0,39]),
                         torch.tensor([False,True,True]))
        shifted=support.shift(p)
        torch.testing.assert_close(shifted.sum(-1),p.sum(-1))
        torch.testing.assert_close(support.mean(shifted),.99*support.mean(p))
        self.assertEqual(float(shifted[0,0]),1.)
        with self.assertRaises(ValueError):
            support.shift(support.labels(torch.tensor([15.]),torch.tensor([40]),torch.tensor([True])))

    def test_horizon_mask_does_not_use_observed_future_length(self):
        prior=torch.ones(247)/247
        model=OutcomeCritic(torch.ones(8),prior)
        feature=torch.randn(7,8)
        with torch.no_grad():
            p=model.distributions(feature,feature)[0]
            short=model.distributions(feature[:2],feature[:2])[0]
            torch.testing.assert_close(p[:2],short,atol=0,rtol=0)
            shifted=model.support.shift(p[1:])
            torch.testing.assert_close(model.support.mean(shifted),.99*model.support.mean(p[1:]))
        for position in range(7):
            grid=p[position,1:].reshape(41,6)
            self.assertEqual(float(grid[41-position:].sum()),0.)

    def test_kl_teacher_detached_student_has_gradient(self):
        model=OutcomeCritic(torch.ones(8),torch.ones(247)/247)
        pv,pq=model.distributions(torch.randn(2,4,8),torch.randn(2,4,8))
        teacher=model.support.shift(pv[:,1:].detach())
        loss=categorical_kl(teacher,pq[:,:-1]).mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.heads[0].parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.heads[1].parameters()),0.)

    def test_js_is_symmetric_nonnegative_bounded(self):
        p=torch.softmax(torch.randn(9,247),-1)
        q=torch.softmax(torch.randn(9,247),-1)
        torch.testing.assert_close(js_divergence(p,q),js_divergence(q,p))
        torch.testing.assert_close(js_divergence(p,p),torch.zeros(9),atol=1e-7,rtol=0)
        self.assertTrue((js_divergence(p,q)>=0).all())
        self.assertTrue((js_divergence(p,q)<=.693148).all())

    def test_labels_handle_padding_and_fail_on_dense_reward(self):
        rows=records()
        data=labeled_pack(rows,OutcomeSupport())
        torch.testing.assert_close(data['label'].sum(-1),data['mask'].float())
        bad=copy.deepcopy(rows)
        bad[0]['reward'][0]=1
        with self.assertRaises(ValueError):labeled_pack(bad,OutcomeSupport())

    def test_all_arms_update_reload_and_holdout_cannot_change_fit(self):
        rows=records()
        changed=copy.deepcopy(rows[8:])
        for r in changed:
            r['target']*=.5
            r['reward']*=.5
        for arm in ARMS:
            report,checkpoint=fit_one(rows[:8],rows[8:],torch.zeros(8),arm,2026,updates=6,warmup=3)
            other,ck2=fit_one(rows[:8],changed,torch.zeros(8),arm,2026,updates=6,warmup=3)
            self.assertGreater(report['max_parameter_change'],0.)
            self.assertTrue(report['reload_verified'])
            self.assertEqual(report['train_curve'],other['train_curve'])
            for key in checkpoint['model']:
                torch.testing.assert_close(checkpoint['model'][key],ck2['model'][key],atol=0,rtol=0)
            with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
                path=Path(tmp)/'critic.pt'
                torch.save(checkpoint,path)
                stored=torch.load(path,map_location='cpu',weights_only=False)
                replica=make_model(arm,stored['delta'],stored['scale'],stored['constant'],stored['prior'])
                replica.load_state_dict(stored['model'])
            json.dumps(report,allow_nan=False)

    def test_summary_all_arms_and_seeds_serializable(self):
        rows=records()
        results=[]
        for arm in ARMS:
            result,_=fit_one(rows[:8],rows[8:],torch.zeros(8),arm,2026,updates=3,warmup=1)
            results.extend([{**result,'seed':seed} for seed in SEEDS])
        for exploratory in (True,False):
            report=summarize(results,exploratory)
            json.dumps(report,allow_nan=False)
            self.assertEqual(report['policy_optimizer_steps'],0)
            if exploratory:self.assertEqual(report['promising_arms'],[])

    def test_fresh_data_excludes_all_previous640_ids(self):
        old=json.loads((PREVIOUS/'target_protocol.json').read_text())
        oldids=set(old['excluded_prior_ids']+old['fit_episode_ids']+old['test_episode_ids'])
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            path=Path(tmp);prepare(path)
            protocol=json.loads((path/'target_protocol.json').read_text())
            fit,test=set(protocol['fit_episode_ids']),set(protocol['test_episode_ids'])
            self.assertEqual((len(fit),len(test)),(384,128))
            self.assertFalse(fit&test or (fit|test)&oldids)
            self.assertEqual(protocol['arms'],list(ARMS))
            with self.assertRaises(FileExistsError):prepare(path)

    def test_named_config_preserves_frozen_lifecycle_checks(self):
        from hydra import compose,initialize_config_dir
        from verl.trainer.ppo.sapo_config import validate_sapo_config
        root=Path(__file__).resolve().parents[2]
        with initialize_config_dir(version_base=None,config_dir=str(root/'examples/vlnce')):
            cfg=compose(config_name='ra_sapo_critic_cvt_probe')
        validate_sapo_config(cfg)
        self.assertTrue(cfg.sapo.critic_probe_only)
        self.assertTrue(cfg.sapo.integrity_checks)
        self.assertFalse(cfg.data.shuffle)
        self.assertEqual(cfg.trainer.total_training_steps,64)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
