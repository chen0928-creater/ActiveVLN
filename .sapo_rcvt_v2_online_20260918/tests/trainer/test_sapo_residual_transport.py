import copy
import unittest

import torch

from verl.trainer.ppo.sapo_residual_transport import ResidualOutcomeCritic,disagreement_lambda
from tools.sapo_residual_probe import factory_for,base_arm,load_model,action_sensitivity,ARMS
from tools.sapo_cvt_probe import fit_one
from tests.trainer.test_sapo_target_probe import records


class TestResidualTransport(unittest.TestCase):
    def model(self,**kwargs):
        torch.manual_seed(2026)
        return ResidualOutcomeCritic(torch.ones(8),torch.ones(247)/247,**kwargs)

    def test_initial_zero_residual_probabilities_equal_and_normalized(self):
        model=self.model()
        pv,pq=model.distributions(torch.randn(2,4,8),torch.randn(2,4,8))
        torch.testing.assert_close(pv,pq,atol=0,rtol=0)
        torch.testing.assert_close(pv.sum(-1),torch.ones(2,4))
        shifted=model.support.shift(pv[:,1:])
        torch.testing.assert_close(model.support.mean(shifted),.99*model.support.mean(pv[:,1:]))

    def test_state_only_negative_control_and_v_action_invariance(self):
        for use_action in (True,False):
            model=self.model(use_action=use_action)
            with torch.no_grad():
                model.residual[-1].weight.normal_(0,.1)
            vh,qh=torch.randn(2,5,8),torch.randn(2,5,8)
            pv,pq=model.distributions(vh,qh)
            changed_v,changed_q=model.distributions(vh,qh+torch.randn_like(qh))
            torch.testing.assert_close(pv,changed_v,atol=0,rtol=0)
            if use_action:self.assertGreater(float((pq-changed_q).abs().max()),1e-7)
            else:torch.testing.assert_close(pq,changed_q,atol=0,rtol=0)
            # Later features cannot alter predictions at earlier positions.
            vh[:,3:]+=10;qh[:,3:]-=10
            late_v,late_q=model.distributions(vh,qh)
            torch.testing.assert_close(pv[:,:3],late_v[:,:3],atol=0,rtol=0)
            torch.testing.assert_close(pq[:,:3],late_q[:,:3],atol=0,rtol=0)

    def test_q_loss_feedback_is_explicit_ablation(self):
        for detach in (True,False):
            model=self.model(detach_state=detach)
            _,pq=model.distributions(torch.randn(2,3,8),torch.randn(2,3,8))
            (-pq[...,0].log().mean()).backward()
            grads=[p.grad for p in model.state.parameters()]
            if detach:self.assertTrue(all(g is None for g in grads))
            else:self.assertGreater(sum(float(g.abs().sum()) for g in grads),0.)
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.residual.parameters()),0.)

    def test_lambda_defaults_to_fixed_not_unearned_confidence(self):
        js=torch.tensor([[0.,.1,.6,0.]])
        mask=torch.tensor([[True,True,True,False]])
        torch.testing.assert_close(disagreement_lambda(js,mask),torch.tensor([[.95,.95,.95,0.]]))
        candidate=disagreement_lambda(js,mask,validated=True)
        self.assertTrue(torch.all(candidate[0,1:3]>candidate[0,:2]))
        self.assertLessEqual(float(candidate.max()),1.)
        self.assertFalse(candidate.requires_grad)
        with self.assertRaises(ValueError):disagreement_lambda(js,mask,tau=0)

    def test_fit_update_reload_no_heldout_label_leakage(self):
        rows=records()
        changed=copy.deepcopy(rows[8:])
        for row in changed:row['target']*=.5;row['reward']*=.5
        for name in ARMS[3:]:
            a,s=fit_one(rows[:8],rows[8:],torch.zeros(8),base_arm(name),2026,updates=6,warmup=3,model_factory=factory_for(name))
            b,t=fit_one(rows[:8],changed,torch.zeros(8),base_arm(name),2026,updates=6,warmup=3,model_factory=factory_for(name))
            self.assertEqual(a['train_curve'],b['train_curve'])
            for key in s['model']:torch.testing.assert_close(s['model'][key],t['model'][key],atol=0,rtol=0)
            self.assertGreater(a['max_parameter_change'],0.)
            model=load_model(s,name)
            metrics=action_sensitivity(model,rows[8:],s['constant'])
            if name=='state_only_transport':self.assertEqual(metrics['q_mean_absolute_change'],0.)


if __name__=='__main__':unittest.main()
