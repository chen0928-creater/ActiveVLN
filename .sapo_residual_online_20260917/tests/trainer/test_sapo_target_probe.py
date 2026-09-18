import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from tools.sapo_target_probe import ARMS, SEEDS, prepare, targets, nstep_target, fit_one, summarize
from verl.trainer.ppo.sapo import compute_sarsa_targets, compute_fixed_gae


def records():
    torch.manual_seed(12)
    rows=[]
    for i in range(12):
        n=3+i%3
        reward=torch.zeros(n);reward[-1]=7 if i%2 else 0
        done=torch.zeros(n,dtype=torch.bool);done[-1]=True
        mc=compute_fixed_gae(reward[None],done[None],torch.ones(1,n,dtype=torch.bool),.99,1.)[0]
        rows.append(dict(episode_id=str(i),vh=torch.randn(n,8),qh=torch.randn(n,8),
                         reward=reward,target=mc,done=done))
    return rows


class TestTargetProbe(unittest.TestCase):
    def test_one_step_matches_current_q_target_and_terminal(self):
        reward=torch.tensor([[0.,0.,5.,0.]])
        done=torch.tensor([[False,False,True,True]])
        mask=torch.tensor([[True,True,True,False]])
        q=torch.tensor([[1.,2.,3.,999.]])
        got=nstep_target(reward,done,mask,q,1)
        torch.testing.assert_close(got,compute_sarsa_targets(reward,done,q,.99)*mask)
        torch.testing.assert_close(got,torch.tensor([[1.98,2.97,5.,0.]]))

    def test_multistep_reaches_mc_without_crossing_terminal(self):
        reward=torch.tensor([[0.,0.,5.,0.]])
        done=torch.tensor([[False,False,True,True]])
        mask=torch.tensor([[True,True,True,False]])
        q=torch.tensor([[1.,2.,3.,999.]])
        expected=compute_fixed_gae(reward,done,mask,.99,1.)
        torch.testing.assert_close(nstep_target(reward,done,mask,q,5),expected)
        torch.testing.assert_close(nstep_target(reward,done,mask,q,2),torch.tensor([[.99**2*3,.99*5,5.,0.]]))

    def test_warmup_switch_and_detachment(self):
        reward=torch.tensor([[0.,0.,6.]])
        done=torch.tensor([[False,False,True]])
        mask=torch.ones_like(done)
        v=torch.ones(1,3,requires_grad=True);q=torch.zeros(1,3,requires_grad=True)
        base=targets(reward,done,mask,v,q,'td1',1)
        for arm in ('mc100_td1','n5_100_td1'):
            before=targets(reward,done,mask,v,q,arm,100)
            after=targets(reward,done,mask,v,q,arm,101)
            torch.testing.assert_close(before[0],base[0])
            torch.testing.assert_close(after[1],base[1])
            self.assertGreater(float(before[1][0,0]),float(base[1][0,0]))
            self.assertFalse(before[0].requires_grad)
            self.assertFalse(before[1].requires_grad)

    def test_prepare_excludes_old_and_precommits_disjoint_test(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            p=Path(tmp);prepare(p)
            cfg=json.loads((p/'target_protocol.json').read_text())
            fit=set(cfg['fit_episode_ids']);test=set(cfg['test_episode_ids']);old=set(cfg['excluded_prior_ids'])
            self.assertEqual((len(fit),len(test)),(384,128))
            self.assertFalse(fit&test or (fit|test)&old)
            rows=pq.read_table(p/'train512.parquet',columns=['extra_info']).to_pylist()
            self.assertEqual({str(r['extra_info']['episode_id']) for r in rows},fit|test)
            self.assertTrue(all(r['extra_info']['split']=='train' for r in rows))
            with self.assertRaises(FileExistsError):prepare(p)

    def test_test_targets_do_not_change_fit(self):
        rows=records();fit,test=rows[:8],rows[8:]
        corrupted=[{**r,'target':r['target']+100} for r in test]
        for arm in ARMS:
            a,s1=fit_one(fit,test,torch.zeros(8),15.,5.,arm,2026,6,3)
            b,s2=fit_one(fit,corrupted,torch.zeros(8),15.,5.,arm,2026,6,3)
            self.assertEqual(a['fit_curve'],b['fit_curve'])
            for step in s1:
                for k in s1[step]:torch.testing.assert_close(s1[step][k],s2[step][k],atol=0,rtol=0)

    def test_summary_serializable_with_all_arms_and_seeds(self):
        rows=records();result=[]
        for arm in ARMS:
            r,_=fit_one(rows[:8],rows[8:],torch.zeros(8),15.,5.,arm,2026,3,1)
            result.extend([{**r,'seed':seed} for seed in SEEDS])
        report=summarize(result)
        json.dumps(report,allow_nan=False)
        self.assertEqual(report['status'],'not_passed')
        self.assertEqual(report['policy_optimizer_steps'],0)

    def test_named_config_resolves(self):
        from hydra import compose,initialize_config_dir
        from omegaconf import OmegaConf
        from verl.trainer.ppo.sapo_config import validate_sapo_config
        with initialize_config_dir(version_base=None,config_dir=str(Path(__file__).resolve().parents[2]/'examples/vlnce')):
            cfg=compose(config_name='ra_sapo_critic_target_probe')
        validate_sapo_config(cfg)
        c=OmegaConf.to_container(cfg,resolve=True)
        self.assertTrue(c['sapo']['critic_probe_only'])
        self.assertEqual(c['trainer']['total_training_steps'],64)
        self.assertEqual(c['data']['val_files'],c['data']['train_files'])


if __name__=='__main__':unittest.main()
