"""CPU invariants; run with python -m unittest discover -s tests/trainer -p test_sapo.py."""
import copy
import unittest
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.trainer.ppo.sapo import (
    action_statistics, assert_no_value_tokens, broadcast_turns, clipped_value_loss,
    compute_targets, gather_boundaries, ReservedValueLogitsProcessor, validate_value_tokens,
)
from verl.trainer.ppo.sapo_config import validate_sapo_config
from verl.trainer.ppo.sapo_rollout import pack_turns, termination_type

ROOT = Path(__file__).resolve().parents[2]


class TestSAPO(unittest.TestCase):
    def setUp(self):
        self.c = dict(gamma=.9, lambda_base=.95, lambda_min=.8, lambda_max=.98,
                      tau_rel=.5, r_max=15., normalization_eps=1e-8,
                      warmup_steps=10, ramp_steps=10, advantage_mode='fixed_sapo',
                      value_positive_token_id=4, value_negative_token_id=5, value_temperature=5.)
        self.r = torch.tensor([[0., 0., 3.], [0., 2., 0.]])
        self.d = torch.tensor([[False, False, True], [False, True, False]])
        self.m = torch.tensor([[True, True, True], [True, True, False]])
        self.v = torch.tensor([[1., 2., 3.], [4., 5., 0.]], requires_grad=True)
        self.q = torch.tensor([[2., 3., 4.], [5., 6., 0.]], requires_grad=True)

    def result(self, **updates):
        c = {**self.c, **updates}
        return compute_targets(self.r, self.d, self.m, self.v, self.q, c, 20)

    def test_01_hand_calculated_fixed_gae(self):
        out = self.result()
        expected = torch.tensor([[.8 + .855 * .7, .7, 0.], [.5 - .855 * 3, -3., 0.]])
        torch.testing.assert_close(out['advantage'], expected)

    def test_02_terminal_bootstrap_zero(self):
        out = self.result()
        self.assertEqual(out['q_target'][0, 2], 3)
        self.assertEqual(out['q_target'][1, 1], 2)
        self.assertEqual(out['v_target'][1, 1], 2)

    def test_03_q_target_uses_next_q_not_v(self):
        out = self.result()
        torch.testing.assert_close(out['q_target'][0], torch.tensor([2.7, 3.6, 3.]))

    def test_04_targets_and_reliability_detached(self):
        for value in self.result().values():
            self.assertFalse(value.requires_grad)

    def test_05_constant_lambda_ra_equals_fixed(self):
        out = self.result(lambda_min=.95, lambda_max=.95, advantage_mode='reliability_adaptive')
        torch.testing.assert_close(out['fixed_gae'], out['ra_gae'])

    def test_06_warmup_and_ramp(self):
        c = {**self.c, 'advantage_mode': 'reliability_adaptive'}
        for step in (1, 9, 10):
            out = compute_targets(self.r, self.d, self.m, self.v, self.q, c, step)
            torch.testing.assert_close(out['fixed_gae'], out['advantage'])
        out = compute_targets(self.r, self.d, self.m, self.v, self.q, c, 15)
        torch.testing.assert_close(out['lambda'][self.m], .5 * (.95 + out['lambda_raw'][self.m]))

    def test_07_reliability_direction(self):
        out = self.result(advantage_mode='reliability_adaptive')
        order = out['consistency_error'][self.m].argsort()
        self.assertTrue((out['lambda'][self.m][order].diff() >= 0).all())
        self.assertTrue((out['reliability'][self.m][order].diff() <= 0).all())

    def test_08_variable_length_and_row_permutation(self):
        out = self.result()
        shuffled = compute_targets(self.r.flip(0), self.d.flip(0), self.m.flip(0),
                                   self.v.flip(0), self.q.flip(0), self.c, 20)
        for key in out:
            torch.testing.assert_close(out[key], shuffled[key].flip(0))

    def test_09_only_valid_turn_normalization(self):
        a = self.result()['normalized_advantage']
        torch.testing.assert_close(a[self.m].mean(), torch.tensor(0.), atol=1e-6, rtol=0)
        torch.testing.assert_close(a[self.m].std(unbiased=False), torch.tensor(1.))
        self.assertEqual(a[~self.m].sum(), 0)

    def test_10_policy_mask_and_no_value_policy_gradient(self):
        logits = torch.randn(3, 6, requires_grad=True)
        labels = torch.tensor([0, 1, 2])
        lp, entropy = action_statistics(logits, labels, [4, 5])
        torch.testing.assert_close(lp, logits[:, :4].log_softmax(-1).gather(-1, labels[:, None])[:, 0])
        (-lp.mean() - .01 * entropy.mean()).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[:, 4:].abs().sum(), 0)

    def test_11_reserved_tokens_not_generated_or_forwarded(self):
        z = torch.zeros(6); z[4:] = 1e6
        z = ReservedValueLogitsProcessor([4, 5])([], z)
        self.assertTrue(torch.isneginf(z[4:]).all())
        self.assertLess(int(z.argmax()), 4)
        with self.assertRaises(RuntimeError):
            assert_no_value_tokens([0, 4], [4, 5])

    def test_12_boundaries_and_future_observation_leak(self):
        # Prefix-sum toy causal model: future perturbations cannot affect readouts.
        inputs = torch.randn(1, 9, 6)
        starts, ends, mask = torch.tensor([[2, 6]]), torch.tensor([[4, 8]]), torch.ones(1, 2, dtype=torch.bool)
        logits = inputs.cumsum(1)
        v, q = gather_boundaries(logits, starts, ends, mask, self.c)
        changed = inputs.clone(); changed[:, 4:] += 100
        v2, q2 = gather_boundaries(changed.cumsum(1), starts, ends, mask, self.c)
        torch.testing.assert_close(v[:, 0], v2[:, 0]); torch.testing.assert_close(q[:, 0], q2[:, 0])
        expected_q = 15 * ((logits[0, 3, 4] - logits[0, 3, 5]) / 5).clamp(-1, 1)
        torch.testing.assert_close(q[0, 0], expected_q)

    def test_13_broadcast_action_only(self):
        actions = torch.tensor([[0, 1, 1, 0, 1, 0]])
        out = broadcast_turns(torch.tensor([[2., -3.]]), torch.tensor([[4, 7]]),
                              torch.tensor([[6, 8]]), torch.tensor([[True, True]]), actions, 3)
        torch.testing.assert_close(out, torch.tensor([[0., 2., 2., 0., -3., 0.]]))

    def test_14_value_and_q_joint_gradient(self):
        torch.manual_seed(7)
        model = torch.nn.Linear(3, 6)
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        x = torch.randn(1, 5, 3)
        z = model(x)
        v, q = gather_boundaries(z, torch.tensor([[2]]), torch.tensor([[4]]), torch.tensor([[True]]), self.c)
        lp, _ = action_statistics(z[:, 1:3], torch.tensor([[0, 1]]), [4, 5])
        old_v, old_q = v.detach().clone(), q.detach().clone()
        vl, _ = clipped_value_loss(v, old_v, torch.ones_like(v) * 3, 15, .2)
        ql, _ = clipped_value_loss(q, old_q, torch.ones_like(q) * 4, 15, .2)
        before = model.weight.detach().clone()
        (-lp.mean() + vl.mean() + ql.mean()).backward()
        self.assertGreater(float(model.weight.grad[4:].abs().sum()), 0)
        self.assertGreater(float(model.weight.grad[:4].abs().sum()), 0)
        opt.step()
        self.assertFalse(torch.equal(before, model.weight))
        torch.testing.assert_close(old_v, v.detach()); torch.testing.assert_close(old_q, q.detach())

    def test_15_mc_diagnostic_and_bound_check(self):
        out = self.result()
        torch.testing.assert_close(out['mc_return'], torch.tensor([[2.43, 2.7, 3.], [1.8, 2., 0.]]))
        with self.assertRaises(ValueError): self.result(r_max=1)

    def test_16_incomplete_and_corrupt_trajectories_rejected(self):
        self.d[0, 2] = False
        with self.assertRaises(ValueError): self.result()
        self.d[0, 2] = True; self.d[0, 0] = True
        with self.assertRaises(ValueError): self.result()

    def test_17_config_isolation(self):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'examples/vlnce')):
            configs = {name: compose(config_name=name) for name in ('grpo_current', 'sapo_fixed', 'ra_sapo')}
            official = compose(config_name='train_vlnce_official_2gpu_h800')
        for name in ('sapo_fixed', 'ra_sapo'): validate_sapo_config(configs[name])
        grpo = configs['grpo_current']
        self.assertFalse(grpo.sapo.enabled)
        self.assertEqual(grpo.actor_rollout_ref.rollout.n, official.actor_rollout_ref.rollout.n)
        self.assertEqual(grpo.algorithm, official.algorithm)
        a, b = [OmegaConf.to_container(configs[k], resolve=True) for k in ('sapo_fixed', 'ra_sapo')]
        def flatten(d, prefix=''):
            result = {}
            for k, v in d.items():
                if isinstance(v, dict): result.update(flatten(v, prefix + k + '.'))
                else: result[prefix + k] = v
            return result
        a, b = flatten(a), flatten(b)
        changed = [k for k in a if a[k] != b[k]]
        self.assertTrue(all(k.endswith('advantage_mode') or k == 'ra_sapo.enabled' for k in changed), changed)

    def test_18_existing_grpo_formula(self):
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
        import numpy as np
        rewards = torch.tensor([[0., 1.], [0., 3.], [0., 0.], [0., 2.]])
        a, _ = compute_grpo_outcome_advantage(rewards, torch.ones_like(rewards), np.array(['a', 'a', 'b', 'b']))
        expected = torch.tensor([[-1., -1.], [1., 1.], [-1., -1.], [1., 1.]]) / (2 ** .5 + 1e-6)
        torch.testing.assert_close(a, expected)

    def test_19_real_token_ids(self):
        model = '/userdata/chenkq/rae_vln/hf_cache/activevln/Qwen2.5-VL-3B_rl_r2r_4000'
        self.assertEqual(validate_value_tokens(model, 151665, 151666)['model_vocab_size'], 151936)
        with self.assertRaises(ValueError): validate_value_tokens(model, 0, 151666)

    def test_20_termination_classification(self):
        self.assertEqual(termination_type(True, {'task_success': True}), 'success')
        self.assertEqual(termination_type(True, {'end_reason': 'episode steps exceeded'}), 'max_step_truncation')
        self.assertEqual(termination_type(True, {'end_reason': 'goal not reached'}), 'stop_failure')


if __name__ == '__main__': unittest.main()
