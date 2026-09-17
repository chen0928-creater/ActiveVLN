import unittest
from types import SimpleNamespace
import torch
from omegaconf import OmegaConf
from verl.workers.actor.sapo_precision import contrast_readout, install_precision_head


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=False)
        self.lm_head = torch.nn.Linear(4, 8, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


class TestPrecision(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.create(dict(value_positive_token_id=6, value_negative_token_id=7,
                                         r_max=15., value_temperature=5.))

    def test_cancellation_reproduced_and_fixed(self):
        hidden = torch.ones(1, 4, 4)
        weight = torch.ones(8, 4)
        weight[6] += 1e-5
        rounded = (hidden.bfloat16() @ weight.bfloat16().T).float()
        self.assertEqual(float((rounded[..., 6]-rounded[..., 7]).abs().max()), 0)
        v, q = contrast_readout(hidden, weight, torch.tensor([[2]]), torch.tensor([[3]]),
                                torch.tensor([[True]]), self.cfg)
        self.assertGreater(float(v), 0)
        torch.testing.assert_close(v, q)
        torch.testing.assert_close(v[0, 0], 3 * (weight[6]-weight[7]).sum())

    def test_same_state_dict_policy_and_value_learning(self):
        torch.manual_seed(9)
        model = Tiny()
        keys = list(model.state_dict())
        head = install_precision_head(model)
        self.assertEqual(keys, list(model.state_dict()))
        h = torch.randn(1, 4, 4)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            policy = torch.nn.functional.linear(h, head.weight)
            head._sapo_readout_context = (torch.tensor([[2]]), torch.tensor([[3]]), torch.tensor([[True]]), self.cfg)
            actual = head(h)
        torch.testing.assert_close(policy, actual)
        self.assertEqual(actual.dtype, torch.bfloat16)
        old = head.weight.detach().clone()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(20):
            with torch.autocast('cpu', dtype=torch.bfloat16): head(h)
            v, q = head._sapo_readout
            loss = (v-2).square().mean() + (q-3).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
        self.assertLess(losses[-1], losses[0])
        self.assertGreater(float((head.weight[6:] - old[6:]).abs().max()), 0)
        self.assertEqual(v.dtype, torch.float32)

    def test_tied_embedding_parameter_is_preserved(self):
        model = Tiny()
        model.config.tie_word_embeddings = True
        model.embedding = torch.nn.Embedding(8, 4)
        model.lm_head.weight = model.embedding.weight
        model.get_input_embeddings = lambda: model.embedding
        original = model.lm_head.weight
        count = sum(p.numel() for p in model.parameters())
        head = install_precision_head(model)
        self.assertIs(head.weight, original)
        self.assertIs(head.weight, model.embedding.weight)
        self.assertEqual(sum(p.numel() for p in model.parameters()), count)

    def test_reject_pre_rounded_weight(self):
        with self.assertRaises(RuntimeError):
            contrast_readout(torch.ones(1, 4, 4), torch.ones(8, 4, dtype=torch.bfloat16),
                             torch.tensor([[2]]), torch.tensor([[3]]), torch.tensor([[True]]), self.cfg)

    def test_forward_rejects_stale_rows_until_explicit_refresh(self):
        from verl.workers.actor.sapo_precision import refresh_expected_rows
        model = Tiny()
        head = install_precision_head(model)
        refresh_expected_rows(model, self.cfg)
        head(torch.ones(1, 4, 4))
        with torch.no_grad(): head.weight[6].add_(.01)
        with self.assertRaisesRegex(RuntimeError, 'STALE FORWARD'):
            head(torch.ones(1, 4, 4))
        refresh_expected_rows(model, self.cfg)
        head(torch.ones(1, 4, 4))
        self.assertEqual(head._sapo_forward_checks, 2)

    def test_consistent_zero_critics_are_not_trusted(self):
        from verl.trainer.ppo.sapo import update_critic_readiness, critic_readiness_gate, compute_adaptive_lambda
        zeros = [{'v_old': 0., 'q_old': 0., 'mc_return': 5.}]
        state = update_critic_readiness(None, zeros)
        self.assertEqual(critic_readiness_gate(state), 0.)
        self.assertEqual(critic_readiness_gate(None), 0.)
        cfg = dict(lambda_base=.95, lambda_min=.95, lambda_max=1., warmup_steps=10, ramp_steps=10,
                   _critic_readiness_gate=critic_readiness_gate(state))
        used, _, _ = compute_adaptive_lambda(torch.ones(2), cfg, 20)
        torch.testing.assert_close(used, torch.ones(2))
        good = update_critic_readiness(None, [{'v_old': 5., 'q_old': 5., 'mc_return': 5.}])
        self.assertEqual(critic_readiness_gate(good), 1.)
        cfg['_critic_readiness_gate'] = 1.
        used, _, _ = compute_adaptive_lambda(torch.tensor([1., 0.]), cfg, 20)
        torch.testing.assert_close(used, torch.tensor([.95, 1.]))


if __name__ == '__main__': unittest.main()
