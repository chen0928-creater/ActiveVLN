import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from hydra import compose, initialize_config_dir

from tests.trainer.test_sapo_actor_integration import actor_and_batch
from tools.rcvt_window_probe import WindowValue, WINDOW_ARMS
from verl.trainer.ppo.sapo import prepare_sapo_batch
from verl.trainer.ppo.sapo_config import validate_sapo_config
from verl.workers.actor.window_mc_critic import WindowMCCritic


def source(path, dim=4):
    clock = [3., 2., 1.]
    model = WindowValue(dim, WINDOW_ARMS['mean16_clock32'], 3., clock)
    torch.save(dict(model=model.state_dict(), constant=3., clock=clock), path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(path, sha, active):
    actor, batch = actor_and_batch()
    actor.actor_module.config = SimpleNamespace(tie_word_embeddings=False)
    actor.actor_module.get_output_embeddings = lambda: actor.actor_module.output
    actor.selected_critic = WindowMCCritic(path, sha)
    actor.sapo.advantage_mode = 'fixed_sapo'
    actor.sapo.window_mc = dict(enabled=True, use_for_advantage=active)
    actor.sapo.value_loss_coef = actor.sapo.q_loss_coef = 0.
    batch.batch.update(actor.compute_sapo_log_prob(batch))
    batch.batch['ref_log_prob'] = batch.batch['old_log_probs'].clone()
    return actor, batch


class TestWindowOnline(unittest.TestCase):
    def test_only_configuration_difference_is_treatment(self):
        root = Path(__file__).resolve().parents[2]
        from omegaconf import OmegaConf
        configs = []
        with initialize_config_dir(version_base=None, config_dir=str(root/'examples/vlnce')):
            for name in ('window_mc_control', 'window_mc_candidate'):
                cfg = compose(config_name=name, overrides=[
                    'sapo.selected_critic_checkpoint=/userdata/chenkq/test.pt',
                    'sapo.selected_critic_sha256=abc'])
                validate_sapo_config(cfg)
                configs.append(OmegaConf.to_container(cfg, resolve=True))
        def strip_flag(value):
            if isinstance(value, dict):
                return {k: strip_flag(v) for k, v in value.items() if k != 'use_for_advantage'}
            if isinstance(value, list):
                return [strip_flag(v) for v in value]
            return value
        self.assertEqual(strip_flag(configs[0]), strip_flag(configs[1]))

    def test_actual_actor_advantage_update_causality_and_reload(self):
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            path = Path(tmp)/'initial.pt'; sha = source(path)
            control, a = setup(path, sha, False)
            candidate, b = setup(path, sha, True)
            ma, _ = prepare_sapo_batch(a, control.sapo, 1)
            mb, _ = prepare_sapo_batch(b, candidate.sapo, 1)
            self.assertEqual(ma['sapo/window_used_advantage_change'], 0.)
            self.assertGreater(mb['sapo/window_used_advantage_change'], 1e-4)
            self.assertFalse(torch.equal(a.batch['advantages'], b.batch['advantages']))
            torch.testing.assert_close(a.batch['old_log_probs'], b.batch['old_log_probs'], atol=0, rtol=0)
            frozen = b.batch['sapo_old_v'].clone()
            expected = candidate.compute_sapo_log_prob(b)['sapo_old_v']
            perturbed = copy.deepcopy(b)
            perturbed.batch['input_ids'][:, 3:4] = 5
            current = candidate.compute_sapo_log_prob(perturbed)['sapo_old_v']
            torch.testing.assert_close(expected[:, 0], current[:, 0], atol=0, rtol=0)
            # Critic MSE never differentiates into the policy backbone.
            candidate.actor_optimizer.zero_grad(set_to_none=True)
            _, _, v, q = candidate._forward_sapo(b, 1.2)
            candidate.selected_critic.loss_per_episode(v, q, b.batch).mean().backward()
            self.assertTrue(all(p.grad is None for p in candidate.actor_module.parameters()))
            for actor, batch in ((control, a), (candidate, b)):
                old = actor.actor_module.output.weight.detach().clone()
                metrics = actor.update_policy(batch)
                self.assertGreater(metrics['actor/grad_norm'], 0.)
                self.assertGreater(metrics['selected_critic/grad_norm'], 0.)
                self.assertGreater(metrics['selected_critic/max_change'], 0.)
                self.assertFalse(torch.equal(old, actor.actor_module.output.weight))
            torch.testing.assert_close(frozen, b.batch['sapo_old_v'], atol=0, rtol=0)
            expected = candidate.compute_sapo_log_prob(b)
            saved = Path(tmp)/'updated.pt'
            candidate.selected_critic.save(saved)
            replacement = WindowMCCritic(path, sha); replacement.load(saved)
            candidate.selected_critic = replacement
            actual = candidate.compute_sapo_log_prob(b)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)

    def test_identical_to_offline_pooling(self):
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            path = Path(tmp)/'initial.pt'; sha = source(path)
            critic = WindowMCCritic(path, sha)
            w = torch.randn(2, 3, 16, 4); mask = torch.ones(2, 3, 16, dtype=torch.bool)
            mask[0, 0, :7] = False
            turn = torch.ones(2, 3, dtype=torch.bool)
            actual, _ = critic.forward_window(w, mask, turn)
            expected = critic.model(w, mask)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            with self.assertRaises(RuntimeError):
                critic.forward_window(w.requires_grad_(), mask, turn)


if __name__ == '__main__':
    unittest.main()
