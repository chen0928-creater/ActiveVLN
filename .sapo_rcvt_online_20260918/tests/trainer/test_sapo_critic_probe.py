import tempfile
import unittest
from pathlib import Path

import torch

from tools.analyze_sapo_critic_probe import episode_split, fit_contrast, regression_metrics


class TestCriticProbe(unittest.TestCase):
    def test_constant_prediction_is_not_discrimination(self):
        target = torch.tensor([0., 0., 10., 10.])
        result = regression_metrics(torch.full_like(target, 5.), target, torch.ones_like(target), 5.)
        self.assertAlmostEqual(result['skill_vs_fit_mean'], 0.)
        self.assertAlmostEqual(result['explained_variance'], 0.)
        good = regression_metrics(target, target, torch.ones_like(target), 5.)
        self.assertAlmostEqual(good['skill_vs_fit_mean'], 1.)
        degenerate = regression_metrics(torch.ones(4), torch.ones(4), torch.ones(4), 1.)
        self.assertEqual(degenerate['explained_variance'], 0.)
        self.assertEqual(degenerate['skill_vs_fit_mean'], 0.)

    def test_full_config_resolves_and_disables_benchmark(self):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        from verl.trainer.ppo.sapo_config import validate_sapo_config
        root = Path(__file__).resolve().parents[2]
        with initialize_config_dir(version_base=None, config_dir=str(root / 'examples/vlnce')):
            cfg = compose(config_name='ra_sapo_critic_probe')
        validate_sapo_config(cfg)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        self.assertEqual(resolved['data']['train_files'], resolved['data']['val_files'])
        self.assertTrue(resolved['sapo']['critic_probe_only'])
        self.assertFalse(resolved['trainer']['val_before_train'])
        self.assertEqual(resolved['trainer']['test_freq'], -1)

    def test_saved_features_to_report_end_to_end(self):
        import json
        import pyarrow.parquet as pq
        from tools.analyze_sapo_critic_probe import report
        rows = pq.read_table('/userdata/chenkq/rae_vln/data/activevln_training/r2r_4000_train.parquet',
                             columns=['extra_info']).to_pylist()[:16]
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            run = Path(tmp)
            dest = run / 'checkpoints/critic_features'
            dest.mkdir(parents=True)
            for batch in (1, 2):
                for rank in (0, 1):
                    records = []
                    for j in range(4):
                        i = (batch-1)*8+rank*4+j
                        h = torch.randn(3, 4)
                        records.append(dict(episode_id=str(rows[i]['extra_info']['episode_id']),
                            vh=h, qh=h, target=torch.full((3,), 5. if i%2 else 0.),
                            done=torch.tensor([False, False, True]), v=torch.zeros(3), q=torch.zeros(3),
                            success=bool(i%2)))
                    torch.save(dict(records=records, delta=torch.zeros(4), r_max=15., temperature=5.,
                                    policy_weight_version=0), dest / f'batch{batch:03d}_rank{rank}.pt')
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                result = report(run, 2)
            self.assertEqual(result['status'], 'inconclusive_sample_size')
            self.assertEqual(result['policy_optimizer_steps'], 0)
            self.assertTrue((run / 'critic_readout_probe.pt').is_file())
            self.assertEqual(json.loads((run / 'critic_probe_report.json').read_text())['episodes'], 16)

    def test_split_is_episode_level_and_deterministic(self):
        self.assertEqual(episode_split('123'), episode_split(123))
        self.assertEqual({episode_split(i) for i in range(100)}, {'fit', 'holdout'})

    def test_contrast_fit_learns_shared_value_mapping(self):
        torch.manual_seed(42)
        h = torch.randn(100, 4)
        delta = torch.tensor([.01, -.01, .015, -.015])
        y = 3 * (h @ delta)
        features = dict(vh=h, qh=h, y=y, w=torch.ones(100))
        fitted, curve = fit_contrast(features, torch.zeros(4), 15., 5.)
        self.assertLess(curve[-1]['fit_mse'], curve[0]['fit_mse'] * .1)
        self.assertTrue(torch.isfinite(fitted).all())

    def test_real_actor_collection_does_not_update_any_parameter(self):
        from tests.trainer.test_sapo_actor_integration import actor_and_batch
        from verl.trainer.ppo.sapo import prepare_sapo_batch
        from verl.workers.actor.sapo_precision import install_precision_head, refresh_expected_rows
        from types import SimpleNamespace
        actor, batch = actor_and_batch()
        model = actor.actor_module
        model.output.bias = None
        model.config = SimpleNamespace(tie_word_embeddings=False)
        model.get_output_embeddings = lambda: model.output
        install_precision_head(model)
        actor.sapo.fp32_value_contrast = True
        actor.sapo.critic_probe_only = True
        refresh_expected_rows(model, actor.sapo)
        for i, info in enumerate(batch.non_tensor_batch['info']):
            info['episode_id'] = str(i)
        old = actor.compute_sapo_log_prob(batch)
        batch.batch.update(old)
        prepare_sapo_batch(batch, actor.sapo, 1)
        before = {name: p.clone() for name, p in model.named_parameters()}
        # User-owned temporary directory only, including in tests.
        with tempfile.TemporaryDirectory(dir='/userdata/chenkq/tmp') as tmp:
            actor.sapo.critic_probe_dir = tmp
            result = actor.update_policy(batch)
            saved = torch.load(Path(tmp) / 'batch001_rank0.pt', weights_only=False)
            self.assertEqual(len(saved['records']), 2)
            self.assertEqual(result['actor/grad_norm'], 0)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)
            self.assertIsNone(parameter.grad)
        self.assertFalse(model.output._sapo_capture_features)
        self.assertIsNone(model.output._sapo_features)
        self.assertEqual(len(actor.actor_optimizer.state), 0)


if __name__ == '__main__':
    unittest.main()
