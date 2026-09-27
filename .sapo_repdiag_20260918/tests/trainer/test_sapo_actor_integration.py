"""Run the actual SAPO actor against this repository's DataProto on CPU."""
import math
import os
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.sapo import prepare_sapo_batch
from verl.workers.actor.sapo_actor import SAPOActor, iter_trajectory_batches


class ToyCausalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 4)
        self.output = torch.nn.Linear(4, 8)

    def forward(self, input_ids, attention_mask, position_ids, use_cache, **mm):
        assert mm['pixel_values'].shape[0] == input_ids.shape[0]
        hidden = (self.embedding(input_ids) * attention_mask[..., None]).cumsum(1)
        return SimpleNamespace(logits=self.output(hidden))


def actor_and_batch():
    torch.manual_seed(17)
    actor = SAPOActor.__new__(SAPOActor)
    actor.actor_module = ToyCausalModel()
    actor.actor_optimizer = torch.optim.AdamW(actor.actor_module.parameters(), lr=1e-3)
    actor.device_name = 'cpu'
    actor.sapo = OmegaConf.create(dict(
        value_positive_token_id=6, value_negative_token_id=7, value_temperature=20.,
        r_max=15., gamma=.99, lambda_base=.95, lambda_min=.8, lambda_max=.98,
        tau_rel=.5, warmup_steps=1, ramp_steps=1, normalization_eps=1e-8,
        advantage_mode='reliability_adaptive', logit_chunk_size=2,
        value_clip_range=.2, q_clip_range=.2, value_loss_coef=.5, q_loss_coef=.5))
    actor.config = OmegaConf.create(dict(ppo_mini_batch_size=2, ppo_micro_batch_size_per_gpu=1,
        ppo_epochs=1, shuffle=True, clip_ratio=.2, clip_ratio_low=.2, clip_ratio_high=.2,
        use_kl_loss=True, kl_loss_coef=0., kl_loss_type='low_var_kl', entropy_coeff=0., grad_clip=1.))
    ids = torch.tensor([[0, 1, 2, 3, 1, 4, 0, 0], [0, 2, 1, 3, 2, 4, 0, 0]])
    mask = torch.tensor([[0, 1, 1, 1, 1, 1, 0, 0]]).repeat(2, 1)
    infos = np.array([{'sapo_trajectory_id': str(i), 'sapo_turns':
        [{'termination_type': 'ongoing'}, {'termination_type': 'success' if i else 'stop_failure'}]}
        for i in range(2)], dtype=object)
    mm = np.array([{'pixel_values': torch.ones(1, 3)} for _ in range(2)], dtype=object)
    batch = DataProto.from_dict(tensors={
        'input_ids': ids, 'attention_mask': mask, 'position_ids': torch.arange(8)[None].repeat(2, 1),
        'responses': ids[:, 2:], 'response_mask': torch.tensor([[0, 1, 0, 1, 0, 0]]).repeat(2, 1),
        'sapo_action_start': torch.tensor([[3, 5]]).repeat(2, 1),
        'sapo_action_end': torch.tensor([[4, 6]]).repeat(2, 1),
        'sapo_turn_mask': torch.ones(2, 2, dtype=torch.bool),
        'sapo_dones': torch.tensor([[False, True]]).repeat(2, 1),
        'sapo_rewards': torch.tensor([[0., 0.], [0., 7.]]),
        'sapo_env_actions': torch.ones(2, 2, dtype=torch.long),
        'token_level_rewards': torch.tensor([[0., 0., 0., 0., 0., 0.], [0., 0., 0., 7., 0., 0.]]),
        'task_success': torch.tensor([[False], [True]]),
    }, non_tensors={'info': infos, 'multi_modal_inputs': mm},
        meta_info={'micro_batch_size': 1, 'temperature': 1.2})
    return actor, batch


class TestActorIntegration(unittest.TestCase):
    def test_actual_dataproto_slicing_preserves_rows_and_metadata(self):
        _, batch = actor_and_batch()
        chunks = list(iter_trajectory_batches(batch, 1))
        self.assertEqual(len(chunks), 2)
        self.assertIsInstance(chunks[0], DataProto)
        self.assertEqual(chunks[1].non_tensor_batch['info'][0]['sapo_trajectory_id'], '1')
        self.assertEqual(chunks[1].meta_info, batch.meta_info)
        self.assertEqual(len(list(iter_trajectory_batches(batch, 3))), 1)
        with self.assertRaises(ValueError): list(iter_trajectory_batches(batch, 0))

    def test_real_forward_targets_joint_update_and_reference(self):
        actor, batch = actor_and_batch()
        old = actor.compute_sapo_log_prob(batch)
        for value in old.values():
            self.assertFalse(value.requires_grad)
            self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(old['old_log_probs'].shape, (2, 6))
        self.assertEqual(old['sapo_old_v'].shape, (2, 2))
        batch.batch.update(old)
        ref, _ = actor.compute_log_prob(batch)
        batch.batch['ref_log_prob'] = ref
        frozen_v = old['sapo_old_v'].clone()
        metrics, evidence = prepare_sapo_batch(batch, actor.sapo, 2)
        self.assertEqual(len(evidence), 4)
        before = actor.actor_module.output.weight.detach().clone()
        update = actor.update_policy(batch)
        self.assertTrue(all(math.isfinite(v) for v in update.values()))
        self.assertGreater(update['actor/grad_norm'], 0)
        self.assertFalse(torch.equal(before, actor.actor_module.output.weight))
        self.assertFalse(torch.equal(before[6:], actor.actor_module.output.weight[6:]))
        torch.testing.assert_close(batch.batch['sapo_old_v'], frozen_v)
        self.assertAlmostEqual(update['sapo/ratio_mean'], 1., places=5)
        self.assertGreater(update['sapo/value_loss'], 0)
        self.assertGreater(update['sapo/q_loss'], 0)

    def test_frozen_reference_keeps_original_layout(self):
        actor, batch = actor_and_batch()
        actor.actor_optimizer = None
        actor.sapo.fp32_value_contrast = True
        # Reference policy does not require an installed precision head; its
        # values are unused and only masked action log probabilities are returned.
        logp, _ = actor.compute_log_prob(batch)
        self.assertTrue(torch.isfinite(logp).all())

    def test_precision_path_full_actor_update(self):
        from verl.workers.actor.sapo_precision import install_precision_head
        actor, batch = actor_and_batch()
        actor.actor_module.output.bias = None
        actor.actor_module.config = SimpleNamespace(tie_word_embeddings=False)
        actor.actor_module.get_output_embeddings = lambda: actor.actor_module.output
        install_precision_head(actor.actor_module)
        actor.sapo.fp32_value_contrast = True
        old = actor.compute_sapo_log_prob(batch)
        batch.batch.update(old)
        batch.batch['ref_log_prob'] = old['old_log_probs'].clone()
        prepare_sapo_batch(batch, actor.sapo, 2)
        before = actor.actor_module.output.weight.detach().clone()
        values = actor.update_policy(batch)
        self.assertTrue(all(math.isfinite(v) for v in values.values()))
        self.assertGreater(float((actor.actor_module.output.weight[6:] - before[6:]).abs().max()), 0.)
        self.assertIsNone(actor.actor_module.output._sapo_readout_context)
        self.assertIsNone(actor.actor_module.output._sapo_readout)

    @unittest.skipUnless(os.environ.get('SAPO_GPU_TEST') == '1', 'Explicit GPU smoke only')
    def test_cpu_driver_batch_to_gpu_actor(self):
        actor, batch = actor_and_batch()
        actor.device_name = 'cuda'
        actor.actor_module.to('cuda')
        old = actor.compute_sapo_log_prob(batch.to('cuda'))
        batch.batch.update(old)
        batch.batch['ref_log_prob'] = old['old_log_probs'].clone()
        batch.to('cpu')
        prepare_sapo_batch(batch, actor.sapo, 2)
        before = actor.actor_module.output.weight.detach().clone()
        update = actor.update_policy(batch)
        self.assertTrue(all(math.isfinite(v) for v in update.values()))
        self.assertGreater(update['actor/grad_norm'], 0)
        self.assertFalse(torch.equal(before, actor.actor_module.output.weight))


if __name__ == '__main__': unittest.main()
