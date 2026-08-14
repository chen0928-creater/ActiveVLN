from types import SimpleNamespace

import torch

from verl.trainer.ppo.ray_trainer import (
    _length_frontier_group_observations,
)


def test_successful_positive_advantage_signal_and_k0_retry_isolation():
    rollout_n = 4
    episode_ids = list(range(100, 108))
    initial_success_counts = [0, 1, 2, 3, 4, 1, 2, 3]
    info_rows = []
    advantages = []
    dynamic_resample_rounds = []
    for episode_id, success_count in zip(
        episode_ids, initial_success_counts
    ):
        for branch in range(rollout_n):
            # K=0 deliberately presents successful retry tensors. They must
            # never become normal-initial expansion signal.
            final_success = (
                True if success_count == 0 else branch < success_count
            )
            initial_success = branch < success_count
            info_rows.append(
                {
                    "initial_normal_episode_id": episode_id,
                    "initial_normal_group_success_count": success_count,
                    "initial_normal_group_oracle_success_count": success_count,
                    "initial_normal_branch_task_success": initial_success,
                    "initial_normal_branch_oracle_success": initial_success,
                    "initial_normal_length_bin": episode_id % 5,
                    "initial_normal_frontier_role": "uniform",
                    "task_success": final_success,
                    "env_local_step": 3,
                    "replay_history_actions": [],
                }
            )
            advantage = 2.0 if final_success else -1.0
            advantages.append([advantage, advantage])
            dynamic_resample_rounds.append(
                1 if success_count == 0 else 0
            )

    batch = SimpleNamespace(
        batch={
            "response_mask": torch.ones(32, 2),
            "advantages": torch.tensor(advantages),
            "token_level_rewards": torch.zeros(32, 2),
            "dynamic_resample_rounds": torch.tensor(
                dynamic_resample_rounds
            ),
            "total_sampled_policy_tokens": torch.full((32,), 5),
            "discarded_simulator_actions": torch.full((32,), 2),
        },
        non_tensor_batch={"info": info_rows},
    )
    observations = _length_frontier_group_observations(
        batch=batch,
        expected_episode_ids=episode_ids,
        rollout_n=rollout_n,
    )
    assert [row["success_count"] for row in observations] == (
        initial_success_counts
    )
    assert observations[0]["actor_tokens"] == 0.0
    assert observations[0]["e_expand"] == 0.0
    assert observations[0]["e_expand_numerator"] == 0.0
    assert observations[4]["e_expand"] == 0.0
    assert observations[4]["e_expand_numerator"] == 0.0
    assert [observations[index]["e_expand"] for index in (1, 2, 3)] == [
        1.0,
        2.0,
        3.0,
    ]
