import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.causal_ract import (
    FrozenRewardScale,
    compute_causal_ract_advantage,
    make_branch_plan,
    make_rollout_seed,
)


def test_branch_plan_is_precommitted_reproducible_and_stratified():
    plans = [
        make_branch_plan(
            base_seed=2026,
            global_step=7,
            prompt_index=3,
            tree_id=tree,
            max_turns=40,
        )
        for tree in (0, 1)
    ]
    assert plans == [
        make_branch_plan(
            base_seed=2026,
            global_step=7,
            prompt_index=3,
            tree_id=tree,
            max_turns=40,
        )
        for tree in (0, 1)
    ]
    for plan in plans:
        assert 0 <= plan.target_turn < 40
        assert 0 <= plan.stratum <= 2
        assert 0.0 < plan.propensity <= 1.0 / 3.0
    seeds = {
        make_rollout_seed(
            base_seed=2026,
            global_step=7,
            prompt_index=3,
            tree_id=tree,
            child_id=child,
            turn=10,
        )
        for tree in (0, 1)
        for child in (0, 1)
    }
    assert len(seeds) == 4


def test_frozen_reward_scale_only_changes_after_window():
    tracker = FrozenRewardScale(
        window_steps=2, min_scale=1.0, initial_scale=5.0
    )
    assert tracker.scale == 5.0
    assert not tracker.observe([0.0, 2.0], step=11)
    assert tracker.scale == 5.0
    assert tracker.observe([4.0, 6.0], step=12)
    assert tracker.scale == pytest.approx(np.std([0, 2, 4, 6], ddof=1))
    state = tracker.state_dict()
    restored = FrozenRewardScale(
        window_steps=2, min_scale=1.0, initial_scale=9.0
    )
    restored.load_state_dict(state)
    assert restored.state_dict() == state


def test_hierarchical_loo_uses_disjoint_prefix_and_sibling_credit():
    rewards = torch.zeros(4, 4)
    rewards[:, -1] = torch.tensor([10.0, 6.0, 4.0, 999.0])
    prefix_mask = torch.tensor(
        [
            [1, 1, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
        ]
    )
    cf_mask = torch.tensor(
        [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
    )
    action_mask = (prefix_mask | cf_mask).to(torch.int64)
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": rewards,
            "action_mask": action_mask,
            "ract_prefix_mask": prefix_mask,
            "ract_cf_mask": cf_mask,
            "ract_tree_id": torch.tensor([[0], [0], [1], [1]]),
            "ract_child_id": torch.tensor([[0], [1], [0], [1]]),
            "ract_valid": torch.tensor([[1], [1], [1], [0]], dtype=torch.bool),
            "ract_branch_reached": torch.tensor(
                [[1], [1], [0], [0]], dtype=torch.bool
            ),
        },
        non_tensors={"uid": np.array(["p", "p", "p", "p"], dtype=object)},
    )
    data, metrics, valid_returns = compute_causal_ract_advantage(
        data, reward_scale=2.0, epsilon=0.0
    )
    expected = torch.tensor(
        [
            [2.0, 2.0, 2.0, 2.0],
            [0.0, 0.0, -2.0, -2.0],
            [-2.0, -2.0, -2.0, -2.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert torch.equal(data.batch["advantages"], expected)
    assert torch.equal(data.batch["returns"], expected)
    assert sorted(valid_returns) == [4.0, 6.0, 10.0]
    assert metrics["ract/branch_reached_rate"] == 0.5
    assert metrics["ract/prefix_actor_tokens"] == 6.0
    assert metrics["ract/cf_actor_tokens"] == 4.0


def test_credit_rejects_overlapping_masks():
    mask = torch.ones(4, 1, dtype=torch.int64)
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.zeros(4, 1),
            "action_mask": mask,
            "ract_prefix_mask": mask,
            "ract_cf_mask": mask,
            "ract_tree_id": torch.tensor([[0], [0], [1], [1]]),
            "ract_child_id": torch.tensor([[0], [1], [0], [1]]),
            "ract_valid": torch.ones(4, 1, dtype=torch.bool),
            "ract_branch_reached": torch.ones(4, 1, dtype=torch.bool),
        },
        non_tensors={"uid": np.array(["p"] * 4, dtype=object)},
    )
    with pytest.raises(RuntimeError, match="overlap"):
        compute_causal_ract_advantage(data, reward_scale=1.0)
