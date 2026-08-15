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
from verl.workers.actor.dp_actor import DataParallelPPOActor


def test_branch_plan_is_precommitted_reproducible_and_stratified():
    plans = [
        make_branch_plan(
            base_seed=2026,
            global_step=7,
            prompt_index=3,
            tree_id=tree,
            max_turns=40,
            reachable_turns=6,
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
            reachable_turns=6,
        )
        for tree in (0, 1)
    ]
    for plan in plans:
        assert 0 <= plan.target_turn < 6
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
        for tree, child in ((0, 0), (1, 0), (2, 0), (2, 1))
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
    rewards[:, -1] = torch.tensor([10.0, 6.0, 4.0, 0.0])
    prefix_mask = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [0, 0, 0, 0],
        ]
    )
    cf_mask = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
        ]
    )
    action_mask = (prefix_mask | cf_mask).to(torch.int64)
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": rewards,
            "action_mask": action_mask,
            "ract_prefix_mask": prefix_mask,
            "ract_cf_mask": cf_mask,
            "ract_tree_id": torch.tensor([[0], [1], [2], [2]]),
            "ract_child_id": torch.tensor([[0], [0], [0], [1]]),
            "ract_valid": torch.ones(4, 1, dtype=torch.bool),
            "ract_branch_reached": torch.tensor([[0], [0], [1], [1]], dtype=torch.bool),
        },
        non_tensors={"uid": np.array(["p", "p", "p", "p"], dtype=object)},
    )
    data, metrics, valid_returns = compute_causal_ract_advantage(
        data, reward_scale=2.0, epsilon=0.0
    )
    expected = torch.tensor(
        [
            [3.0, 3.0, 3.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
            [-3.0, -3.0, 2.0, 2.0],
            [0.0, 0.0, -2.0, -2.0],
        ]
    )
    assert torch.equal(data.batch["advantages"], expected)
    assert torch.equal(data.batch["returns"], expected)
    assert sorted(valid_returns) == [0.0, 4.0, 6.0, 10.0]
    assert metrics["ract/branch_reached_rate"] == 1.0
    assert metrics["ract/prefix_actor_tokens"] == 10.0
    assert metrics["ract/cf_actor_tokens"] == 4.0


def test_four_independent_retry_roots_use_standard_loo():
    rewards = torch.zeros(4, 2)
    rewards[:, -1] = torch.tensor([8.0, 4.0, 0.0, 0.0])
    mask = torch.ones(4, 2, dtype=torch.int64)
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": rewards,
            "action_mask": mask,
            "ract_prefix_mask": mask,
            "ract_cf_mask": torch.zeros_like(mask),
            "ract_tree_id": torch.arange(4).reshape(4, 1),
            "ract_child_id": torch.zeros(4, 1, dtype=torch.int64),
            "ract_valid": torch.ones(4, 1, dtype=torch.bool),
            "ract_branch_reached": torch.zeros(4, 1, dtype=torch.bool),
        },
        non_tensors={"uid": np.array(["p"] * 4, dtype=object)},
    )
    data, metrics, valid_returns = compute_causal_ract_advantage(
        data, reward_scale=2.0, epsilon=0.0
    )
    expected_per_row = torch.tensor([10.0 / 3.0, 2.0 / 3.0, -2.0, -2.0])
    assert torch.allclose(
        data.batch["advantages"], expected_per_row[:, None].expand(-1, 2)
    )
    assert sorted(valid_returns) == [0.0, 0.0, 4.0, 8.0]
    assert metrics["ract/cf_actor_tokens"] == 0.0


def test_credit_rejects_overlapping_masks():
    mask = torch.ones(4, 1, dtype=torch.int64)
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.zeros(4, 1),
            "action_mask": mask,
            "ract_prefix_mask": mask,
            "ract_cf_mask": mask,
            "ract_tree_id": torch.tensor([[0], [1], [2], [2]]),
            "ract_child_id": torch.tensor([[0], [0], [0], [1]]),
            "ract_valid": torch.ones(4, 1, dtype=torch.bool),
            "ract_branch_reached": torch.ones(4, 1, dtype=torch.bool),
        },
        non_tensors={"uid": np.array(["p"] * 4, dtype=object)},
    )
    with pytest.raises(RuntimeError, match="overlap"):
        compute_causal_ract_advantage(data, reward_scale=1.0)


def test_asymmetric_gradient_repair_projects_only_on_conflict():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight
    # g_total=[0, 0], g_cf=[-1, 0] implies g_prefix=[1, 0] and
    # an exact negative cosine.  Projection removes the conflicting prefix,
    # leaving the trusted CF direction.
    parameter.grad = torch.tensor([[-1.0, 0.0]])
    metrics = actor._restore_or_project_ract_gradients(
        total_gradients={"weight": torch.zeros_like(parameter.grad)},
        mode="project",
        global_step=6,
        apply_after_step=5,
        epsilon=1.0e-12,
        min_cf_norm=1.0e-8,
        max_correction_ratio=1.0,
        log_per_block=True,
    )
    assert metrics["actor/ract_grad_cosine"] == pytest.approx(-1.0)
    assert metrics["actor/ract_grad_projection_applied"] == 1.0
    assert metrics["actor/ract_grad_projected_prefix_cf_dot"] == pytest.approx(0.0)
    assert torch.equal(parameter.grad, torch.tensor([[-1.0, 0.0]]))
