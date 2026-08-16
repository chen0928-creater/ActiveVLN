from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.ray_trainer import (
    _attach_frontier_gradient_guard_masks,
    _length_frontier_group_observations,
)
from verl.workers.actor.dp_actor import (
    DataParallelPPOActor,
    _frontier_guard_tensor_keys,
    _resolve_frontier_guard_global_activation,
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


def test_frontier_gradient_masks_partition_roles_and_amr_without_prefix():
    info_rows = []
    for episode_id, role, sample_type, strategy in (
        (10, "uniform", "normal", None),
        (20, "exploration", "recoverable_best", "adaptive_maturation_4new"),
        (30, "frontier", "normal", None),
    ):
        for _ in range(4):
            info_rows.append(
                {
                    "episode_id": episode_id,
                    "initial_normal_episode_id": episode_id,
                    "initial_normal_frontier_role": role,
                    "initial_normal_length_bin": episode_id // 10 - 1,
                    "sample_state_type": sample_type,
                    "recovery_sampling": (
                        None if strategy is None else {"strategy": strategy}
                    ),
                }
            )
    response_mask = torch.tensor([[1, 1, 0]] * 12)
    batch = DataProto.from_dict(
        tensors={
            "responses": torch.ones(12, 3, dtype=torch.int64),
            "response_mask": response_mask,
            "advantages": torch.arange(36, dtype=torch.float32).reshape(12, 3),
            "replay_prefix_mask": torch.zeros_like(response_mask),
        },
        non_tensors={"info": np.array(info_rows, dtype=object)},
    )
    metrics = _attach_frontier_gradient_guard_masks(batch)
    reference = batch.batch["frontier_guard_reference_mask"]
    intervention = batch.batch["frontier_guard_intervention_mask"]
    assert torch.equal(reference[:4], response_mask[:4])
    assert torch.count_nonzero(reference[4:]) == 0
    assert torch.count_nonzero(intervention[:4]) == 0
    assert torch.equal(intervention[4:], response_mask[4:])
    assert torch.equal(
        (reference.bool() | intervention.bool()), response_mask.bool()
    )
    assert metrics["frontier_guard/reference_groups"] == 1.0
    assert metrics["frontier_guard/intervention_groups"] == 2.0
    assert metrics["frontier_guard/frontier_rows"] == 4.0
    assert metrics["frontier_guard/amr_rows"] == 4.0
    assert metrics["frontier_guard/rho"] == pytest.approx(0.25)
    assert metrics["frontier_guard/global_has_intervention"] == 1.0
    assert batch.meta_info["frontier_guard_global_has_intervention"] is True
    assert batch.batch["frontier_guard_loss_coefficient"].sum().item() == pytest.approx(1.0)


def test_frontier_guard_activation_uses_replicated_global_flag():
    # Models a rank whose local shard has no intervention rows.  It must still
    # enter the extra backward when another rank owns intervention tokens.
    assert _resolve_frontier_guard_global_activation(
        enabled_by_step=True,
        meta_info={"frontier_guard_global_has_intervention": True},
    )
    assert not _resolve_frontier_guard_global_activation(
        enabled_by_step=True,
        meta_info={"frontier_guard_global_has_intervention": False},
    )
    assert not _resolve_frontier_guard_global_activation(
        enabled_by_step=False,
        meta_info={},
    )
    with pytest.raises(RuntimeError, match="pre-dispatch global"):
        _resolve_frontier_guard_global_activation(
            enabled_by_step=True,
            meta_info={},
        )


def test_disabled_frontier_guard_does_not_require_retired_actor_fields():
    assert _frontier_guard_tensor_keys(
        enabled=False,
        objective_mode="official",
    ) == []
    assert _frontier_guard_tensor_keys(
        enabled=True,
        objective_mode="official",
    ) == [
        "frontier_guard_reference_mask",
        "frontier_guard_intervention_mask",
    ]
    assert _frontier_guard_tensor_keys(
        enabled=True,
        objective_mode="capability_balanced",
    ) == [
        "frontier_guard_reference_mask",
        "frontier_guard_intervention_mask",
        "frontier_guard_loss_coefficient",
        "frontier_guard_length_bin",
    ]


def test_frontier_guard_global_flag_survives_asymmetric_two_rank_dispatch():
    info_rows = []
    for episode_id, role in ((10, "uniform"), (20, "frontier")):
        for _ in range(4):
            info_rows.append(
                {
                    "episode_id": episode_id,
                    "initial_normal_episode_id": episode_id,
                    "initial_normal_frontier_role": role,
                    "initial_normal_length_bin": episode_id // 10 - 1,
                    "sample_state_type": "normal",
                    "recovery_sampling": None,
                }
            )
    response_mask = torch.tensor([[1, 1, 0]] * 8)
    batch = DataProto.from_dict(
        tensors={
            "responses": torch.ones(8, 3, dtype=torch.int64),
            "response_mask": response_mask,
            "advantages": torch.arange(24, dtype=torch.float32).reshape(8, 3),
            "replay_prefix_mask": torch.zeros_like(response_mask),
        },
        non_tensors={"info": np.array(info_rows, dtype=object)},
    )
    _attach_frontier_gradient_guard_masks(batch)

    # DP_COMPUTE_PROTO dispatches these chunks to separate ranks. Rank zero
    # owns no intervention rows, but both ranks must enter the extra backward.
    rank_shards = batch.chunk(2)
    assert torch.count_nonzero(
        rank_shards[0].batch["frontier_guard_intervention_mask"]
    ) == 0
    assert torch.count_nonzero(
        rank_shards[1].batch["frontier_guard_intervention_mask"]
    ) > 0
    assert all(
        shard.meta_info["frontier_guard_global_has_intervention"] is True
        and _resolve_frontier_guard_global_activation(
            enabled_by_step=True,
            meta_info=shard.meta_info,
        )
        for shard in rank_shards
    )


def test_capability_balanced_coefficients_equalize_bins_and_preserve_rho():
    info_rows = []
    row_lengths = []
    episode_id = 100
    for length_bin in range(5):
        for branch in range(4):
            info_rows.append(
                {
                    "episode_id": episode_id,
                    "initial_normal_episode_id": episode_id,
                    "initial_normal_frontier_role": (
                        f"capability_reference_B{length_bin}"
                    ),
                    "initial_normal_length_bin": length_bin,
                    "sample_state_type": "normal",
                    "recovery_sampling": None,
                }
            )
            row_lengths.append(length_bin + branch + 1)
        episode_id += 1
    for intervention in range(2):
        for branch in range(4):
            info_rows.append(
                {
                    "episode_id": episode_id,
                    "initial_normal_episode_id": episode_id,
                    "initial_normal_frontier_role": (
                        "constrained_acquisition_frontier"
                    ),
                    "initial_normal_length_bin": intervention + 2,
                    "sample_state_type": "normal",
                    "recovery_sampling": None,
                }
            )
            row_lengths.append(branch + 2)
        episode_id += 1
    max_length = max(row_lengths)
    response_mask = torch.zeros(len(row_lengths), max_length)
    for row_index, length in enumerate(row_lengths):
        response_mask[row_index, :length] = 1
    batch = DataProto.from_dict(
        tensors={
            "responses": torch.ones(
                len(row_lengths), max_length, dtype=torch.int64
            ),
            "response_mask": response_mask,
            "advantages": torch.ones_like(response_mask),
            "replay_prefix_mask": torch.zeros_like(response_mask),
        },
        non_tensors={"info": np.array(info_rows, dtype=object)},
    )
    metrics = _attach_frontier_gradient_guard_masks(batch)
    coefficients = batch.batch[
        "frontier_guard_loss_coefficient"
    ].reshape(-1)
    assert metrics["frontier_guard/rho"] == pytest.approx(0.25)
    for length_bin in range(5):
        rows = torch.tensor(
            [
                info["initial_normal_length_bin"] == length_bin
                and info["initial_normal_frontier_role"].startswith(
                    "capability_reference_"
                )
                for info in info_rows
            ]
        )
        assert coefficients[rows].sum().item() == pytest.approx(0.15)
    intervention_rows = torch.tensor(
        [
            info["initial_normal_frontier_role"]
            == "constrained_acquisition_frontier"
            for info in info_rows
        ]
    )
    assert coefficients[intervention_rows].sum().item() == pytest.approx(0.25)


def test_frontier_guard_projects_only_when_total_harms_capability():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight
    # g_cap=[1, 0], g_intervention=[-1.05, 0], g_total=[-0.05, 0].
    # A 4.8% intervention correction is trusted and lands on the boundary.
    parameter.grad = torch.tensor([[-1.05, 0.0]])
    metrics = actor._restore_or_project_frontier_gradients(
        total_gradients={"weight": torch.tensor([[-0.05, 0.0]])},
        mode="project",
        global_step=21,
        apply_after_step=21,
        epsilon=1.0e-12,
        min_reference_norm=1.0e-8,
        min_intervention_norm=1.0e-8,
        max_correction_ratio=0.1,
        log_per_block=True,
    )
    assert metrics["actor/frontier_guard_grad_cosine"] == pytest.approx(-1.0)
    assert metrics["actor/frontier_guard_grad_actual_harm"] == 1.0
    assert metrics["actor/frontier_guard_grad_projection_applied"] == 1.0
    assert metrics[
        "actor/frontier_guard_grad_post_capability_margin"
    ] == pytest.approx(0.0, abs=1.0e-6)
    assert parameter.grad[0, 0].item() == pytest.approx(0.0, abs=1.0e-6)


def test_frontier_guard_falls_back_when_required_repair_is_too_large():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight
    # g_cap=[1, 0], g_intervention=[-2, 0], g_total=[-1, 0].
    parameter.grad = torch.tensor([[-2.0, 0.0]])
    metrics = actor._restore_or_project_frontier_gradients(
        total_gradients={"weight": torch.tensor([[-1.0, 0.0]])},
        mode="project",
        global_step=21,
        apply_after_step=21,
        epsilon=1.0e-12,
        min_reference_norm=1.0e-8,
        min_intervention_norm=1.0e-8,
        max_correction_ratio=0.1,
        log_per_block=False,
    )
    assert metrics["actor/frontier_guard_grad_actual_harm"] == 1.0
    assert metrics["actor/frontier_guard_grad_projection_applied"] == 0.0
    assert metrics["actor/frontier_guard_grad_reference_fallback"] == 1.0
    assert torch.equal(parameter.grad, torch.tensor([[1.0, 0.0]]))
