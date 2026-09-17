import copy

import numpy as np
import pytest
import torch

from tools.rbs.pac_anchor import PACAnchorMemory
from verl.protocol import DataProto


def _object_array(values):
    output = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        output[index] = value
    return output


def _rollout_batch(
    *,
    overlap_prefix=False,
    successful_episode_bins=(0, 0),
    episode_base=100,
):
    batch_size = 32
    sequence_length = 12
    response_length = 6
    candidate_mask = torch.zeros(batch_size, response_length, dtype=torch.int64)
    successful_rows = 4 * len(successful_episode_bins)
    candidate_mask[:successful_rows, -3:] = 1
    replay_prefix_mask = torch.zeros(
        batch_size, sequence_length, dtype=torch.int64
    )
    if overlap_prefix:
        replay_prefix_mask[0, -1] = 1

    infos = []
    multimodal = []
    for index in range(batch_size):
        group_index = index // 4
        successful = group_index < len(successful_episode_bins)
        length_bin = (
            int(successful_episode_bins[group_index])
            if successful
            else 0
        )
        infos.append(
            {
                "initial_normal_episode_id": episode_base + group_index,
                "initial_normal_group_success_count": 4 if successful else 0,
                "initial_normal_length_bin": length_bin,
                "initial_normal_raw_gt_length": 18,
                "initial_normal_frontier_role": "uniform",
                "initial_normal_scene_id": f"scene_{episode_base}_{group_index}",
                "task_success": successful,
                "state_id": f"state_{index}",
                "actions": ["forward", "stop"] if successful else ["forward"],
                "env_local_step": 5,
            }
        )
        multimodal.append(
            {
                "pixel_values": torch.full((2, 3), float(index)),
                "image_grid_thw": torch.ones(1, 3, dtype=torch.int64),
            }
        )

    return DataProto.from_dict(
        tensors={
            "input_ids": torch.arange(batch_size * sequence_length).reshape(
                batch_size, sequence_length
            ),
            "attention_mask": torch.ones(batch_size, sequence_length),
            "position_ids": torch.arange(sequence_length)
            .reshape(1, 1, sequence_length)
            .repeat(batch_size, 3, 1),
            "responses": torch.arange(batch_size * response_length).reshape(
                batch_size, response_length
            ),
            "old_log_probs": torch.full(
                (batch_size, response_length), -0.25
            ),
            "pac_anchor_candidate_mask": candidate_mask,
            "replay_prefix_mask": replay_prefix_mask,
        },
        non_tensors={
            "info": _object_array(infos),
            "multi_modal_inputs": _object_array(multimodal),
        },
    )


def _memory():
    return PACAnchorMemory(
        seed=2026,
        capacity=10,
        margin_nats=0.02,
        dual_init=0.05,
        dual_lr=0.02,
        dual_max=0.5,
        target_violation=0.005,
        warmup_steps=2,
        max_per_scene=2,
        min_anchor_age_steps=2,
        max_bin_check_gap_steps=5,
    )


def test_pac_anchor_mask_resume_and_rank_symmetric_attachment():
    batch = _rollout_batch()
    memory = _memory()
    added = memory.observe_successes(batch, step=1)
    assert len(added) == 2
    assert len(memory.anchors) == 2
    assert all(
        row["anchor_type"] == "successful_current_policy_route_actions"
        for row in added
    )

    fresh_attachment = memory.attach(
        batch,
        step=1,
        dp_world_size=2,
        local_mini_batch_size=16,
    )
    assert not fresh_attachment["active"]
    assert fresh_attachment["selection_reason"] == "no_mature_anchor"

    attachment = memory.attach(
        batch,
        step=3,
        dp_world_size=2,
        # Mirrors FSDPWorker's normalization of the configured group-level
        # mini-batch: 8 groups * rollout.n=4 / two DP ranks = 16 responses.
        local_mini_batch_size=16,
    )
    assert attachment["active_rows"] == 2
    assert attachment["selected_age_steps"] >= 2
    assert attachment["active_rows_per_rank"] == 1
    active = torch.nonzero(
        batch.batch["pac_anchor_present"].reshape(-1), as_tuple=False
    ).reshape(-1).tolist()
    assert active == [0, 16]
    assert torch.equal(
        batch.batch["pac_anchor_loss_mask"][0],
        torch.tensor([0, 0, 0, 1, 1, 1]),
    )
    assert not torch.any(
        batch.batch["pac_anchor_loss_mask"].to(torch.bool)
        & batch.batch["replay_prefix_mask"][:, -6:].to(torch.bool)
    )
    assert all(
        batch.non_tensor_batch["pac_anchor_multi_modal_inputs"][index]
        is not None
        for index in active
    )

    state = copy.deepcopy(memory.state_dict())
    restored = _memory()
    restored.load_state_dict(state)
    assert restored.evidence_rows() == memory.evidence_rows()
    assert restored.dual_lambda == memory.dual_lambda


def test_pac_anchor_rejects_any_replay_prefix_overlap():
    with pytest.raises(RuntimeError, match="overlaps replay-prefix"):
        _memory().observe_successes(_rollout_batch(overlap_prefix=True), step=1)


def test_pac_anchor_rejects_over_budget_context_without_losing_safe_routes():
    batch = _rollout_batch()
    # Make the first successful episode too expensive while leaving the
    # second episode within the causal-context budget.
    batch.batch["attention_mask"][0:4] = 1
    batch.batch["attention_mask"][4:8, :4] = 0
    memory = PACAnchorMemory(
        seed=2026,
        capacity=4,
        max_context_tokens=10,
        min_anchor_age_steps=1,
    )
    added = memory.observe_successes(batch, step=1)
    assert len(added) == 1
    assert added[0]["episode_id"] == 101
    assert added[0]["context_tokens"] == 8
    assert memory.last_rejected_over_budget == 4
    attachment = memory.attach(
        batch,
        step=2,
        dp_world_size=2,
        local_mini_batch_size=16,
    )
    assert attachment["anchor_context_tokens"] == 8
    assert attachment["rejected_over_budget"] == 4
    assert attachment["total_rejected_over_budget"] == 4


def test_pac_anchor_stratifies_memory_and_never_evicts_bin_floor():
    memory = PACAnchorMemory(
        seed=2026,
        capacity=10,
        max_per_scene=0,
        min_anchor_age_steps=2,
    )
    pairs = [(0, 1), (2, 3), (4, 0), (1, 2), (3, 4)]
    for step, pair in enumerate(pairs, start=1):
        memory.observe_successes(
            _rollout_batch(
                successful_episode_bins=pair,
                episode_base=1000 + 10 * step,
            ),
            step=step,
        )
    assert memory._bin_counts() == [2, 2, 2, 2, 2]

    # Add excess B1 routes. Eviction may replace B1's adaptive entries but
    # cannot consume another bucket's reserved two-anchor floor.
    for step in (6, 7):
        memory.observe_successes(
            _rollout_batch(
                successful_episode_bins=(1, 1),
                episode_base=2000 + 10 * step,
            ),
            step=step,
        )
    assert len(memory.anchors) == 10
    assert all(count >= 2 for count in memory._bin_counts())


def test_pac_anchor_checks_only_mature_routes_and_forces_five_bin_rotation():
    memory = PACAnchorMemory(
        seed=2026,
        capacity=10,
        max_per_scene=0,
        min_anchor_age_steps=2,
        max_bin_check_gap_steps=5,
        prefer_length_bins=(1, 3, 0, 2, 4),
    )
    pairs = [(0, 1), (2, 3), (4, 0), (1, 2), (3, 4)]
    for step, pair in enumerate(pairs, start=1):
        memory.observe_successes(
            _rollout_batch(
                successful_episode_bins=pair,
                episode_base=3000 + 10 * step,
            ),
            step=step,
        )

    selected_bins = []
    for step in range(10, 15):
        selected = memory.select_anchor(step=step)
        assert selected is not None
        assert step - int(selected["created_step"]) >= 2
        selected_bins.append(memory.last_selected_bin)
    assert set(selected_bins) == {0, 1, 2, 3, 4}

    report = memory.observe_actor_metrics(
        step=14,
        actor_metrics={
            "actor/pac_anchor_drift": 0.05,
            "actor/pac_anchor_violation": 0.03,
            "actor/pac_anchor_lambda": 0.04,
            "actor/pac_anchor_loss": 0.0012,
        },
    )
    assert report["total_constraint_forwards"] == 1
    assert report["total_constraint_updates"] == 1
    assert report["total_nonzero_violations"] == 1
