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


def _rollout_batch(*, overlap_prefix=False):
    batch_size = 32
    sequence_length = 12
    response_length = 6
    candidate_mask = torch.zeros(batch_size, response_length, dtype=torch.int64)
    candidate_mask[:8, -3:] = 1
    replay_prefix_mask = torch.zeros(
        batch_size, sequence_length, dtype=torch.int64
    )
    if overlap_prefix:
        replay_prefix_mask[0, -1] = 1

    infos = []
    multimodal = []
    for index in range(batch_size):
        infos.append(
            {
                "initial_normal_episode_id": 100 + index // 4,
                "initial_normal_group_success_count": 4 if index < 8 else 0,
                "initial_normal_length_bin": 0,
                "initial_normal_raw_gt_length": 18,
                "initial_normal_frontier_role": "uniform",
                "initial_normal_scene_id": f"scene_{index // 4}",
                "task_success": index < 8,
                "state_id": f"state_{index}",
                "actions": ["forward", "stop"] if index < 8 else ["forward"],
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
        capacity=4,
        margin_nats=0.02,
        dual_init=0.05,
        dual_lr=0.02,
        dual_max=0.5,
        target_violation=0.005,
        warmup_steps=2,
        max_per_scene=2,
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

    attachment = memory.attach(
        batch,
        step=3,
        dp_world_size=2,
        # Mirrors FSDPWorker's normalization of the configured group-level
        # mini-batch: 8 groups * rollout.n=4 / two DP ranks = 16 responses.
        local_mini_batch_size=16,
    )
    assert attachment["active_rows"] == 2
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
    )
    added = memory.observe_successes(batch, step=1)
    assert len(added) == 1
    assert added[0]["episode_id"] == 101
    assert added[0]["context_tokens"] == 8
    assert memory.last_rejected_over_budget == 4
    attachment = memory.attach(
        batch,
        step=1,
        dp_world_size=2,
        local_mini_batch_size=16,
    )
    assert attachment["anchor_context_tokens"] == 8
    assert attachment["rejected_over_budget"] == 4
    assert attachment["total_rejected_over_budget"] == 4
