import copy

import numpy as np
import pytest
import torch

from tools.rbs.pac_anchor import PACAnchorMemory
from tools.rbs.route_bottleneck import (
    ROUTE_BOTTLENECK_SCHEMA_VERSION,
    RouteBottleneckMemory,
)
from verl import DataProto
from verl.workers.actor.dp_actor import (
    DataParallelPPOActor,
    _closed_loop_effective_margin,
)


def _objects(values):
    output = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        output[index] = value
    return output


def _batch():
    batch_size = 32
    response_length = 8
    sequence_length = 12
    candidate_mask = torch.zeros(batch_size, response_length, dtype=torch.int64)
    candidate_mask[:, 0:2] = 1
    candidate_mask[:, 3:5] = 1
    candidate_mask[:, 6:8] = 1
    infos = []
    multimodal = []
    for row in range(batch_size):
        group = row // 4
        success = group == 0 and row % 4 == 0
        if group == 0:
            trace = (
                ["forward", "turn left", "stop"]
                if success
                else ["forward", "turn right", "forward"]
            )
            success_count = 1
        else:
            trace = ["forward", "forward", "forward"]
            success_count = 0
        infos.append(
            {
                "initial_normal_episode_id": 100 + group,
                "initial_normal_group_success_count": success_count,
                "initial_normal_group_oracle_success_count": success_count,
                "initial_normal_length_bin": group % 5,
                "initial_normal_raw_gt_length": 50,
                "initial_normal_frontier_role": "uniform",
                "initial_normal_scene_id": f"scene_{group}",
                "task_success": success,
                "initial_normal_branch_oracle_success": success,
                "state_id": f"state_{group}",
                "actions": trace,
                "env_local_step": 3,
                "gen_traj": [
                    {
                        "response": value,
                        "physical_state_signature": {
                            "state_key": f"group_{group}_turn_{turn_index}",
                            "rgb_sha256": f"rgb_{group}_{turn_index}",
                            "model_observation_sha256": (
                                f"model_{group}_{turn_index}"
                            ),
                        },
                    }
                    for turn_index, value in enumerate(trace)
                ],
            }
        )
        multimodal.append(
            {
                "pixel_values": torch.ones(1, 2),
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
            "old_log_probs": torch.tensor(
                [[-0.2, -0.2, 0.0, -0.7, -0.7, 0.0, -0.4, -0.4]]
            ).repeat(batch_size, 1),
            "pac_anchor_candidate_mask": candidate_mask,
            "replay_prefix_mask": torch.zeros(batch_size, sequence_length),
        },
        non_tensors={
            "info": _objects(infos),
            "multi_modal_inputs": _objects(multimodal),
        },
    )


def _memory():
    return RouteBottleneckMemory(
        seed=2026,
        capacity=10,
        margin_nats=0.02,
        min_anchor_age_steps=1,
        max_per_scene=2,
        critical_chunks_per_route=2,
        sentinel_period_steps=3,
        retention_cooldown_steps=2,
    )


def test_counterfactual_chunk_mining_attachment_and_resume():
    batch = _batch()
    memory = _memory()
    added = memory.observe_successes(batch, step=1)
    assert len(added) == 1
    anchor = next(iter(memory.anchors.values()))
    assert [row["turn_index"] for row in anchor["critical_chunks"]] == [1]
    assert anchor["critical_chunks"][0]["reason"] == (
        "exact_prefix_route_success_failure_divergence"
    )
    assert anchor["critical_chunks"][0]["sibling_votes"] == 3
    assert anchor["metadata"]["gradient_eligible"] is False

    memory.observe_retention_groups(
        step=2,
        groups=[
            {
                "episode_id": 100,
                "frontier_role": "moving_retention",
                "success_count": 0,
                "oracle_success_count": 0,
            }
        ],
    )
    # Aggregate K changes without reaching the exact saved decision are not
    # allowed to create a model-sized retention gradient.
    assert anchor["metadata"]["memory_tier"] == "unreachable"
    assert anchor["metadata"]["gradient_eligible"] is False

    signature = anchor["critical_chunks"][0]["signature_sha256"]
    memory.observe_retention_groups(
        step=3,
        groups=[
            {
                "episode_id": 100,
                "frontier_role": "moving_retention",
                "success_count": 0,
                "oracle_success_count": 0,
                "closed_loop_branches": [
                    {
                        "oracle_success": False,
                        "trace": [
                            {
                                "signature_sha256": signature,
                                "action_chunk": "turn right",
                            }
                        ],
                    }
                    for _ in range(4)
                ],
            }
        ],
    )
    assert anchor["metadata"]["memory_tier"] == "regression"
    assert anchor["metadata"]["gradient_eligible"] is True

    report = memory.attach(
        batch,
        step=4,
        dp_world_size=2,
        local_mini_batch_size=16,
    )
    assert report["active_rows"] == 2
    active = torch.nonzero(
        batch.batch["pac_anchor_present"].reshape(-1), as_tuple=False
    ).reshape(-1)
    assert active.tolist() == [0, 16]
    assert torch.equal(
        batch.batch["pac_anchor_chunk_ids"][0],
        torch.tensor([-1, -1, -1, 0, 0, -1, -1, -1]),
    )

    state = copy.deepcopy(memory.state_dict())
    assert state["schema_version"] == ROUTE_BOTTLENECK_SCHEMA_VERSION
    restored = _memory()
    restored.load_state_dict(state)
    assert restored.evidence_rows() == memory.evidence_rows()


def test_legacy_pac_state_migrates_and_closed_loop_request_is_checkpointed():
    batch = _batch()
    legacy = PACAnchorMemory(
        seed=2026,
        capacity=10,
        margin_nats=0.02,
        min_anchor_age_steps=1,
        max_per_scene=2,
    )
    legacy.observe_successes(batch, step=1)
    memory = _memory()
    memory.load_state_dict(copy.deepcopy(legacy.state_dict()))
    assert all(
        anchor["metadata"]["memory_tier"] == "frozen_core"
        and not anchor["metadata"]["gradient_eligible"]
        and not torch.any(anchor["critical_chunk_ids"] >= 0)
        for anchor in memory.anchors.values()
    )
    request = memory.next_retention_request(step=4)
    assert request is not None
    assert request["episode_id"] == 100
    assert memory.next_retention_request(step=5) is None

    outcomes = memory.observe_retention_groups(
        step=6,
        groups=[
            {
                "episode_id": 100,
                "frontier_role": "moving_retention",
                "success_count": 1,
                "oracle_success_count": 3,
            }
        ],
    )
    assert outcomes[0]["closed_loop_risk"] == pytest.approx(0.0)
    assert outcomes[0]["calibrated_comparison"] is False
    anchor = next(iter(memory.anchors.values()))
    assert anchor["closed_loop"]["risk_ema"] == pytest.approx(0.0)

    selected = memory.select_anchor(step=7)
    assert selected is None
    assert memory.last_selection_reason == "no_strict_causal_gradient_anchor"
    memory.observe_actor_metrics(
        step=7,
        actor_metrics={
            "actor/pac_anchor_drift": -0.04,
            "actor/pac_anchor_violation": 0.0,
            "actor/pac_anchor_lambda": 0.04,
            "actor/pac_anchor_loss": 0.0,
            "actor/pac_route_closed_loop_risk": 0.75,
        },
    )
    memory.select_anchor(step=8)
    assert memory.last_selection_reason == "no_strict_causal_gradient_anchor"

    # A later sentinel reopens the exact same capability constraint.
    memory.observe_retention_groups(
        step=9,
        groups=[
            {
                "episode_id": 100,
                "frontier_role": "moving_retention",
                "success_count": 1,
                "oracle_success_count": 0,
            }
        ],
    )
    assert anchor["closed_loop"]["last_regression_risk"] == pytest.approx(0.75)
    selected = memory.select_anchor(step=10)
    assert selected is None


def test_new_anchor_evicted_by_capacity_remains_an_audit_row():
    batch = _batch()
    memory = RouteBottleneckMemory(
        seed=2026,
        capacity=1,
        margin_nats=0.02,
        min_anchor_age_steps=1,
        max_per_scene=2,
        critical_chunks_per_route=2,
        sentinel_period_steps=3,
        retention_cooldown_steps=2,
    )
    first = memory.observe_successes(batch, step=1)
    assert first[0]["retained"] is True
    original_id = first[0]["anchor_id"]

    # With capacity one and identical priority, parent PAC eviction keeps the
    # older anchor and returns the new-but-immediately-evicted ID for audit.
    for row in range(4):
        info = batch.non_tensor_batch["info"][row]
        info["initial_normal_episode_id"] = 999
        info["initial_normal_scene_id"] = "new_scene"
        info["state_id"] = "new_state"
    second = memory.observe_successes(batch, step=2)
    assert len(second) == 1
    assert second[0]["retained"] is False
    assert second[0]["critical_chunk_count"] == 0
    assert list(memory.anchors) == [original_id]


def test_route_gradient_projection_and_large_repair_fallback():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight

    # The acquisition update would increase route loss: dot=-1.  The exact
    # projection plus lambda leaves a positive first-order retention margin.
    parameter.grad = torch.tensor([[-1.0, 0.0]])
    metrics = actor._restore_or_project_route_gradients(
        main_gradients={"weight": torch.tensor([[1.0, 0.0]])},
        dual_lambda=0.1,
        mode="project",
        global_step=351,
        apply_after_step=351,
        epsilon=1.0e-12,
        min_retention_norm=1.0e-8,
        max_correction_ratio=2.0,
        max_dual_update_ratio=1.0,
        log_per_block=True,
    )
    assert metrics["actor/pac_route_grad_cosine"] == pytest.approx(-1.0)
    assert metrics["actor/pac_route_grad_projection_applied"] == 1.0
    assert metrics["actor/pac_route_grad_post_margin"] > 0.0
    assert parameter.grad[0, 0].item() == pytest.approx(-0.1)

    # An untrusted correction drops acquisition for this mini-step and keeps
    # only the bounded retention direction.
    parameter.grad = torch.tensor([[-0.1, 0.0]])
    metrics = actor._restore_or_project_route_gradients(
        main_gradients={"weight": torch.tensor([[1.0, 0.0]])},
        dual_lambda=0.2,
        mode="project",
        global_step=351,
        apply_after_step=351,
        epsilon=1.0e-12,
        min_retention_norm=1.0e-8,
        max_correction_ratio=0.5,
        max_dual_update_ratio=1.0,
        log_per_block=False,
    )
    assert metrics["actor/pac_route_grad_reference_fallback"] == 1.0
    assert parameter.grad[0, 0].item() == pytest.approx(-0.02)

    # Active repair is bounded independently of the exact no-regression
    # projection. Here lambda=1 would be a full main-gradient norm, but the
    # configured trust budget permits only ten percent.
    parameter.grad = torch.tensor([[-1.0, 0.0]])
    metrics = actor._restore_or_project_route_gradients(
        main_gradients={"weight": torch.tensor([[1.0, 0.0]])},
        dual_lambda=1.0,
        mode="project",
        global_step=351,
        apply_after_step=351,
        epsilon=1.0e-12,
        min_retention_norm=1.0e-8,
        max_correction_ratio=2.0,
        max_dual_update_ratio=0.10,
        log_per_block=False,
    )
    assert metrics["actor/pac_route_grad_dual_update_ratio"] == pytest.approx(0.10)
    assert parameter.grad[0, 0].item() == pytest.approx(-0.10)


def test_closed_loop_risk_turns_healthy_teacher_forcing_into_a_constraint():
    margin = torch.tensor(0.02)
    max_gain = 0.10
    assert _closed_loop_effective_margin(
        margin=margin,
        risk=torch.tensor(0.0),
        max_gain_nats=max_gain,
    ).item() == pytest.approx(0.02)
    effective = _closed_loop_effective_margin(
        margin=margin,
        risk=torch.tensor(0.5),
        max_gain_nats=max_gain,
    )
    assert effective.item() == pytest.approx(-0.04)
    # The real smoke route improved 0.03455 nat under teacher forcing but
    # failed 2/4 closed-loop trials. It must now yield a positive violation.
    violation = torch.relu(torch.tensor(-0.034552) - effective)
    assert violation.item() == pytest.approx(0.005448, abs=1.0e-6)
