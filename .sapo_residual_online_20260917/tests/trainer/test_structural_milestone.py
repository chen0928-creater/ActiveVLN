import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.structural_milestone import (
    apply_structural_milestone_advantage,
)
from verl.workers.actor.dp_actor import (
    DataParallelPPOActor,
    _global_tensor_has_nonzero,
)
from vlnce_server.utils.structural_milestones import (
    build_structural_milestones,
    validate_ordered_milestones,
)


def _info(events, spans, *, branch=0, task_success=False):
    return {
        "episode_id": 17,
        "task_success": bool(task_success),
        "rbs_is_sample": branch == 3,
        "policy_action_token_spans": spans,
        "structural_milestones": {
            "planned_count": 3,
            "events": events,
        },
    }


def _batch(event_rows, *, success_rows=()):
    response_length = 12
    loss_mask = torch.zeros((4, response_length), dtype=torch.int64)
    spans = []
    for row in range(4):
        row_spans = [
            {"turn_index": 0, "start": 0, "end": 2, "tokens": 2},
            {"turn_index": 1, "start": 4, "end": 6, "tokens": 2},
        ]
        spans.append(row_spans)
        loss_mask[row, 0:2] = 1
        loss_mask[row, 4:6] = 1
    infos = [
        _info(
            event_rows[row],
            spans[row],
            branch=row,
            task_success=row in set(success_rows),
        )
        for row in range(4)
    ]
    return DataProto.from_dict(
        tensors={
            "advantages": torch.zeros((4, response_length)),
            "returns": torch.zeros((4, response_length)),
            "loss_mask": loss_mask,
            "replay_prefix_mask": torch.zeros_like(loss_mask),
        },
        non_tensors={
            "uid": np.asarray(["same"] * 4, dtype=object),
            "info": np.asarray(infos, dtype=object),
        },
    )


def _config():
    return {
        "enable": True,
        "gamma": 0.95,
        "lambda": 1.0,
        "min_completers": 2,
        "max_segment_rms": 1.0,
    }


def _lifecycle_config():
    config = _config()
    config["lifecycle_enable"] = True
    config["max_relative_rms"] = 1.0
    return config


def test_planner_uses_turns_and_bounds_long_straight_gaps():
    route = []
    for x in np.arange(0.0, 5.01, 0.25):
        route.append([x, 0.0, 0.0])
    for z in np.arange(0.25, 7.01, 0.25):
        route.append([5.0, 0.0, z])
    milestones = build_structural_milestones(route)
    validate_ordered_milestones(milestones)
    types = [row["type"] for row in milestones]
    assert "turn_completion" in types
    assert types[-2:] == ["goal_entry", "correct_stop"]
    nonterminal_s = [0.0] + [
        row["route_s"]
        for row in milestones
        if row["type"] not in {"goal_entry", "correct_stop"}
    ] + [milestones[-1]["route_s"]]
    assert max(np.diff(nonterminal_s)) <= 4.0 + 1.0e-6


def test_two_completers_create_credit_even_when_task_advantage_is_zero():
    events = [
        [{"milestone_index": 0, "decision_turn": 1, "type": "turn_completion"}],
        [{"milestone_index": 0, "decision_turn": 0, "type": "turn_completion"}],
        [],
        [],
    ]
    batch, metrics, evidence = apply_structural_milestone_advantage(
        _batch(events), _config()
    )
    segment = batch.batch["structural_segment_advantages"]
    assert torch.count_nonzero(segment) > 0
    assert torch.equal(batch.batch["advantages"], batch.batch["returns"])
    assert torch.all(segment[:, 2:4] == 0)
    assert metrics["structural_milestone/comparable_segments"] == 1.0
    assert metrics["structural_milestone/singleton_segments"] == 0.0
    assert evidence[0]["milestones"][0]["trained"] is True
    assert "task_trajectory_advantages" in batch.batch
    assert torch.count_nonzero(
        batch.batch["task_trajectory_advantages"]
    ) == 0


def test_adaptive_acquisition_phase_is_exact_task_grpo_without_projection():
    events = [
        [{"milestone_index": 0, "decision_turn": 1, "type": "turn_completion"}],
        [{"milestone_index": 0, "decision_turn": 0, "type": "turn_completion"}],
        [],
        [],
    ]
    batch = _batch(events)
    original = torch.zeros_like(batch.batch["advantages"])
    original[batch.batch["loss_mask"].bool()] = 0.25
    batch.batch["advantages"] = original.clone()
    batch.batch["returns"] = original.clone()
    phase_report = {
        "phase": "acquire",
        "active": False,
        "controlled": True,
        "evidence_ready": True,
        "refinement_ready": False,
        "reference_group_count": 300,
        "acquisition_share": 0.55,
        "mature_share": 0.20,
        "probability_mature_ge_acquisition": 0.0,
    }
    batch, metrics, evidence = apply_structural_milestone_advantage(
        batch,
        _config(),
        phase_active=False,
        phase_report=phase_report,
    )
    assert torch.equal(batch.batch["advantages"], original)
    assert torch.equal(batch.batch["returns"], original)
    assert torch.count_nonzero(
        batch.batch["structural_segment_advantages"]
    ) == 0
    assert metrics["structural_milestone/effective_lambda"] == 0.0
    assert metrics["structural_milestone/applied_actor_tokens"] == 0.0
    assert metrics["structural_milestone/adaptive_phase_active"] == 0.0
    assert evidence[0]["adaptive_objective_phase"] == "acquire"
    assert evidence[0]["adaptive_objective_active"] is False


def test_adaptive_refine_phase_is_the_original_single_pass_v9_objective():
    events = [
        [{"milestone_index": 0, "decision_turn": 1, "type": "turn_completion"}],
        [{"milestone_index": 0, "decision_turn": 0, "type": "turn_completion"}],
        [],
        [],
    ]
    legacy, legacy_metrics, _ = apply_structural_milestone_advantage(
        _batch(events), _config()
    )
    adaptive, adaptive_metrics, _ = apply_structural_milestone_advantage(
        _batch(events),
        _config(),
        phase_active=True,
        phase_report={"phase": "structural_refine", "active": True},
    )
    assert torch.equal(
        adaptive.batch["advantages"], legacy.batch["advantages"]
    )
    assert torch.equal(
        adaptive.batch["structural_segment_advantages"],
        legacy.batch["structural_segment_advantages"],
    )
    assert adaptive_metrics["structural_milestone/effective_lambda"] == (
        legacy_metrics["structural_milestone/effective_lambda"]
    )
    assert adaptive_metrics["structural_milestone/adaptive_phase_active"] == 1.0


def test_adaptive_energy_scale_continuously_interpolates_v9_credit():
    events = [
        [{"milestone_index": 0, "decision_turn": 1, "type": "turn_completion"}],
        [{"milestone_index": 0, "decision_turn": 0, "type": "turn_completion"}],
        [],
        [],
    ]
    full, _, _ = apply_structural_milestone_advantage(
        _batch(events), _config()
    )
    partial, metrics, _ = apply_structural_milestone_advantage(
        _batch(events),
        _config(),
        phase_active=True,
        phase_scale=0.5,
        phase_report={
            "phase": "structural_refine",
            "active": True,
            "structural_scale": 0.5,
        },
    )
    assert torch.allclose(
        partial.batch["structural_segment_advantages"],
        0.5 * full.batch["structural_segment_advantages"],
    )
    assert metrics["structural_milestone/adaptive_phase_scale"] == 0.5


def test_singleton_milestone_is_diagnostic_only():
    events = [
        [{"milestone_index": 0, "decision_turn": 1, "type": "turn_completion"}],
        [],
        [],
        [],
    ]
    batch, metrics, _ = apply_structural_milestone_advantage(
        _batch(events), _config()
    )
    assert torch.count_nonzero(batch.batch["advantages"]) == 0
    assert metrics["structural_milestone/comparable_segments"] == 0.0
    assert metrics["structural_milestone/singleton_segments"] == 1.0


def test_intentionally_masked_zero_success_row_is_diagnostic_only():
    events = [
        [{"milestone_index": 0, "decision_turn": 1, "type": "turn_completion"}],
        [{"milestone_index": 0, "decision_turn": 0, "type": "turn_completion"}],
        [],
        [],
    ]
    batch = _batch(events)
    batch.batch["loss_mask"][0].zero_()
    batch, metrics, _ = apply_structural_milestone_advantage(batch, _config())
    assert torch.count_nonzero(batch.batch["advantages"][0]) == 0
    assert metrics["structural_milestone/masked_rows"] == 1.0


def test_replay_prefix_can_never_enter_structural_actor_credit():
    events = [
        [{"milestone_index": 0, "decision_turn": 0, "type": "straight_progress"}],
        [{"milestone_index": 0, "decision_turn": 0, "type": "straight_progress"}],
        [],
        [],
    ]
    batch = _batch(events)
    batch.batch["replay_prefix_mask"][0, 0] = 1
    with pytest.raises(RuntimeError, match="replay prefix enters actor loss"):
        apply_structural_milestone_advantage(batch, _config())


def test_live_activevln_action_mask_name_is_supported():
    events = [
        [{"milestone_index": 0, "decision_turn": 1, "type": "straight_progress"}],
        [{"milestone_index": 0, "decision_turn": 0, "type": "straight_progress"}],
        [],
        [],
    ]
    batch = _batch(events)
    batch.batch["action_mask"] = batch.batch.pop("loss_mask")
    batch, metrics, _ = apply_structural_milestone_advantage(batch, _config())
    assert torch.count_nonzero(batch.batch["structural_segment_advantages"]) > 0
    assert metrics["structural_milestone/uses_action_mask"] == 1.0


def test_relative_rms_cap_prevents_structural_credit_from_dominating_task():
    events = [
        [{"milestone_index": 0, "decision_turn": 1, "type": "straight_progress"}],
        [{"milestone_index": 0, "decision_turn": 0, "type": "straight_progress"}],
        [],
        [],
    ]
    batch = _batch(events)
    original = torch.zeros_like(batch.batch["advantages"])
    original[batch.batch["loss_mask"].bool()] = 1.0e-3
    batch.batch["advantages"] = original.clone()
    batch.batch["returns"] = original.clone()
    config = _config()
    config["max_relative_rms"] = 0.5
    batch, metrics, _ = apply_structural_milestone_advantage(batch, config)

    assert torch.equal(
        batch.batch["task_trajectory_advantages"], original
    )
    assert metrics["structural_milestone/relative_rms_scale"] < 1.0
    task_rms = metrics["structural_milestone/task_adv_rms"]
    raw_rms = metrics["structural_milestone/raw_seg_rms"]
    effective = metrics["structural_milestone/effective_lambda"]
    assert raw_rms * effective <= 0.5 * task_rms + 1.0e-8
    assert -1.0 <= metrics["structural_milestone/task_segment_cosine"] <= 1.0


def test_lifecycle_keeps_k1_k2_groups_task_primary():
    events = [
        [
            {
                "milestone_index": 0,
                "decision_turn": 1,
                "env_local_step": 2 + row,
                "type": "turn_completion",
            }
        ]
        for row in range(4)
    ]
    batch, metrics, evidence = apply_structural_milestone_advantage(
        _batch(events, success_rows=(0, 1)), _lifecycle_config()
    )
    assert torch.count_nonzero(
        batch.batch["structural_segment_advantages"]
    ) == 0
    assert metrics["structural_milestone/lifecycle_K2_groups"] == 1.0
    assert metrics["structural_milestone/lifecycle_suppressed_segments"] == 1.0
    assert evidence[0]["lifecycle_phase"] == "acquire"
    assert evidence[0]["milestones"][0]["reason"] == (
        "task_acquisition_priority"
    )


def test_lifecycle_k3_requires_success_discriminative_completion():
    event = lambda row: {
        "milestone_index": 0,
        "decision_turn": 1,
        "env_local_step": 3 + row,
        "type": "turn_completion",
    }
    # Two of three successes and the sole failure complete the milestone:
    # 2/3 <= 1/1, so the segment is not a success-specific capability.
    rows = [[event(row)] if row in {0, 1, 3} else [] for row in range(4)]
    batch, metrics, evidence = apply_structural_milestone_advantage(
        _batch(rows, success_rows=(0, 1, 2)), _lifecycle_config()
    )
    assert torch.count_nonzero(
        batch.batch["structural_segment_advantages"]
    ) == 0
    assert metrics["structural_milestone/nondiscriminative_segments"] == 1.0
    assert evidence[0]["milestones"][0]["reason"] == (
        "not_success_discriminative"
    )


def test_goal_entry_is_diagnostic_and_correct_stop_uses_action_cost():
    events = []
    for row, stop_step in enumerate((4, 6, 8, 10)):
        if row < 3:
            events.append(
                [
                    {
                        "milestone_index": 1,
                        "decision_turn": 0,
                        "env_local_step": 2,
                        "type": "goal_entry",
                    },
                    {
                        "milestone_index": 2,
                        "decision_turn": 1,
                        "env_local_step": stop_step,
                        "type": "correct_stop",
                    },
                ]
            )
        else:
            events.append([])
    batch, metrics, evidence = apply_structural_milestone_advantage(
        _batch(events, success_rows=(0, 1, 2)), _lifecycle_config()
    )
    structural = batch.batch["structural_segment_advantages"]
    assert metrics["structural_milestone/terminal_bridge_segments"] == 3.0
    assert metrics["structural_milestone/comparable_segments"] == 1.0
    assert evidence[0]["milestones"][0]["reason"] == (
        "terminal_bridge_requires_correct_stop"
    )
    trained = evidence[0]["milestones"][1]
    assert trained["type"] == "correct_stop"
    assert trained["credit_mode"] == "physical_action_efficiency"
    assert structural[0, 0] > 0
    assert structural[2, 0] < 0
    assert torch.count_nonzero(structural[3]) == 0


def test_lifecycle_uses_physical_actions_not_equal_decision_turns():
    events = [
        [
            {
                "milestone_index": 0,
                "decision_turn": 1,
                "env_local_step": action_step,
                "type": "turn_completion",
            }
        ]
        for action_step in (2, 4, 6, 8)
    ]
    batch, metrics, _ = apply_structural_milestone_advantage(
        _batch(events, success_rows=(0, 1, 2, 3)), _lifecycle_config()
    )
    structural = batch.batch["structural_segment_advantages"]
    assert metrics["structural_milestone/mean_segment_turns"] == 2.0
    assert metrics["structural_milestone/mean_segment_actions"] == 5.0
    assert structural[0, 0] > structural[1, 0] > 0
    assert structural[3, 0] < structural[2, 0] < 0
    assert torch.equal(
        batch.batch["advantages"],
        batch.batch["task_trajectory_advantages"],
    )


def test_structural_gradient_projects_only_auxiliary_component():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight
    primary = {"weight": torch.tensor([[1.0, 0.0]])}
    parameter.grad = torch.tensor([[-2.0, 0.0]])
    metrics = actor._restore_or_project_structural_gradients(
        primary_gradients=primary,
        mode="project",
        epsilon=1.0e-12,
        min_primary_norm=1.0e-8,
        min_structural_norm=1.0e-8,
        max_structural_norm_ratio=1.0,
        log_per_block=True,
    )
    assert metrics["actor/structural_grad_conflict"] == 1.0
    assert metrics["actor/structural_grad_projection_applied"] == 1.0
    assert metrics["actor/structural_grad_final_primary_dot"] == pytest.approx(1.0)
    assert torch.allclose(parameter.grad, torch.tensor([[1.0, 0.0]]))


def test_structural_gradient_keeps_orthogonal_safe_improvement():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight
    primary = {"weight": torch.tensor([[1.0, 0.0]])}
    parameter.grad = torch.tensor([[0.0, 0.5]])
    metrics = actor._restore_or_project_structural_gradients(
        primary_gradients=primary,
        mode="project",
        epsilon=1.0e-12,
        min_primary_norm=1.0e-8,
        min_structural_norm=1.0e-8,
        max_structural_norm_ratio=1.0,
        log_per_block=False,
    )
    assert metrics["actor/structural_grad_conflict"] == 0.0
    assert metrics["actor/structural_grad_projection_applied"] == 0.0
    assert torch.allclose(parameter.grad, torch.tensor([[1.0, 0.5]]))


def test_structural_only_parameter_cannot_bypass_primary_guard():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=True)
    actor.actor_module.weight.grad = torch.tensor([[0.0, 0.5]])
    actor.actor_module.bias.grad = torch.tensor([3.0])
    actor._restore_or_project_structural_gradients(
        primary_gradients={"weight": torch.tensor([[1.0, 0.0]])},
        mode="project",
        epsilon=1.0e-12,
        min_primary_norm=1.0e-8,
        min_structural_norm=1.0e-8,
        max_structural_norm_ratio=1.0,
        log_per_block=False,
    )
    assert torch.allclose(
        actor.actor_module.weight.grad, torch.tensor([[1.0, 0.5]])
    )
    assert torch.equal(actor.actor_module.bias.grad, torch.zeros(1))


def test_sparse_structural_microbatch_detection_without_distributed():
    assert not _global_tensor_has_nonzero(torch.zeros(2, 5))
    values = torch.zeros(2, 5)
    values[1, 3] = -0.25
    assert _global_tensor_has_nonzero(values)


def test_task_information_is_additive_and_ignores_zero_actor_signal():
    events = [[], [], [], []]
    batch = _batch(events, success_rows=(0, 1))
    mask = batch.batch["loss_mask"].bool()
    batch.batch["advantages"][mask] = 1.0
    batch.batch["advantages"][2:, :][mask[2:, :]] = -1.0
    batch.batch["returns"] = batch.batch["advantages"].clone()
    batch, metrics, _ = apply_structural_milestone_advantage(
        batch, _lifecycle_config()
    )
    weights = batch.batch["structural_task_information_weight"]
    # K=2 has balance one; its four row weights add back to one exactly.
    assert float(weights.sum().item()) == pytest.approx(1.0)
    assert metrics["structural_milestone/effective_task_information"] == (
        pytest.approx(1.0)
    )
    assert metrics["structural_milestone/task_evidence_reliability"] == (
        pytest.approx(0.5)
    )


def test_evidence_adaptive_projection_is_soft_when_task_evidence_is_partial():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight
    primary = {"weight": torch.tensor([[1.0, 0.0]])}
    parameter.grad = torch.tensor([[-1.0, 0.0]])
    metrics = actor._restore_or_project_structural_gradients(
        primary_gradients=primary,
        mode="evidence_adaptive",
        epsilon=1.0e-12,
        min_primary_norm=1.0e-8,
        min_structural_norm=1.0e-8,
        max_structural_norm_ratio=1.0,
        task_evidence_reliability=0.5,
        retention_constraint_active=False,
        independent_structural_norm_limit=1.0,
        log_per_block=False,
    )
    assert metrics["actor/structural_grad_projection_reliability"] == 0.5
    assert metrics["actor/structural_grad_projection_applied"] == 1.0
    assert torch.allclose(parameter.grad, torch.tensor([[0.5, 0.0]]))


def test_evidence_adaptive_keeps_late_structural_gradient_when_task_is_zero():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight
    primary = {"weight": torch.zeros((1, 2))}
    parameter.grad = torch.tensor([[0.0, 0.5]])
    metrics = actor._restore_or_project_structural_gradients(
        primary_gradients=primary,
        mode="evidence_adaptive",
        epsilon=1.0e-12,
        min_primary_norm=1.0e-8,
        min_structural_norm=1.0e-8,
        max_structural_norm_ratio=1.0,
        task_evidence_reliability=0.0,
        retention_constraint_active=False,
        independent_structural_norm_limit=1.0,
        log_per_block=False,
    )
    assert metrics["actor/structural_grad_primary_usable"] == 0.0
    assert metrics["actor/structural_grad_structural_usable"] == 1.0
    assert torch.allclose(parameter.grad, torch.tensor([[0.0, 0.5]]))


def test_retention_violation_restores_strict_projection():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Linear(2, 1, bias=False)
    parameter = actor.actor_module.weight
    primary = {"weight": torch.tensor([[1.0, 0.0]])}
    parameter.grad = torch.tensor([[-1.0, 0.0]])
    metrics = actor._restore_or_project_structural_gradients(
        primary_gradients=primary,
        mode="evidence_adaptive",
        epsilon=1.0e-12,
        min_primary_norm=1.0e-8,
        min_structural_norm=1.0e-8,
        max_structural_norm_ratio=1.0,
        task_evidence_reliability=0.0,
        retention_constraint_active=True,
        independent_structural_norm_limit=1.0,
        log_per_block=False,
    )
    assert metrics["actor/structural_grad_projection_reliability"] == 1.0
    assert torch.allclose(parameter.grad, torch.tensor([[1.0, 0.0]]))
