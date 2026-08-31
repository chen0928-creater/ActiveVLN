import copy

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.risk_set_flow import RiskSetFlowController


def _plan():
    return [
        {
            "milestone_index": 0,
            "type": "turn_completion",
            "route_s": 2.0,
        },
        {
            "milestone_index": 1,
            "type": "goal_entry",
            "route_s": 4.0,
        },
        {
            "milestone_index": 2,
            "type": "correct_stop",
            "route_s": 4.0,
        },
    ]


def _info(
    branch,
    *,
    route_transition,
    entrant,
    success,
    role="moving_reference_uniform",
):
    route_events = []
    if route_transition:
        route_events.append(
            {
                "milestone_index": 0,
                "type": "turn_completion",
                "decision_turn": 0,
            }
        )
    terminal_events = []
    if entrant:
        terminal_events.append(
            {
                "milestone_index": 1,
                "type": "goal_entry",
                "decision_turn": 1,
            }
        )
    if success:
        terminal_events.append(
            {
                "milestone_index": 2,
                "type": "correct_stop",
                "decision_turn": 2,
            }
        )
    return {
        "episode_id": 19,
        "task_success": bool(success),
        "rbs_is_sample": False,
        "initial_normal_length_bin": 1,
        "initial_normal_frontier_role": role,
        "precommitted_fixed_g4": role in {
            "moving_frontier_trial",
            "moving_frontier_marginal",
        },
        "dynamic_resample_rounds": 0,
        "env_local_step": 12 + branch,
        "policy_action_token_spans": [
            {"turn_index": 0, "start": 0, "end": 2},
            {"turn_index": 1, "start": 4, "end": 6},
            {"turn_index": 2, "start": 8, "end": 10},
        ],
        "structural_milestones": {
            "independent_terminal_edges": True,
            "terminal_prefix_goal_entry": False,
            "prefix_completed_count": 0,
            "plan": _plan(),
            "events": route_events,
            "terminal_events": terminal_events,
        },
    }


def _batch(*, role="moving_reference_uniform", uid="group"):
    # Route transition is predictive: both transition-positive branches end
    # successfully, while the two transition-negative branches fail.  One
    # failed branch still reaches the goal to create terminal mixed contrast.
    specs = [
        (True, True, True),
        (True, True, True),
        (False, True, False),
        (False, False, False),
    ]
    mask = torch.zeros((4, 12), dtype=torch.int64)
    mask[:, 0:2] = 1
    mask[:, 4:6] = 1
    mask[:, 8:10] = 1
    infos = [
        _info(
            row,
            route_transition=spec[0],
            entrant=spec[1],
            success=spec[2],
            role=role,
        )
        for row, spec in enumerate(specs)
    ]
    return DataProto.from_dict(
        tensors={
            "advantages": torch.zeros((4, 12)),
            "returns": torch.zeros((4, 12)),
            "loss_mask": mask,
            "replay_prefix_mask": torch.zeros_like(mask),
        },
        non_tensors={
            "uid": np.asarray([uid] * 4, dtype=object),
            "info": np.asarray(infos, dtype=object),
        },
    )


def _config():
    return {
        "enable": True,
        "lambda": 1.0,
        "max_absolute_rms": 1.0,
        "max_relative_rms": 1.0,
    }


def test_current_reference_group_cannot_estimate_its_own_route_credit():
    controller = RiskSetFlowController()
    batch, metrics, evidence, residual = controller.apply(
        _batch(), _config(), step=1
    )
    route = evidence[0]["edges"][0]
    assert route["trained"] is False
    assert route["lagged_downstream_gap"] == 0.0
    # The analytically exact terminal special case is allowed immediately.
    assert evidence[0]["terminal_edge"]["trained"] is True
    assert torch.count_nonzero(batch.batch["risk_set_flow_advantages"]) > 0
    assert metrics["risk_set_flow/temporal_firewall"] == 1.0
    assert residual["temporal_firewall"] is True


def test_next_trial_uses_lagged_reference_gap_but_cannot_update_itself():
    controller = RiskSetFlowController()
    controller.apply(_batch(), _config(), step=1)
    before = copy.deepcopy(controller.state_dict()["stats"])
    batch, metrics, evidence, _ = controller.apply(
        _batch(role="moving_frontier_trial", uid="trial"),
        _config(),
        step=2,
    )
    route = evidence[0]["edges"][0]
    assert route["trained"] is True
    assert route["lagged_downstream_gap"] == pytest.approx(1.0)
    assert route["lagged_reliability"] == pytest.approx(0.5)
    assert metrics["risk_set_flow/reference_updates"] == 0.0
    assert controller.state_dict()["stats"] == before
    assert torch.count_nonzero(batch.batch["risk_set_flow_advantages"][:, 0:2]) > 0


def test_state_roundtrip_preserves_temporal_evidence_exactly():
    source = RiskSetFlowController()
    source.apply(_batch(), _config(), step=1)
    state = source.state_dict()
    restored = RiskSetFlowController()
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    assert restored.residual_report(step=1) == source.residual_report(step=1)


def test_replay_prefix_can_never_enter_flow_actor_loss():
    controller = RiskSetFlowController()
    batch = _batch()
    batch.batch["replay_prefix_mask"][0, 0] = 1
    with pytest.raises(RuntimeError, match="replay prefix enters actor loss"):
        controller.apply(batch, _config(), step=1)


def test_actor_group_must_remain_fixed_four():
    controller = RiskSetFlowController()
    batch = _batch()[:3]
    with pytest.raises(RuntimeError, match="fixed G=4"):
        controller.apply(batch, _config(), step=1)


def test_training_trial_cannot_be_outcome_selected_or_resampled():
    controller = RiskSetFlowController()
    controller.apply(_batch(), _config(), step=1)
    batch = _batch(role="moving_frontier_trial", uid="trial")
    batch.non_tensor_batch["info"][0]["dynamic_resample_rounds"] = 1
    with pytest.raises(RuntimeError, match="selected/replaced after"):
        controller.apply(batch, _config(), step=2)


def test_independent_terminal_channel_is_mandatory():
    controller = RiskSetFlowController()
    batch = _batch()
    batch.non_tensor_batch["info"][0]["structural_milestones"][
        "independent_terminal_edges"
    ] = False
    with pytest.raises(RuntimeError, match="independent_terminal_edges"):
        controller.apply(batch, _config(), step=1)
