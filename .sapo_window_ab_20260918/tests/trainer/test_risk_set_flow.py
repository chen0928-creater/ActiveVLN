import copy

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.risk_set_flow import RiskSetFlowController, _group_balance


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


def _batch(
    *,
    role="moving_reference_uniform",
    uid="group",
    trajectory_advantages=(1.0, 0.5, -1.0, -0.5),
):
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
    advantages = torch.zeros((4, 12))
    for row, value in enumerate(trajectory_advantages):
        advantages[row][mask[row].bool()] = float(value)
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
            "advantages": advantages,
            "returns": advantages.clone(),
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


def test_current_group_estimates_route_credit_only_from_sibling_advantage():
    controller = RiskSetFlowController()
    batch, metrics, evidence, residual = controller.apply(
        _batch(), _config(), step=1
    )
    route = evidence[0]["edges"][0]
    assert route["trained"] is True
    assert route["group_positive_task_advantage"] == pytest.approx(0.75)
    assert route["group_negative_task_advantage"] == pytest.approx(-0.75)
    assert route["group_beta"] == pytest.approx(1.5)
    assert route["group_balance"] == pytest.approx(1.0)
    assert route["history_used_for_actor_credit"] is False
    # No historical evidence existed before this group, yet route credit is
    # valid because it is estimated inside the matched sibling group.
    assert route["lagged_downstream_gap"] == 0.0
    assert evidence[0]["terminal_edge"]["trained"] is True
    flow = batch.batch["risk_set_flow_advantages"]
    assert torch.count_nonzero(flow[:, 0:2]) > 0
    assert metrics["risk_set_flow/temporal_firewall"] == 1.0
    assert metrics["risk_set_flow/history_sampling_only"] == 1.0
    assert metrics["risk_set_flow/group_conditional_credit"] == 1.0
    assert residual["temporal_firewall"] is True


def test_warmup_collects_flow_evidence_without_changing_task_advantage():
    controller = RiskSetFlowController()
    config = _config()
    config["warmup_steps"] = 2
    source = _batch()
    original = source.batch["advantages"].clone()
    batch, metrics, evidence, residual = controller.apply(
        source, config, step=1
    )
    assert evidence[0]["edges"][0]["trained"] is True
    assert residual["bins"][1]["edge_count"] > 0
    assert metrics["risk_set_flow/warmup_active"] == 1.0
    assert metrics["risk_set_flow/effective_lambda"] == 0.0
    assert torch.equal(batch.batch["advantages"], original)
    assert torch.count_nonzero(
        batch.batch["risk_set_flow_advantages"]
    ) == 0


def test_group_balance_accounts_for_risk_set_coverage():
    # A 1-v-1 contrast supported by only half the fixed G=4 group must not
    # receive the same weight as a fully supported 2-v-2 contrast.
    assert _group_balance(
        positive_count=1, risk_count=2, group_size=4
    ) == pytest.approx(0.5)
    assert _group_balance(
        positive_count=2, risk_count=4, group_size=4
    ) == pytest.approx(1.0)
    assert _group_balance(
        positive_count=1, risk_count=3, group_size=4
    ) == pytest.approx(2.0 / 3.0)


def test_failed_route_credit_stops_at_current_group_success_horizon():
    controller = RiskSetFlowController()
    config = _config()
    config["max_absolute_rms"] = 100.0
    config["max_relative_rms"] = 100.0
    batch, metrics, evidence, _ = controller.apply(
        _batch(), config, step=1
    )
    route = evidence[0]["edges"][0]

    # Both successful siblings complete this edge in the first decision
    # chunk, so each failed sibling is credited only at turn zero even though
    # its raw trajectory continues to turn two.
    assert route["positive_latency_turns"] == [0, 0]
    assert route["failure_horizon_turns"] == 0
    assert route["negative_original_end_turns"] == [2, 2]
    assert route["negative_credit_end_turns"] == [0, 0]
    assert route["truncated_failure_branches"] == 2
    assert route["truncated_failure_turns"] == 4
    assert metrics["risk_set_flow/truncated_failure_branches"] == 2.0
    assert metrics["risk_set_flow/truncated_failure_turns"] == 4.0

    flow = batch.batch["risk_set_flow_advantages"]
    # Branch three never enters the terminal risk set, so non-zero values in
    # its later spans could only be leaked route credit.
    assert torch.count_nonzero(flow[3, 0:2]) > 0
    assert torch.count_nonzero(flow[3, 4:6]) == 0
    assert torch.count_nonzero(flow[3, 8:10]) == 0


def test_historical_posterior_cannot_change_current_actor_credit():
    empty_history = RiskSetFlowController()
    empty_batch, _, empty_evidence, _ = empty_history.apply(
        _batch(role="moving_frontier_trial", uid="trial"),
        _config(),
        step=1,
    )

    seeded_history = RiskSetFlowController()
    seeded_history.apply(_batch(uid="reference"), _config(), step=1)
    before = copy.deepcopy(seeded_history.state_dict()["stats"])
    seeded_batch, metrics, seeded_evidence, _ = seeded_history.apply(
        _batch(role="moving_frontier_trial", uid="trial"),
        _config(),
        step=2,
    )
    assert seeded_evidence[0]["edges"][0]["lagged_downstream_gap"] == pytest.approx(1.0)
    assert empty_evidence[0]["edges"][0]["lagged_downstream_gap"] == 0.0
    assert torch.equal(
        empty_batch.batch["risk_set_flow_advantages"],
        seeded_batch.batch["risk_set_flow_advantages"],
    )
    assert metrics["risk_set_flow/reference_updates"] == 0.0
    assert seeded_history.state_dict()["stats"] == before


def test_negative_group_conditional_beta_never_rewards_missing_transition():
    controller = RiskSetFlowController()
    batch, _, evidence, _ = controller.apply(
        _batch(trajectory_advantages=(-1.0, -0.5, 1.0, 0.5)),
        _config(),
        step=1,
    )
    route = evidence[0]["edges"][0]
    assert route["group_raw_beta"] == pytest.approx(-1.5)
    assert route["group_beta"] == 0.0
    assert route["trained"] is False
    # Terminal contrast remains an independent exact special case, so only
    # inspect the route segment here.
    assert torch.count_nonzero(
        batch.batch["risk_set_flow_advantages"][:, 0:2]
    ) == 0


def test_terminal_credit_is_unstandardized_entrant_centering():
    controller = RiskSetFlowController()
    config = _config()
    config["max_absolute_rms"] = 100.0
    config["max_relative_rms"] = 100.0
    batch, _, evidence, _ = controller.apply(
        _batch(trajectory_advantages=(1.0, 1.0, 1.0, 1.0)),
        config,
        step=1,
    )
    assert evidence[0]["terminal_edge"]["group_transition_probability"] == pytest.approx(2.0 / 3.0)
    flow = batch.batch["risk_set_flow_advantages"]
    # Terminal risk rows are branches 0, 1, and 2.  At the final action span,
    # success gets 1-p=1/3, failure gets -p=-2/3; non-entrant branch 3 is zero.
    assert flow[0, 8].item() == pytest.approx(1.0 / 3.0)
    assert flow[1, 8].item() == pytest.approx(1.0 / 3.0)
    assert flow[2, 8].item() == pytest.approx(-2.0 / 3.0)
    assert flow[3, 8].item() == 0.0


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
