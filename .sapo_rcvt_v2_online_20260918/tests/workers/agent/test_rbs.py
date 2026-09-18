import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from tools.rbs import build_rbs_pair
from tools.rbs.common import (
    OnlineRBSReplayBuffer,
    counterfactual_candidate_from_info,
    recoverable_candidate_from_info,
    select_counterfactual_rbs_group_candidates,
    select_online_rbs_group_candidates,
)
from verl.workers.agent.rbs_mask import assert_no_replay_prefix_loss
from vlnce_server.replay import (
    attach_model_observation,
    assert_physical_signatures_match,
    make_physical_state_signature,
    resolve_replay_turns,
    validate_replay_model_context,
)


def _signature(distance, pixel):
    signature = make_physical_state_signature(
        position=[distance, 0.0, 1.0],
        rotation=[1.0, 0.0, 0.0, 0.0],
        metrics={
            "distance_to_goal": distance,
            "path_length": 8.0 - distance,
            "ndtw": 0.5,
        },
        rgb=np.full((2, 3, 3), pixel, dtype=np.uint8),
    )
    return attach_model_observation(
        signature,
        {
            "obs_str": f"observation-{pixel}",
            "multi_modal_data": {
                "<image>": [np.full((2, 3, 3), pixel, dtype=np.uint8)]
            },
        },
    )


def _recoverable_info():
    signatures = [
        _signature(8.0, 1),
        _signature(7.0, 2),
        _signature(4.0, 3),
        _signature(5.0, 4),
        _signature(6.0, 5),
    ]
    return {
        "task_success": False,
        "sample_state_type": "normal",
        "episode_id": 11,
        "data_source": "r2r",
        "split": "train",
        "instruction": "Walk through the door.",
        "rollout_start_distance": 8.0,
        "distance_to_goal": 6.0,
        "env_local_step": 7,
        "step_budget": 60,
        "turn_budget": 20,
        "replay_history_actions": [],
        "replay_trace": [signatures[0]],
        "gen_traj": [
            {
                "response": "move forward 25cm",
                "extracted_actions": ["move forward 25cm"],
                "done": False,
                "distance_to_goal": 7.0,
                "env_local_turn": 1,
                "physical_state_signature": signatures[1],
            },
            {
                "response": "turn left 15 degrees,move forward 25cm",
                "extracted_actions": [
                    "turn left 15 degrees",
                    "move forward 25cm",
                ],
                "done": False,
                "distance_to_goal": 4.0,
                "env_local_turn": 2,
                "physical_state_signature": signatures[2],
            },
            {
                "response": "turn right 15 degrees",
                "extracted_actions": ["turn right 15 degrees"],
                "done": False,
                "distance_to_goal": 5.0,
                "env_local_turn": 3,
                "physical_state_signature": signatures[3],
            },
            {
                "response": "move forward 25cm,stop",
                "extracted_actions": ["move forward 25cm", "stop"],
                "done": True,
                "distance_to_goal": 6.0,
                "env_local_turn": 4,
                "physical_state_signature": signatures[4],
            },
        ],
    }


def test_counterfactual_candidate_preserves_official_remaining_budgets():
    candidate = counterfactual_candidate_from_info(
        _recoverable_info(),
        source_step=7,
        source_rollout_index=2,
        min_remaining_actions=20,
        min_remaining_turns=8,
    )
    assert candidate is not None
    assert candidate["best_distance"] == 4.0
    assert candidate["best_action_count"] == 3
    assert candidate["best_turn"] == 2
    assert candidate["remaining_action_budget"] == 57
    assert candidate["remaining_turn_budget"] == 18
    assert candidate["expert_actions"] == []

    too_tight = _recoverable_info()
    too_tight["step_budget"] = 22
    assert counterfactual_candidate_from_info(
        too_tight,
        source_step=7,
        source_rollout_index=2,
        min_remaining_actions=20,
    ) is None


def test_counterfactual_selection_is_only_initial_zero_of_four_and_tie_is_shorter():
    shorter = _recoverable_info()
    shorter["episode_id"] = 12
    shorter["gen_traj"][0]["distance_to_goal"] = 4.4
    shorter["gen_traj"][1]["distance_to_goal"] = 4.3
    shorter["gen_traj"][2]["distance_to_goal"] = 5.0
    shorter["distance_to_goal"] = 6.0
    selected = select_counterfactual_rbs_group_candidates(
        [_recoverable_info(), shorter, {}, {}],
        [False, False, False, False],
        rollout_n=4,
        source_step=9,
    )
    assert list(selected) == [0]
    assert selected[0]["episode_id"] == 12
    assert selected[0]["best_action_count"] == 1

    assert select_counterfactual_rbs_group_candidates(
        [_recoverable_info(), shorter, {}, {}],
        [False, True, False, False],
        rollout_n=4,
        source_step=9,
    ) == {}


def test_exact_turn_replay_and_context_validation():
    actions = ["a1", "a2", "a3"]
    groups = [["a1"], ["a2", "a3"]]
    responses = ["a1 exactly", "a2, a3 exactly"]
    resolved_groups, resolved_responses = resolve_replay_turns(
        history_actions=actions,
        history_action_groups=groups,
        history_responses=responses,
        max_actions_per_step=3,
        action_sep=",",
    )
    assert resolved_groups == groups
    assert resolved_responses == responses

    trace = [_signature(8.0, 1), _signature(7.0, 2), _signature(4.0, 3)]
    observations = [
        {
            "obs_str": "observation-1",
            "multi_modal_data": {"<image>": [np.full((2, 3, 3), 1, np.uint8)]},
        },
        {
            "response": responses[0],
            "obs_str": "observation-2",
            "multi_modal_data": {"<image>": [np.full((2, 3, 3), 2, np.uint8)]},
        },
        {
            "response": responses[1],
            "obs_str": "observation-3",
            "multi_modal_data": {"<image>": [np.full((2, 3, 3), 3, np.uint8)]},
        },
    ]
    validate_replay_model_context(
        observations=observations,
        history_actions=actions,
        history_action_groups=groups,
        history_responses=responses,
        replay_trace=trace,
        max_actions_per_step=3,
        action_sep=",",
    )
    observations[1]["response"] = "normalized but wrong"
    with pytest.raises(RuntimeError, match="assistant response mismatch"):
        validate_replay_model_context(
            observations=observations,
            history_actions=actions,
            history_action_groups=groups,
            history_responses=responses,
            replay_trace=trace,
            max_actions_per_step=3,
            action_sep=",",
        )


def test_physical_signature_and_prefix_mask_are_fail_closed():
    expected = _signature(4.0, 3)
    assert_physical_signatures_match(expected, dict(expected))
    wrong = dict(expected)
    wrong["position"] = [9.0, 0.0, 1.0]
    with pytest.raises(RuntimeError, match="physical mismatch"):
        assert_physical_signatures_match(expected, wrong)

    policy_mask = torch.tensor([[0, 0, 1, 1]])
    replay_mask = torch.tensor([[0, 1, 0, 0]])
    assert_no_replay_prefix_loss(policy_mask, replay_mask, context="test")
    replay_mask[0, 2] = 1
    with pytest.raises(RuntimeError, match="entered the policy loss mask"):
        assert_no_replay_prefix_loss(policy_mask, replay_mask, context="test")


def test_candidate_uses_nonterminal_best_turn_and_no_expert_actions():
    candidate = recoverable_candidate_from_info(
        _recoverable_info(),
        source_step=5,
        source_rollout_index=2,
    )
    assert candidate is not None
    assert candidate["best_distance"] == 4.0
    assert candidate["history_action_groups"] == [
        ["move forward 25cm"],
        ["turn left 15 degrees", "move forward 25cm"],
    ]
    assert candidate["history_responses"][-1] == (
        "turn left 15 degrees,move forward 25cm"
    )
    assert "stop" not in candidate["history_actions"]
    assert candidate["expert_actions"] == []
    assert len(candidate["expected_replay_trace"]) == 3


def test_online_rbs_selects_one_state_only_for_an_all_failed_group():
    weaker = _recoverable_info()
    weaker["episode_id"] = 12
    weaker["distance_to_goal"] = 5.5
    infos = [_recoverable_info(), weaker, {}, {}]

    selected = select_online_rbs_group_candidates(
        infos,
        [False, False, False, False],
        rollout_n=4,
        source_step=9,
    )
    assert list(selected) == [0]
    assert selected[0]["episode_id"] == 11
    assert selected[0]["source_training_step"] == 9
    assert selected[0]["source_rollout_index"] == 0

    assert select_online_rbs_group_candidates(
        infos,
        [False, True, False, False],
        rollout_n=4,
        source_step=9,
    ) == {}


def test_online_rbs_group_shape_validation_is_fail_closed():
    with pytest.raises(ValueError, match="not divisible"):
        select_online_rbs_group_candidates(
            [_recoverable_info()],
            [False],
            rollout_n=4,
            source_step=1,
        )


def test_online_candidate_prefers_earliest_near_best_and_caps_prefix():
    info = _recoverable_info()
    info["gen_traj"][1]["distance_to_goal"] = 4.4
    info["gen_traj"][2]["distance_to_goal"] = 4.0
    candidate = recoverable_candidate_from_info(
        info,
        source_step=3,
        source_rollout_index=0,
        min_steps_after_best=0,
        near_best_tolerance_m=0.5,
        max_prefix_actions=3,
    )
    assert candidate is not None
    assert candidate["best_distance"] == 4.4
    assert candidate["best_action_count"] == 3
    assert recoverable_candidate_from_info(
        info,
        source_step=3,
        source_rollout_index=0,
        min_steps_after_best=0,
        near_best_tolerance_m=0.5,
        max_prefix_actions=2,
    ) is None


def test_online_mining_can_use_failed_rollout_from_mixed_group():
    infos = [_recoverable_info(), {}, {}, {}]
    successes = [False, True, False, False]
    assert select_online_rbs_group_candidates(
        infos,
        successes,
        rollout_n=4,
        source_step=1,
    ) == {}
    selected = select_online_rbs_group_candidates(
        infos,
        successes,
        rollout_n=4,
        source_step=1,
        require_all_failed_group=False,
    )
    assert list(selected) == [0]


def test_online_buffer_is_single_use_ttl_bounded_and_fractional():
    buffer = OnlineRBSReplayBuffer(
        capacity=2,
        ttl_steps=2,
        initial_quota_credit=0.5,
    )

    def bundle(candidate_id, step, regression):
        return {
            "candidate": {
                "candidate_id": candidate_id,
                "source_training_step": step,
                "regression_m": regression,
                "progress_gain_m": 2.0,
                "best_distance": 4.0,
                "best_action_count": 3,
            },
            "payload": candidate_id,
        }

    assert buffer.add(bundle("a", 1, 1.0), current_step=1)
    assert not buffer.add(bundle("a", 1, 1.0), current_step=1)
    assert buffer.add(bundle("b", 1, 2.0), current_step=1)
    assert buffer.allocate_quota(batch_size=2, fraction=0.25) == 1
    assert buffer.allocate_quota(batch_size=2, fraction=0.25) == 0
    assert buffer.pop_best(count=1, current_step=1)[0]["payload"] == "b"
    assert buffer.add(bundle("c", 2, 0.5), current_step=2)
    assert buffer.prune(current_step=4) == 1
    assert len(buffer) == 1


def test_build_pair_keeps_rows_and_budget_manifest(tmp_path, monkeypatch):
    base_rows = []
    for episode_id in range(11, 15):
        base_rows.append(
            {
                "data_source": "r2r",
                "prompt": [{"role": "user", "content": "navigate"}],
                "reward_model": {"ground_truth": ""},
                "extra_info": {
                    "episode_id": episode_id,
                    "split": "train",
                    "gt_actions": ["move forward 25cm", "stop"],
                },
            }
        )
    base_path = tmp_path / "base.parquet"
    pq.write_table(pa.Table.from_pylist(base_rows), base_path)
    candidate = recoverable_candidate_from_info(
        _recoverable_info(), source_step=5, source_rollout_index=0
    )
    candidate_path = tmp_path / "candidates.jsonl"
    candidate_path.write_text(json.dumps(candidate) + "\n")
    out_dir = tmp_path / "pair"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_rbs_pair.py",
            "--base-parquet",
            str(base_path),
            "--candidates",
            str(candidate_path),
            "--out-dir",
            str(out_dir),
            "--rbs-fraction",
            "0.25",
        ],
    )
    build_rbs_pair.main()

    baseline = pq.read_table(out_dir / "baseline_paired.parquet").to_pylist()
    rbs = pq.read_table(out_dir / "rbs_paired.parquet").to_pylist()
    assert len(baseline) == len(rbs) == 4
    assert all(row["extra_info"]["rbs_state_type"] == "normal" for row in baseline)
    assert sum(
        row["extra_info"]["rbs_state_type"] == "recoverable_best"
        for row in rbs
    ) == 1
    for baseline_row, rbs_row in zip(baseline, rbs):
        assert baseline_row["prompt"] == rbs_row["prompt"]
        assert baseline_row["extra_info"]["episode_id"] == rbs_row["extra_info"]["episode_id"]
        assert baseline_row["extra_info"]["split"] == rbs_row["extra_info"]["split"]
        assert baseline_row["extra_info"]["gt_actions"] == rbs_row["extra_info"]["gt_actions"]
    manifest = json.loads((out_dir / "pair_manifest.json").read_text())
    assert manifest["rows"] == 4
    assert manifest["rbs_rows"] == 1
    assert manifest["paired_budget"]["rollout_n"] == 4
