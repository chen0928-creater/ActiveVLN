import gzip
import json

from tools.rbs.common import (
    AdaptiveMaturationReplayBuffer,
    goal_completion_candidate_from_info,
    select_goal_completion_group_candidates,
)
from tools.rbs.length_frontier import (
    LengthFrontierController,
    progressive_group_score,
    raw_length_bin,
)


class _Frame:
    def __init__(self, extra_infos):
        self.extra_infos = extra_infos

    def __getitem__(self, key):
        assert key == "extra_info"
        return self.extra_infos


class _Dataset:
    def __init__(self, extra_infos):
        self.dataframe = _Frame(extra_infos)


def _make_controller(
    tmp_path,
    seed=7,
    sampling_mode="global_v1",
    *,
    moving_structural_signal=False,
    moving_challenger_gate=False,
    moving_task_primary_signal=False,
    moving_marginal_gate=False,
    moving_residual_flow_gate=False,
    moving_optimistic_lease=False,
):
    lengths = [40, 45, 55, 65, 80]
    extra_infos = []
    raw_gt = {}
    episodes = []
    episode_id = 1
    for length in lengths:
        for offset in range(12):
            extra_infos.append(
                {
                    "episode_id": episode_id,
                    "gt_actions": ["compressed", "stop"],
                    "split": "train",
                }
            )
            raw_gt[str(episode_id)] = {"actions": [1] * length}
            episodes.append(
                {
                    "episode_id": episode_id,
                    "scene_id": f"mp3d/scene_{offset % 6}/scene.glb",
                }
            )
            episode_id += 1
    gt_path = tmp_path / "train_gt.json.gz"
    episode_path = tmp_path / "train.json.gz"
    with gzip.open(gt_path, "wt") as handle:
        json.dump(raw_gt, handle)
    with gzip.open(episode_path, "wt") as handle:
        json.dump({"episodes": episodes}, handle)
    return LengthFrontierController(
        dataset=_Dataset(extra_infos),
        raw_gt_path=str(gt_path),
        train_episodes_path=str(episode_path),
        seed=seed,
        sampling_mode=sampling_mode,
        max_frontier_slots=(
            3
            if sampling_mode == "progressive_v3"
            else (
                2
                if sampling_mode
                in {
                    "local_v2",
                    "progressive_v3_1",
                    "pac_v1",
                    "constrained_v4",
                    "uplift_anchor_v5",
                    "moving_anchor_v6",
                }
                else 5
            )
        ),
        min_frontier_slots=(
            0
            if sampling_mode in {"constrained_v4", "uplift_anchor_v5"}
            or (sampling_mode == "moving_anchor_v6" and moving_marginal_gate)
            else (1 if sampling_mode == "moving_anchor_v6" else 2)
        ),
        exploration_slots=(
            0
            if sampling_mode
            in {"pac_v1", "constrained_v4", "uplift_anchor_v5", "moving_anchor_v6"}
            else 1
        ),
        controller_period=(10 if sampling_mode == "moving_anchor_v6" else 20),
        warmup_steps=(20 if sampling_mode == "moving_anchor_v6" else 20),
        moving_structural_signal=moving_structural_signal,
        moving_challenger_gate=moving_challenger_gate,
        moving_task_primary_signal=moving_task_primary_signal,
        moving_marginal_gate=moving_marginal_gate,
        moving_residual_flow_gate=moving_residual_flow_gate,
        moving_optimistic_lease=moving_optimistic_lease,
        expected_bin_counts=None,
    )


def test_raw_length_bins_are_frozen():
    assert [raw_length_bin(value) for value in (42, 43, 51, 52, 60, 61, 73, 74)] == [
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        4,
    ]


def test_length_frontier_constraints_and_exact_resume(tmp_path):
    controller = _make_controller(tmp_path)
    indices, metadata = controller.sample_batch(step=1)
    assert len(indices) == len(set(indices)) == 8
    assert max(metadata["batch_bin_counts"]) <= 3
    assert max(metadata["scenes"].count(scene) for scene in metadata["scenes"]) <= 2
    controller.observe_initial_groups(
        step=1,
        groups=[(length_bin, index % 5) for index, length_bin in zip(indices, metadata["length_bins"])],
    )
    state = controller.state_dict()

    expected_indices, expected_metadata = controller.sample_batch(step=2)
    restored = _make_controller(tmp_path)
    restored.load_state_dict(state)
    actual_indices, actual_metadata = restored.sample_batch(step=2)
    assert actual_indices == expected_indices
    assert actual_metadata == expected_metadata


def test_length_frontier_requires_two_drift_windows(tmp_path):
    controller = _make_controller(tmp_path)
    for step in range(1, 41):
        controller.observe_initial_groups(
            step=step,
            groups=[(group % 5, 4) for group in range(8)],
        )
    assert controller.frontier_slots == 3
    assert controller.control_history[-1]["aggregate"]["R"] == 1.0
    assert controller.control_history[-1]["aggregate"]["D"] == 1.0


def test_local_frontier_has_fixed_roles_and_distinct_local_bins(tmp_path):
    controller = _make_controller(tmp_path, sampling_mode="local_v2")
    controller.alpha = [
        [1, 1, 1, 1, 20],
        [1, 6, 8, 2, 1],
        [1, 8, 12, 8, 1],
        [2, 7, 9, 5, 1],
        [20, 1, 1, 1, 1],
    ]
    _, metadata = controller.sample_batch(step=251)
    assert metadata["sampling_mode"] == "local_v2"
    assert metadata["roles"].count("uniform") == 5
    assert metadata["roles"].count("local_frontier_1") == 1
    assert metadata["roles"].count("local_frontier_2") == 1
    assert metadata["roles"].count("coverage_exploration") == 1
    local_bins = [
        length_bin
        for role, length_bin in zip(
            metadata["roles"], metadata["length_bins"]
        )
        if role.startswith("local_frontier")
    ]
    assert local_bins[0] in {1, 2}
    assert local_bins[1] in {2, 3}
    assert len(set(local_bins)) == 2
    assert max(metadata["batch_bin_counts"]) <= 3


def test_progressive_score_is_direction_calibrated():
    assert [
        progressive_group_score(success_count)
        for success_count in range(5)
    ] == [0.0, 1.0, 1.0, 0.5, 0.0]


def test_constrained_v4_guarantees_capability_reference_and_exact_resume(
    tmp_path,
):
    controller = _make_controller(
        tmp_path, seed=2026, sampling_mode="constrained_v4"
    )
    indices, metadata = controller.sample_batch(step=1)
    assert len(indices) == 8
    for length_bin in range(5):
        assert metadata["roles"].count(
            f"capability_reference_B{length_bin}"
        ) == 1
        assert metadata["batch_bin_counts"][length_bin] >= 1
    assert metadata["roles"].count("coverage_reference") == 1
    assert metadata["constrained"]["intervention_slots"] == 0

    groups = []
    for episode_id, length_bin, role in zip(
        metadata["episode_ids"],
        metadata["length_bins"],
        metadata["roles"],
    ):
        groups.append(
            {
                "episode_id": episode_id,
                "length_bin": length_bin,
                "success_count": 2,
                "frontier_role": role,
                "e_expand": 1.0,
                "e_expand_numerator": 100.0,
                "sampled_tokens": 1000.0,
                "simulator_actions": 100.0,
            }
        )
    controller.observe_initial_groups(step=1, groups=groups)
    state = controller.state_dict()
    expected_indices, expected_metadata = controller.sample_batch(step=2)
    restored = _make_controller(
        tmp_path, seed=2026, sampling_mode="constrained_v4"
    )
    restored.load_state_dict(state)
    actual_indices, actual_metadata = restored.sample_batch(step=2)
    assert actual_indices == expected_indices
    assert actual_metadata == expected_metadata


def test_uplift_v5_warms_up_then_deploys_only_positive_relative_bin(
    tmp_path,
):
    controller = _make_controller(
        tmp_path, seed=2026, sampling_mode="uplift_anchor_v5"
    )
    for step in range(1, 21):
        _, metadata = controller.sample_batch(step=step)
        assert metadata["roles"] == ["uniform"] * 8
        groups = []
        for episode_id, length_bin, role in zip(
            metadata["episode_ids"],
            metadata["length_bins"],
            metadata["roles"],
        ):
            numerator = 100.0 if int(length_bin) == 3 else 1.0
            groups.append(
                {
                    "episode_id": episode_id,
                    "length_bin": length_bin,
                    "success_count": 2,
                    "frontier_role": role,
                    "e_expand": numerator / 100.0,
                    "e_expand_numerator": numerator,
                    "sampled_tokens": 1000.0,
                    "simulator_actions": 100.0,
                }
            )
        report = controller.observe_initial_groups(step=step, groups=groups)

    assert report["uplift"]["intervention_bins"] == [3]
    state = controller.state_dict()
    expected_indices, expected_metadata = controller.sample_batch(step=21)
    assert expected_metadata["roles"].count(
        "uplift_acquisition_frontier"
    ) == 1
    assert expected_metadata["roles"].count(
        "uplift_reference_uniform"
    ) == 7
    assert expected_metadata["uplift"]["actual_intervention_bins"] == [3]

    restored = _make_controller(
        tmp_path, seed=2026, sampling_mode="uplift_anchor_v5"
    )
    restored.load_state_dict(state)
    actual_indices, actual_metadata = restored.sample_batch(step=21)
    assert actual_indices == expected_indices
    assert actual_metadata == expected_metadata


def test_moving_anchor_v6_keeps_main_and_opens_only_supported_probe(tmp_path):
    controller = _make_controller(
        tmp_path, seed=2026, sampling_mode="moving_anchor_v6"
    )
    for step in range(1, 21):
        _, metadata = controller.sample_batch(step=step)
        assert metadata["roles"] == ["uniform"] * 8
        groups = []
        for offset, length_bin in enumerate((0, 1, 1, 2, 2, 3, 4, 4)):
            numerator = {0: 20.0, 1: 100.0, 2: 90.0, 3: 30.0, 4: 10.0}[
                length_bin
            ]
            groups.append(
                {
                    "episode_id": step * 100 + offset,
                    "length_bin": length_bin,
                    "success_count": 2,
                    "frontier_role": "uniform",
                    "e_expand": numerator / 100.0,
                    "e_expand_numerator": numerator,
                    "sampled_tokens": 1000.0,
                    "simulator_actions": 100.0,
                }
            )
        report = controller.observe_initial_groups(step=step, groups=groups)

    assert report["controlled"]
    assert report["moving_anchor"]["frontier_level"] == 1
    assert report["moving_anchor"]["probe_bin"] == 2
    assert report["moving_anchor"]["probe_enabled"]
    assert controller.frontier_slots == 2

    state = controller.state_dict()
    expected_indices, expected_metadata = controller.sample_batch(step=21)
    assert expected_metadata["roles"].count("moving_frontier_main") == 1
    assert expected_metadata["roles"].count("moving_frontier_probe") == 1
    assert expected_metadata["roles"].count("moving_reference_uniform") == 6
    restored = _make_controller(
        tmp_path, seed=2026, sampling_mode="moving_anchor_v6"
    )
    restored.load_state_dict(state)
    actual_indices, actual_metadata = restored.sample_batch(step=21)
    assert actual_indices == expected_indices
    assert actual_metadata == expected_metadata


def _moving_observation(
    *,
    step,
    length_bin,
    success_count,
    role,
    numerator,
    frontier_numerator=None,
):
    if frontier_numerator is None:
        frontier_numerator = numerator
    return {
        "step": int(step),
        "episode_id": int(step) * 1000 + int(length_bin),
        "length_bin": int(length_bin),
        "success_count": int(success_count),
        "frontier_role": str(role),
        "e_expand": float(numerator) / 100.0,
        "e_expand_numerator": float(numerator),
        "task_expand_numerator": float(numerator),
        "structural_expand_numerator": max(
            0.0, float(frontier_numerator) - float(numerator)
        ),
        "frontier_acquisition_numerator": float(frontier_numerator),
        "sampled_tokens": 1000.0,
        "simulator_actions": 100.0,
    }


def _fast_residual_controller(tmp_path):
    return _make_controller(
        tmp_path,
        seed=2026,
        sampling_mode="moving_anchor_v6",
        moving_marginal_gate=True,
        moving_residual_flow_gate=True,
        moving_optimistic_lease=True,
    )


def test_fast_residual_cold_start_restores_two_precommitted_slots(tmp_path):
    controller = _fast_residual_controller(tmp_path)
    controller.progressive_history.clear()
    for offset in range(8):
        for length_bin in range(5):
            controller.progressive_history.append(
                _moving_observation(
                    step=offset + 1,
                    length_bin=length_bin,
                    success_count=2,
                    role="moving_reference_uniform",
                    numerator=10.0,
                )
            )

    report = controller._update_moving_anchor_controller(step=20)
    assert report["optimistic_lease"] is True
    assert report["intervention_bins"] == []
    assert report["trial_bins"] == [1, 2]
    assert report["decision"] == "optimistic_fixed_g4_acquisition_lease"

    _, metadata = controller.sample_batch(step=21)
    assert metadata["roles"].count("moving_frontier_trial") == 2
    assert metadata["roles"].count("moving_reference_uniform") == 6
    assert metadata["moving_anchor"]["planned_trial_bins"] == [1, 2]
    assert metadata["moving_anchor"]["frontier_slots"] == 2
    assert metadata["moving_anchor"]["randomized_trial_probability"] == 0.0

    state = controller.state_dict()
    assert state["schema_version"] == (
        "activevln.length_frontier.residual_flow_v16_fast_acquisition"
    )
    restored = _fast_residual_controller(tmp_path)
    restored.load_state_dict(state)
    assert restored.state_dict() == state


def test_fast_residual_deploys_against_displaced_uniform_mixture(tmp_path):
    controller = _fast_residual_controller(tmp_path)
    controller.progressive_history.clear()
    for offset in range(8):
        for length_bin in range(5):
            controller.progressive_history.append(
                _moving_observation(
                    step=offset + 1,
                    length_bin=length_bin,
                    success_count=2,
                    role="moving_reference_uniform",
                    numerator=10.0,
                )
            )
        controller.progressive_history.append(
            _moving_observation(
                step=offset + 1,
                length_bin=1,
                success_count=2,
                role="moving_frontier_trial",
                numerator=1000.0,
            )
        )

    report = controller._update_moving_anchor_controller(step=20)
    b1 = next(row for row in report["bins"] if row["length_bin"] == 1)
    assert b1["marginal_reference_scope"] == "displaced_uniform_mixture"
    assert b1["marginal_reference_groups"] == 40
    assert b1["sim_uplift_lcb"] > 0.0
    assert b1["token_uplift_lcb"] > 0.0
    assert b1["eligible"] is True
    assert 1 in report["intervention_bins"]


def test_fast_residual_retires_mature_ucb_negative_candidates(tmp_path):
    controller = _fast_residual_controller(tmp_path)
    controller.progressive_history.clear()
    for offset in range(8):
        for length_bin in range(5):
            controller.progressive_history.append(
                _moving_observation(
                    step=offset + 1,
                    length_bin=length_bin,
                    success_count=2,
                    role="moving_reference_uniform",
                    numerator=100.0,
                )
            )
        for length_bin in (1, 2):
            controller.progressive_history.append(
                _moving_observation(
                    step=offset + 1,
                    length_bin=length_bin,
                    success_count=2,
                    role="moving_frontier_trial",
                    numerator=0.0,
                )
            )

    report = controller._update_moving_anchor_controller(step=20)
    assert report["intervention_bins"] == []
    assert report["trial_bins"] == []
    assert report["frontier_slots"] == 0
    assert report["decision"] == "uniform_only_no_positive_marginal_uplift"


def test_moving_task_primary_signal_cannot_self_promote_from_structure(tmp_path):
    controller = _make_controller(
        tmp_path,
        seed=2026,
        sampling_mode="moving_anchor_v6",
        moving_task_primary_signal=True,
    )
    observation = _moving_observation(
        step=1,
        length_bin=2,
        success_count=3,
        role="moving_frontier_main",
        numerator=7.0,
        frontier_numerator=700.0,
    )
    assert controller._frontier_signal_numerator(observation) == 7.0
    assert controller._progressive_config()["moving_task_primary_signal"] is True


def test_moving_anchor_v6_ignores_directed_self_votes_and_moves_adjacent(tmp_path):
    controller = _make_controller(
        tmp_path, seed=2026, sampling_mode="moving_anchor_v6"
    )
    controller.progressive_history.clear()
    for offset in range(8):
        controller.progressive_history.extend(
            [
                _moving_observation(
                    step=offset,
                    length_bin=1,
                    success_count=3,
                    role="moving_reference_uniform",
                    numerator=100.0,
                ),
                _moving_observation(
                    step=offset,
                    length_bin=2,
                    success_count=2,
                    role="moving_reference_uniform",
                    numerator=90.0,
                ),
                # An arbitrarily large directed B4 signal cannot vote to skip
                # over B2/B3 or tighten B4's transition interval.
                _moving_observation(
                    step=offset,
                    length_bin=4,
                    success_count=2,
                    role="moving_frontier_probe",
                    numerator=10000.0,
                ),
            ]
        )

    first = controller._update_moving_anchor_controller(step=20)
    assert first["frontier_level"] == 1
    assert first["promotion_counter"] == 1
    assert first["bins"][4]["reference_group_count"] == 0
    assert first["bins"][4]["directed_group_count"] == 8

    second = controller._update_moving_anchor_controller(step=30)
    assert second["controller_move"] == "promote_one_bin"
    assert second["frontier_level"] == 2


def test_moving_anchor_v6_rollback_uses_three_independent_windows(tmp_path):
    controller = _make_controller(
        tmp_path, seed=2026, sampling_mode="moving_anchor_v6"
    )
    controller.frontier_level = 2
    controller.progressive_history.clear()
    for offset in range(8):
        controller.progressive_history.extend(
            [
                _moving_observation(
                    step=offset,
                    length_bin=1,
                    success_count=2,
                    role="moving_reference_uniform",
                    numerator=100.0,
                ),
                _moving_observation(
                    step=offset,
                    length_bin=2,
                    success_count=0,
                    role="moving_reference_uniform",
                    numerator=0.0,
                ),
            ]
        )

    first = controller._update_moving_anchor_controller(step=20)
    second = controller._update_moving_anchor_controller(step=30)
    assert first["rollback_counter"] == 1
    assert second["rollback_counter"] == 2
    assert controller.frontier_level == 2

    third = controller._update_moving_anchor_controller(step=40)
    assert third["controller_move"] == "rollback_one_bin"
    assert third["frontier_level"] == 1
    assert third["rollback_counter"] == 0


def test_moving_challenger_promotes_when_realized_probe_beats_main(tmp_path):
    controller = _make_controller(
        tmp_path,
        seed=2026,
        sampling_mode="moving_anchor_v6",
        moving_structural_signal=True,
        moving_challenger_gate=True,
    )
    controller.progressive_history.clear()
    for offset in range(8):
        controller.progressive_history.extend(
            [
                # Reference B1 is deliberately not mature (K=1), so the
                # legacy task-tail rule alone cannot promote.
                _moving_observation(
                    step=offset,
                    length_bin=1,
                    success_count=1,
                    role="moving_reference_uniform",
                    numerator=10.0,
                    frontier_numerator=100.0,
                ),
                _moving_observation(
                    step=offset,
                    length_bin=2,
                    success_count=2,
                    role="moving_reference_uniform",
                    numerator=10.0,
                    frontier_numerator=100.0,
                ),
                _moving_observation(
                    step=offset,
                    length_bin=1,
                    success_count=2,
                    role="moving_frontier_main",
                    numerator=10.0,
                    frontier_numerator=50.0,
                ),
                _moving_observation(
                    step=offset,
                    length_bin=2,
                    success_count=2,
                    role="moving_frontier_probe",
                    numerator=10.0,
                    frontier_numerator=150.0,
                ),
            ]
        )

    first = controller._update_moving_anchor_controller(step=20)
    assert not first["current_mature"]
    assert first["challenger_dominates"]
    assert first["probe_realized_safe"]
    assert first["promotion_counter"] == 1

    second = controller._update_moving_anchor_controller(step=30)
    assert second["controller_move"] == "promote_one_bin"
    assert second["frontier_level"] == 2


def test_moving_challenger_closes_realized_bad_probe(tmp_path):
    controller = _make_controller(
        tmp_path,
        seed=2026,
        sampling_mode="moving_anchor_v6",
        moving_structural_signal=True,
        moving_challenger_gate=True,
    )
    controller.frontier_level = 2
    controller.progressive_history.clear()
    for offset in range(8):
        controller.progressive_history.extend(
            [
                _moving_observation(
                    step=offset,
                    length_bin=2,
                    success_count=3,
                    role="moving_reference_uniform",
                    numerator=10.0,
                    frontier_numerator=100.0,
                ),
                _moving_observation(
                    step=offset,
                    length_bin=3,
                    success_count=2,
                    role="moving_reference_uniform",
                    numerator=10.0,
                    frontier_numerator=100.0,
                ),
                _moving_observation(
                    step=offset,
                    length_bin=2,
                    success_count=2,
                    role="moving_frontier_main",
                    numerator=10.0,
                    frontier_numerator=100.0,
                ),
                _moving_observation(
                    step=offset,
                    length_bin=3,
                    success_count=2,
                    role="moving_frontier_probe",
                    numerator=10.0,
                    frontier_numerator=10.0,
                ),
            ]
        )

    report = controller._update_moving_anchor_controller(step=20)
    assert report["next_learnable"]
    assert report["probe_realized_evidence_ready"]
    assert not report["probe_realized_safe"]
    assert not report["probe_enabled"]
    assert report["frontier_slots"] == 1
    assert report["promotion_counter"] == 0


def _block_bin_after_reference_coverage(controller, blocked_bin):
    original_pop = controller._pop_from_bin

    def guarded_pop(length_bin, *, selected, bin_counts, scene_counts):
        if int(length_bin) == int(blocked_bin) and len(selected) >= 6:
            return None
        return original_pop(
            length_bin,
            selected=selected,
            bin_counts=bin_counts,
            scene_counts=scene_counts,
        )

    controller._pop_from_bin = guarded_pop


def _set_constrained_plan(controller, *, planned, eligible):
    controller.progressive_last_report = {
        "step": 20,
        "intervention_slots": len(planned),
        "reserved_amr_slots": 1,
        "total_intervention_budget": 2,
        "intervention_bins": list(planned),
        "eligible_intervention_bins": list(eligible),
        "decision": "positive_cost_safe_lcb",
        "bins": [
            {
                "length_bin": length_bin,
                "eligible": length_bin in set(eligible),
            }
            for length_bin in range(5)
        ],
    }


def test_constrained_v4_substitutes_only_another_eligible_bin(tmp_path):
    controller = _make_controller(
        tmp_path, seed=31, sampling_mode="constrained_v4"
    )
    _set_constrained_plan(controller, planned=[1], eligible=[1, 3])
    _block_bin_after_reference_coverage(controller, blocked_bin=1)

    _, metadata = controller.sample_batch(step=21)
    constrained = metadata["constrained"]
    assert constrained["planned_intervention_bins"] == [1]
    assert constrained["eligible_intervention_bins"] == [1, 3]
    assert constrained["actual_intervention_bins"] == [3]
    assert metadata["roles"].count(
        "constrained_acquisition_frontier"
    ) == 1
    intervention_index = metadata["roles"].index(
        "constrained_acquisition_frontier"
    )
    assert metadata["length_bins"][intervention_index] == 3
    assert constrained["intervention_attempts"] == [
        {
            "planned_bin": 1,
            "actual_bin": 3,
            "eligible_bins": [1, 3],
            "fallback_reason": (
                "planned_unavailable_other_eligible_selected"
            ),
        }
    ]


def test_constrained_v4_uses_reference_when_no_eligible_bin_is_available(
    tmp_path,
):
    controller = _make_controller(
        tmp_path, seed=37, sampling_mode="constrained_v4"
    )
    _set_constrained_plan(controller, planned=[1], eligible=[1])
    _block_bin_after_reference_coverage(controller, blocked_bin=1)

    _, metadata = controller.sample_batch(step=21)
    constrained = metadata["constrained"]
    assert constrained["planned_intervention_bins"] == [1]
    assert constrained["eligible_intervention_bins"] == [1]
    assert constrained["actual_intervention_bins"] == []
    assert constrained["intervention_slots"] == 0
    assert metadata["roles"].count(
        "constrained_acquisition_frontier"
    ) == 0
    assert sum(
        role.startswith("reference_fallback_")
        for role in metadata["roles"]
    ) == 2
    assert constrained["intervention_attempts"] == [
        {
            "planned_bin": 1,
            "actual_bin": None,
            "eligible_bins": [1],
            "fallback_reason": (
                "no_eligible_bin_available_reference_fallback"
            ),
        }
    ]


def _step250_progressive_observations():
    counts = [
        [16, 22, 23, 34, 35],
        [10, 17, 26, 22, 15],
        [17, 13, 17, 12, 11],
        [13, 17, 19, 7, 9],
        [16, 15, 8, 3, 3],
    ]
    observations = []
    observation_index = 0
    for length_bin, bin_counts in enumerate(counts):
        for success_count, count in enumerate(bin_counts):
            for _ in range(count):
                observations.append(
                    {
                        "step": 201 + observation_index % 50,
                        "episode_id": observation_index + 1,
                        "frontier_role": "uniform",
                        "length_bin": length_bin,
                        "success_count": success_count,
                        "g_all": (
                            0.75 if success_count > 0 else 0.0
                        ),
                        "g_acq": (
                            0.75
                            if 0 < success_count < 4
                            else 0.0
                        ),
                        "actor_tokens": 1000 + 100 * length_bin,
                        "sampled_tokens": 1100 + 100 * length_bin,
                        "simulator_actions": 80 + 20 * length_bin,
                        "reward_std": (
                            1.0 if 0 < success_count < 4 else 0.0
                        ),
                    }
                )
                observation_index += 1
    assert len(observations) == 400
    return observations


def test_progressive_frontier_initializes_online_and_resumes_exactly(tmp_path):
    controller = _make_controller(
        tmp_path, seed=2026, sampling_mode="progressive_v3"
    )
    report = controller.initialize_progressive_state(
        step=250,
        observations=_step250_progressive_observations(),
    )
    assert report["frontier_level"] == 4
    assert report["probe_bin"] == 3
    assert 4 in report["learnable_bins"]

    state = controller.state_dict()
    expected_indices, expected_metadata = controller.sample_batch(step=251)
    restored = _make_controller(
        tmp_path, seed=2026, sampling_mode="progressive_v3"
    )
    restored.load_state_dict(state)
    actual_indices, actual_metadata = restored.sample_batch(step=251)
    assert actual_indices == expected_indices
    assert actual_metadata == expected_metadata
    assert actual_metadata["roles"].count(
        "progressive_frontier_main"
    ) == 1
    assert actual_metadata["roles"].count(
        "progressive_frontier_probe"
    ) == 1
    assert actual_metadata["roles"].count("uniform") == 5
    assert actual_metadata["roles"].count(
        "coverage_exploration"
    ) == 1
    assert actual_metadata["progressive"]["actual_main_bin"] == 4
    assert actual_metadata["progressive"]["actual_probe_bin"] == 3


def test_progressive_frontier_promotes_only_after_two_windows(tmp_path):
    controller = _make_controller(
        tmp_path, seed=9, sampling_mode="progressive_v3"
    )
    controller.frontier_level = 2
    for step in range(1, 21):
        report = controller.observe_initial_groups(
            step=step,
            groups=[
                {"length_bin": 2, "success_count": 1}
                for _ in range(4)
            ]
            + [
                {"length_bin": 3, "success_count": 1}
                for _ in range(4)
            ],
        )
    assert controller.frontier_level == 2
    assert controller.promotion_counter == 1
    assert report["progressive"]["frontier_level"] == 2

    for step in range(21, 41):
        report = controller.observe_initial_groups(
            step=step,
            groups=[
                {"length_bin": 2, "success_count": 1}
                for _ in range(4)
            ]
            + [
                {"length_bin": 3, "success_count": 1}
                for _ in range(4)
            ],
        )
    assert controller.frontier_level == 3
    assert report["progressive"]["frontier_level_before"] == 2
    assert report["progressive"]["frontier_level"] == 3
    assert controller.cooldown_until == 60


def test_progressive_hard_slot_increases_and_rolls_back_with_hysteresis(
    tmp_path,
):
    controller = _make_controller(
        tmp_path, seed=10, sampling_mode="progressive_v3"
    )
    controller.frontier_level = 4
    controller.progressive_last_report = {
        "probe_bin": 3,
        "probe_reason": "upper_boundary_consolidate_previous",
        "bins": [],
    }

    for step in range(1, 41):
        report = controller.observe_initial_groups(
            step=step,
            groups=[
                {"length_bin": 4, "success_count": 3}
                for _ in range(8)
            ],
        )
    assert controller.frontier_slots == 3
    assert report["frontier_slots"] == 3
    assert report["progressive"]["frontier_slots_before"] == 2
    assert report["progressive"]["frontier_slots"] == 3

    _, metadata = controller.sample_batch(step=41)
    assert metadata["roles"].count("uniform") == 4
    assert metadata["roles"].count(
        "progressive_frontier_hard_extra_1"
    ) == 1

    for step in range(41, 81):
        report = controller.observe_initial_groups(
            step=step,
            groups=[
                {"length_bin": 4, "success_count": 0}
                for _ in range(8)
            ],
        )
    assert controller.frontier_slots == 2
    assert report["frontier_slots"] == 2
    assert report["progressive"]["frontier_slots_before"] == 3
    assert report["progressive"]["frontier_slots"] == 2


def _progressive31_observations():
    # Constant per-bin expansion values make bootstrap decisions exact. B1
    # has the best conservative LCB, while B3 has the best globally harder
    # readiness-times-token-efficiency score.
    specs = {
        0: (0.184, 1000),
        1: (0.250, 1000),
        2: (0.210, 1167),
        3: (0.237, 1129),
        4: (0.236, 1311),
    }
    observations = []
    episode_id = 1
    for length_bin, (e_expand, sampled_tokens) in specs.items():
        for offset in range(20):
            actor_tokens = 1000
            observations.append(
                {
                    "step": 231 + offset,
                    "episode_id": episode_id,
                    "frontier_role": "uniform",
                    "length_bin": length_bin,
                    "success_count": 1,
                    "g_all": 0.75,
                    "g_acq": 0.75,
                    "e_expand": e_expand,
                    "e_expand_numerator": e_expand * actor_tokens,
                    "actor_tokens": actor_tokens,
                    "sampled_tokens": sampled_tokens,
                    "simulator_actions": 100 + 20 * length_bin,
                    "reward_std": 1.0,
                }
            )
            episode_id += 1
    return observations


def _progressive31_group(length_bin, e_expand, sampled_tokens=1000):
    return {
        "length_bin": length_bin,
        "success_count": 1,
        "g_all": 0.75,
        "g_acq": 0.75,
        "e_expand": e_expand,
        "e_expand_numerator": e_expand * 1000,
        "actor_tokens": 1000,
        "sampled_tokens": sampled_tokens,
        "simulator_actions": 100 + 20 * length_bin,
        "reward_std": 1.0,
    }


def test_progressive31_conservative_main_global_probe_and_exact_resume(
    tmp_path,
):
    controller = _make_controller(
        tmp_path, seed=2026, sampling_mode="progressive_v3_1"
    )
    report = controller.initialize_progressive_state(
        step=250,
        observations=_progressive31_observations(),
    )
    assert report["frontier_level"] == 1
    assert report["probe_bin"] == 3
    assert report["probe_score"] >= 0.75
    assert report["promotion_counter"] == 1
    assert report["frontier_slots"] == 2

    state = controller.state_dict()
    expected_indices, expected_metadata = controller.sample_batch(step=251)
    restored = _make_controller(
        tmp_path, seed=2026, sampling_mode="progressive_v3_1"
    )
    restored.load_state_dict(state)
    actual_indices, actual_metadata = restored.sample_batch(step=251)
    assert actual_indices == expected_indices
    assert actual_metadata == expected_metadata
    assert actual_metadata["roles"].count("uniform") == 5
    assert actual_metadata["roles"].count(
        "progressive_frontier_main"
    ) == 1
    assert actual_metadata["roles"].count(
        "progressive_frontier_probe"
    ) == 1
    assert actual_metadata["roles"].count(
        "coverage_exploration"
    ) == 1
    assert actual_metadata["progressive"]["actual_main_bin"] == 1
    assert actual_metadata["progressive"]["actual_probe_bin"] == 3


def test_progressive31_ucb_trap_cannot_become_main(tmp_path):
    observations = _progressive31_observations()
    b4_index = 0
    for observation in observations:
        if observation["length_bin"] != 4:
            continue
        value = 0.0 if b4_index % 2 == 0 else 0.60
        observation["e_expand"] = value
        observation["e_expand_numerator"] = value * 1000
        b4_index += 1
    controller = _make_controller(
        tmp_path, seed=13, sampling_mode="progressive_v3_1"
    )
    report = controller.initialize_progressive_state(
        step=250,
        observations=observations,
    )
    b4 = report["bins"][4]
    assert b4["e_expand_ucb"] > report["bins"][1]["e_expand_lcb"]
    assert report["frontier_level"] == 1


def test_progressive31_cross_bin_probe_promotes_main_only_one_bin(
    tmp_path,
):
    controller = _make_controller(
        tmp_path, seed=17, sampling_mode="progressive_v3_1"
    )
    report = controller.initialize_progressive_state(
        step=250,
        observations=_progressive31_observations(),
    )
    assert report["frontier_level"] == 1
    assert report["probe_bin"] == 3
    for step in range(251, 271):
        report = controller.observe_initial_groups(
            step=step,
            groups=[
                _progressive31_group(1, 0.250)
                for _ in range(4)
            ]
            + [
                _progressive31_group(3, 0.237, 1129)
                for _ in range(4)
            ],
        )
    assert report["controlled"]
    assert report["progressive"]["controller_move"] == "promote_one_bin"
    assert report["progressive"]["frontier_level_before"] == 1
    assert report["progressive"]["frontier_level"] == 2
    assert controller.frontier_level == 2


def test_progressive31_never_enables_a_third_frontier_slot(tmp_path):
    controller = _make_controller(
        tmp_path, seed=19, sampling_mode="progressive_v3_1"
    )
    controller.initialize_progressive_state(
        step=250,
        observations=_progressive31_observations(),
    )
    for step in range(251, 291):
        report = controller.observe_initial_groups(
            step=step,
            groups=[
                _progressive31_group(1, 0.250)
                for _ in range(8)
            ],
        )
        assert controller.frontier_slots == 2
        assert report["frontier_slots"] == 2
    _, metadata = controller.sample_batch(step=291)
    assert metadata["roles"].count("uniform") == 5
    assert not any(
        role.startswith("progressive_frontier_hard_extra")
        for role in metadata["roles"]
    )


def test_pac_progress_and_completion_use_independent_evidence(tmp_path):
    controller = _make_controller(
        tmp_path, seed=23, sampling_mode="pac_v1"
    )
    report = None
    for step in range(1, 22):
        groups = []
        for offset in range(4):
            groups.append(
                {
                    "episode_id": step * 100 + offset,
                    "frontier_role": "uniform",
                    "length_bin": 0,
                    "success_count": 0,
                    "e_expand": 0.0,
                    "e_expand_numerator": 0.0,
                    "actor_tokens": 0.0,
                    "sampled_tokens": 800.0,
                    "simulator_actions": 80.0,
                    "oracle_success_count": 3.0,
                    "completion_failure_count": 3.0,
                }
            )
        for offset in range(4):
            groups.append(
                {
                    "episode_id": step * 100 + 10 + offset,
                    "frontier_role": "uniform",
                    "length_bin": 2,
                    "success_count": 2,
                    "e_expand": 0.4,
                    "e_expand_numerator": 40.0,
                    "actor_tokens": 100.0,
                    "sampled_tokens": 1000.0,
                    "simulator_actions": 100.0,
                    "oracle_success_count": 2.0,
                    "completion_failure_count": 0.0,
                }
            )
        report = controller.observe_initial_groups(step=step, groups=groups)

    assert report["controlled"]
    assert report["pac"]["progress_bin"] == 2
    # B0 has no mixed groups and therefore no expansion signal, but its
    # oracle-success/task-failure evidence must still control the regression
    # slot instead of being filtered out by the progress criterion.
    assert report["pac"]["regression_bin"] == 0
    assert 0 not in report["pac"]["progress_evidence_bins"]
    assert 0 in report["pac"]["regression_evidence_bins"]

    _, metadata = controller.sample_batch(step=22)
    assert metadata["roles"].count("uniform") == 6
    assert metadata["roles"].count("pac_progress_frontier") == 1
    assert (
        metadata["roles"].count(
            "pac_behavioral_regression_completion"
        )
        == 1
    )


def _completion_info(*, success=False, replayed=False):
    return {
        "task_success": success,
        "sample_state_type": "normal",
        "split": "train",
        "episode_id": 17,
        "data_source": "r2r",
        "instruction": "enter the room and stop",
        "replay_history_actions": ["forward"] if replayed else [],
        "rollout_start_distance": 8.0,
        "distance_to_goal": 5.0,
        "step_budget": 20,
        "turn_budget": 10,
        "replay_trace": [
            {"state_key": "s0", "model_observation_sha256": "h0"}
        ],
        "gen_traj": [
            {
                "extracted_actions": ["forward"],
                "done": False,
                "distance_to_goal": 4.0,
                "response": "a",
                "physical_state_signature": {
                    "state_key": "s1",
                    "model_observation_sha256": "h1",
                },
            },
            {
                "extracted_actions": ["forward", "left"],
                "done": False,
                "distance_to_goal": 2.8,
                "response": "b",
                "physical_state_signature": {
                    "state_key": "s2",
                    "model_observation_sha256": "h2",
                },
            },
            {
                "extracted_actions": ["forward"],
                "done": False,
                "distance_to_goal": 1.0,
                "response": "c",
                "physical_state_signature": {
                    "state_key": "s3",
                    "model_observation_sha256": "h3",
                },
            },
        ],
    }


def test_goal_completion_uses_first_entry_and_never_recursive_replay():
    candidate = goal_completion_candidate_from_info(
        _completion_info(),
        source_step=251,
        source_rollout_index=0,
    )
    assert candidate is not None
    assert candidate["state_type"] == "goal_completion"
    assert candidate["best_distance"] == 2.8
    assert candidate["best_action_count"] == 3
    assert candidate["best_turn"] == 2
    assert candidate["expected_replay_trace"][-1]["state_key"] == "s2"
    assert candidate["remaining_action_budget"] == 17
    assert (
        goal_completion_candidate_from_info(
            _completion_info(replayed=True),
            source_step=251,
            source_rollout_index=0,
        )
        is None
    )


def test_goal_completion_selects_at_most_one_candidate_per_group():
    infos = [_completion_info() for _ in range(4)]
    infos[1]["episode_id"] = 18
    infos[1]["gen_traj"][1]["physical_state_signature"]["state_key"] = "other"
    selected = select_goal_completion_group_candidates(
        infos,
        [False, False, True, True],
        rollout_n=4,
        source_step=251,
    )
    assert list(selected) == [0]
    assert selected[0]["source_rollout_index"] == 0


def _amr_bundle(candidate_id="candidate"):
    return {
        "candidate": {
            "candidate_id": candidate_id,
            "source_training_step": 1,
        },
        "prompt_batch": {"input_ids": "placeholder"},
    }


def test_amr_delays_recycles_once_and_restores_state():
    buffer = AdaptiveMaturationReplayBuffer(capacity=8, seed=11)
    assert buffer.add_fresh(_amr_bundle(), current_step=1)
    assert buffer.pop_mature(current_step=2) is None
    first = buffer.pop_mature(current_step=3)
    assert first is not None
    assert first["candidate"]["scheduled_pool"] == "fresh"
    buffer.record_result(first, current_step=3, success_count=0)
    assert buffer.pop_mature(current_step=5) is None

    state = buffer.state_dict()
    restored = AdaptiveMaturationReplayBuffer(capacity=8, seed=11)
    restored.load_state_dict(state)
    second = restored.pop_mature(current_step=6)
    assert second is not None
    assert second["candidate"]["scheduled_pool"] == "recycled"
    restored.record_result(second, current_step=6, success_count=2)
    assert len(restored) == 0
    assert restored.stats()["consumed"] == 1
