import importlib.util
import math
from pathlib import Path
import unittest


MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "verl"
    / "workers"
    / "agent"
    / "recovery_sampling.py"
)
SPEC = importlib.util.spec_from_file_location("recovery_sampling", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
evaluate_recoverable_drift = MODULE.evaluate_recoverable_drift
compute_local_recovery_bonus = MODULE.compute_local_recovery_bonus
compute_regret_reduction_bonus = MODULE.compute_regret_reduction_bonus
compute_recovery_priority = MODULE.compute_recovery_priority
select_recovery_candidates = MODULE.select_recovery_candidates
infer_compact_navigation_state = MODULE.infer_compact_navigation_state
format_navigation_state_token = MODULE.format_navigation_state_token
evaluate_state_guided_hard_state = MODULE.evaluate_state_guided_hard_state
evaluate_state_action_consistency = MODULE.evaluate_state_action_consistency
compute_counterfactual_suffix_score = MODULE.compute_counterfactual_suffix_score
compute_counterfactual_preference_signal = MODULE.compute_counterfactual_preference_signal
parse_predicted_navigation_state = MODULE.parse_predicted_navigation_state
format_state_action_target = MODULE.format_state_action_target
score_predicted_navigation_state = MODULE.score_predicted_navigation_state
compute_suffix_credit_weights = MODULE.compute_suffix_credit_weights
from vlnce_server.utils.semantic_progress import (
    attach_clause_label,
    split_instruction_into_subgoals,
)


class RecoverableDriftTest(unittest.TestCase):
    def test_triggers_for_progress_then_regression(self):
        decision = evaluate_recoverable_drift(
            task_success=False,
            start_distance=10.0,
            best_distance=7.0,
            final_distance=9.0,
            best_step=4,
            final_step=8,
        )

        self.assertTrue(decision.triggered)
        self.assertTrue(math.isclose(decision.progress_gain, 3.0))
        self.assertTrue(math.isclose(decision.regression, 2.0))
        self.assertEqual(decision.steps_after_best, 4)

    def test_rejects_non_recovery_cases(self):
        cases = [
            ({"task_success": True}, "failed"),
            ({"best_distance": 9.4}, "has_real_progress"),
            ({"final_distance": 8.0}, "has_regression"),
            ({"final_step": 5}, "has_suffix"),
            ({"best_distance": 2.8, "final_distance": 6.0}, "not_stop_case"),
        ]
        for kwargs, failed_condition in cases:
            with self.subTest(failed_condition=failed_condition):
                inputs = {
                    "task_success": False,
                    "start_distance": 10.0,
                    "best_distance": 7.0,
                    "final_distance": 9.0,
                    "best_step": 4,
                    "final_step": 8,
                }
                inputs.update(kwargs)

                decision = evaluate_recoverable_drift(**inputs)

                self.assertFalse(decision.triggered)
                self.assertFalse(getattr(decision, failed_condition))

    def test_rejects_non_finite_distance(self):
        with self.assertRaisesRegex(ValueError, "must be finite"):
            evaluate_recoverable_drift(
                task_success=False,
                start_distance=10.0,
                best_distance=float("inf"),
                final_distance=9.0,
                best_step=4,
                final_step=8,
            )

    def test_regression_threshold_scales_with_start_distance(self):
        decision = evaluate_recoverable_drift(
            task_success=False,
            start_distance=20.0,
            best_distance=15.0,
            final_distance=18.0,
            best_step=4,
            final_step=8,
        )

        self.assertFalse(decision.triggered)
        self.assertTrue(math.isclose(decision.regression_threshold, 4.0))

    def test_local_recovery_bonus_is_small_and_requires_real_improvement(self):
        self.assertEqual(
            compute_local_recovery_bonus(
                branch_start_distance=8.0,
                branch_final_distance=7.7,
            ),
            0.0,
        )
        self.assertTrue(
            math.isclose(
                compute_local_recovery_bonus(
                    branch_start_distance=8.0,
                    branch_final_distance=7.0,
                ),
                0.5,
            )
        )
        self.assertEqual(
            compute_local_recovery_bonus(
                branch_start_distance=8.0,
                branch_final_distance=4.0,
            ),
            1.0,
        )

    def test_regret_reduction_bonus_accepts_better_failure_suffix(self):
        self.assertEqual(
            compute_regret_reduction_bonus(
                branch_start_distance=7.4,
                original_final_distance=10.7,
                branch_final_distance=8.4,
            ),
            0.5,
        )
        self.assertEqual(
            compute_regret_reduction_bonus(
                branch_start_distance=7.4,
                original_final_distance=10.7,
                branch_final_distance=9.0,
            ),
            0.0,
        )
        self.assertEqual(
            compute_regret_reduction_bonus(
                branch_start_distance=7.4,
                original_final_distance=10.7,
                branch_final_distance=10.4,
            ),
            0.0,
        )

    def test_recovery_priority_requires_both_progress_and_regression(self):
        balanced = {"progress_gain": 3.0, "regression": 2.0}
        weak_regression = {"progress_gain": 8.0, "regression": 0.5}
        self.assertGreater(
            compute_recovery_priority(balanced),
            compute_recovery_priority(weak_regression),
        )

    def test_selects_bounded_candidates_per_grpo_group(self):
        decisions = [
            {"progress_gain": 2.0, "regression": 2.0},
            {"progress_gain": 4.0, "regression": 3.0},
            {"progress_gain": 3.0, "regression": 2.5},
            {"progress_gain": 2.0, "regression": 1.8},
            {"progress_gain": 1.5, "regression": 1.6},
            {"progress_gain": 4.0, "regression": 4.0},
            {"progress_gain": 2.0, "regression": 2.2},
            {"progress_gain": 1.8, "regression": 1.7},
        ]
        selected = select_recovery_candidates(
            candidate_indices=range(8),
            decisions=decisions,
            rollout_n=4,
            max_branches_per_group=2,
        )
        self.assertEqual(selected, [1, 2, 5, 6])

    def test_compact_navigation_state_uses_route_projection(self):
        state = infer_compact_navigation_state(
            current_position=[1.0, 0.0, 0.1],
            gt_locations=[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
            ],
            distance_to_goal=4.0,
            current_heading=0.0,
        )

        self.assertEqual(state.progress_bucket, "P1")
        self.assertEqual(state.route_offset, "on_route")
        self.assertEqual(state.stop_readiness, "stop_no")
        self.assertIn(state.target_direction, {"front", "left", "right", "back"})
        self.assertIn("progress=P1", format_navigation_state_token(state.to_dict()))

    def test_state_guided_hard_state_detects_stagnation_and_offset(self):
        decision = evaluate_state_guided_hard_state(
            navigation_state={
                "progress_ratio": 0.25,
                "route_offset": "off_route",
                "target_direction": "left",
                "stop_readiness": "stop_no",
            },
            actions=["turn right 30 degrees"],
            previous_distance=8.0,
            current_distance=7.9,
            previous_progress=0.25,
            current_progress=0.25,
            best_distance=7.0,
            current_step=5,
        )

        self.assertTrue(decision.triggered)
        self.assertGreaterEqual(decision.route_offset_risk, 1.0)
        self.assertGreater(decision.direction_mismatch, 0.0)

    def test_counterfactual_suffix_score_rewards_better_recovery(self):
        original = compute_counterfactual_suffix_score(
            start_distance=8.0,
            final_distance=9.0,
            start_state={"route_offset_m": 1.8, "progress_ratio": 0.4},
            final_state={"route_offset_m": 2.2, "progress_ratio": 0.4, "stop_readiness": "stop_no"},
            task_success=False,
            end_reason="stopped but goal not reached.",
            horizon_steps=5,
        )
        recovered = compute_counterfactual_suffix_score(
            start_distance=8.0,
            final_distance=6.0,
            start_state={"route_offset_m": 1.8, "progress_ratio": 0.4},
            final_state={"route_offset_m": 0.7, "progress_ratio": 0.55, "stop_readiness": "stop_no"},
            task_success=False,
            end_reason="",
            horizon_steps=5,
        )

        self.assertGreater(recovered.total, original.total)

    def test_counterfactual_preference_signal_requires_margin(self):
        weak = compute_counterfactual_preference_signal(
            original_score=1.0,
            recovery_score=1.05,
            min_margin=0.1,
            scale=0.5,
            normalization=2.0,
            clip_value=1.0,
        )
        strong = compute_counterfactual_preference_signal(
            original_score=1.0,
            recovery_score=3.5,
            min_margin=0.1,
            scale=0.5,
            normalization=2.0,
            clip_value=1.0,
            negative_scale=0.25,
        )

        self.assertFalse(weak.triggered)
        self.assertEqual(weak.branch_advantage, 0.0)
        self.assertTrue(strong.triggered)
        self.assertEqual(strong.branch_advantage, 0.5)
        self.assertEqual(strong.original_penalty, 0.125)

    def test_predicted_navigation_state_parser_and_score(self):
        predicted = parse_predicted_navigation_state(
            "[STATE] progress=P2 route_offset=slightly_off "
            "target_direction=right stop_readiness=stop_no\n"
            "[ACTION] turn right 30 degrees<|im_end|>"
        )
        score = score_predicted_navigation_state(
            predicted_state=predicted,
            oracle_state={
                "progress_bucket": "P2",
                "route_offset": "slightly_off",
                "target_direction": "right",
                "stop_readiness": "stop_no",
            },
            reward_scale=0.2,
        )

        self.assertTrue(predicted["valid"])
        self.assertTrue(score.valid)
        self.assertEqual(score.accuracy, 1.0)
        self.assertEqual(score.aux_reward, 0.2)

    def test_state_action_target_round_trips_through_parser(self):
        target = format_state_action_target(
            oracle_state={
                "progress_bucket": "P3",
                "route_offset": "on_route",
                "target_direction": "front",
                "stop_readiness": "stop_no",
            },
            actions=["move forward 25cm", "turn right 15 degrees"],
            action_sep=",",
        )
        predicted = parse_predicted_navigation_state(target)

        self.assertIn("[ACTION] move forward 25cm, turn right 15 degrees", target)
        self.assertTrue(target.endswith("<|im_end|>"))
        self.assertTrue(predicted["valid"])
        self.assertEqual(predicted["progress_bucket"], "P3")
        self.assertEqual(predicted["route_offset"], "on_route")
        self.assertEqual(predicted["target_direction"], "front")
        self.assertEqual(predicted["stop_readiness"], "stop_no")

    def test_clause_state_target_round_trips_through_parser(self):
        target = format_state_action_target(
            oracle_state={
                "clause_idx": 1,
                "num_clauses": 3,
                "progress_bucket": "P2",
                "route_offset": "on_route",
                "target_direction": "right",
                "stop_readiness": "stop_no",
            },
            actions=["turn right 30 degrees"],
            action_sep=",",
            use_clause_state=True,
        )
        predicted = parse_predicted_navigation_state(target)
        score = score_predicted_navigation_state(
            predicted_state=predicted,
            oracle_state={
                "clause_idx": 1,
                "num_clauses": 3,
                "progress_bucket": "P2",
                "route_offset": "on_route",
                "target_direction": "right",
                "stop_readiness": "stop_no",
            },
            reward_scale=0.2,
        )

        self.assertIn("clause=1/3", target)
        self.assertTrue(predicted["valid"])
        self.assertTrue(predicted["clause_valid"])
        self.assertEqual(predicted["clause_idx"], 1)
        self.assertEqual(predicted["num_clauses"], 3)
        self.assertEqual(score.clause_correct, 1.0)
        self.assertEqual(score.accuracy, 1.0)

    def test_subgoal_splitter_and_clause_label_are_instruction_only(self):
        subgoals = split_instruction_into_subgoals(
            "Go down the hallway, turn right near the table, and stop by the doorway."
        )
        state = attach_clause_label({"progress_ratio": 0.45}, subgoals)

        self.assertGreaterEqual(len(subgoals), 3)
        self.assertEqual(state["num_clauses"], len(subgoals))
        self.assertTrue(0 <= state["clause_idx"] < state["num_clauses"])

    def test_state_action_consistency_penalizes_premature_stop(self):
        score = evaluate_state_action_consistency(
            predicted_state={
                "clause_idx": 0,
                "num_clauses": 3,
                "target_direction": "front",
                "stop_readiness": "stop_no",
            },
            actions=["stop"],
            scale=0.1,
            clause_mono_scale=0.05,
        )

        self.assertEqual(score.wrong_stop_by_stop_readiness, 1.0)
        self.assertEqual(score.premature_stop_by_clause, 1.0)
        self.assertLess(score.reward, 0.0)

    def test_counterfactual_suffix_score_uses_semantic_progress_gain(self):
        original = compute_counterfactual_suffix_score(
            start_distance=8.0,
            final_distance=7.5,
            start_state={"clause_idx": 1, "num_clauses": 4},
            final_state={"clause_idx": 1, "num_clauses": 4},
            semantic_progress_weight=0.2,
        )
        recovered = compute_counterfactual_suffix_score(
            start_distance=8.0,
            final_distance=7.5,
            start_state={"clause_idx": 1, "num_clauses": 4},
            final_state={"clause_idx": 2, "num_clauses": 4},
            semantic_progress_weight=0.2,
        )

        self.assertEqual(original.semantic_progress_gain, 0.0)
        self.assertEqual(recovered.semantic_progress_gain, 1.0)
        self.assertGreater(recovered.total, original.total)

    def test_invalid_predicted_navigation_state_gets_small_penalty(self):
        predicted = parse_predicted_navigation_state("[STATE] progress=P9\n[ACTION] stop")
        score = score_predicted_navigation_state(
            predicted_state=predicted,
            oracle_state={
                "progress_bucket": "P1",
                "route_offset": "on_route",
                "target_direction": "front",
                "stop_readiness": "stop_no",
            },
            invalid_penalty=0.07,
        )

        self.assertFalse(predicted["valid"])
        self.assertFalse(score.valid)
        self.assertEqual(score.aux_reward, -0.07)

    def test_suffix_credit_weights_decay_and_normalize(self):
        weights = compute_suffix_credit_weights(3, decay=0.5, normalize=True)

        self.assertTrue(math.isclose(sum(weights), 1.0))
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])


if __name__ == "__main__":
    unittest.main()
