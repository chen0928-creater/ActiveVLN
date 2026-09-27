import unittest

from verl.utils.checkpoint.best_checkpoint import (
    build_best_state,
    metric_is_better,
)


class BestCheckpointTest(unittest.TestCase):
    def test_primary_metric_wins(self):
        best = {
            "primary_value": 0.40,
            "tie_break_value": 6.0,
        }
        self.assertTrue(
            metric_is_better(
                metrics={
                    "val/nav/sr": 0.41,
                    "val/nav/distance_to_goal/mean": 6.5,
                },
                best_state=best,
                primary_key="val/nav/sr",
                primary_mode="max",
                tie_break_key="val/nav/distance_to_goal/mean",
                tie_break_mode="min",
            )
        )

    def test_lower_distance_breaks_sr_tie(self):
        best = {
            "primary_value": 0.40,
            "tie_break_value": 6.0,
        }
        self.assertTrue(
            metric_is_better(
                metrics={
                    "val/nav/sr": 0.40,
                    "val/nav/distance_to_goal/mean": 5.9,
                },
                best_state=best,
                primary_key="val/nav/sr",
                primary_mode="max",
                tie_break_key="val/nav/distance_to_goal/mean",
                tie_break_mode="min",
            )
        )

    def test_builds_serializable_state(self):
        state = build_best_state(
            step=50,
            metrics={
                "val/nav/sr": 0.42,
                "val/nav/distance_to_goal/mean": 5.8,
            },
            primary_key="val/nav/sr",
            primary_mode="max",
            tie_break_key="val/nav/distance_to_goal/mean",
            tie_break_mode="min",
        )
        self.assertEqual(state["step"], 50)
        self.assertEqual(state["primary_value"], 0.42)
        self.assertEqual(state["tie_break_value"], 5.8)
        self.assertEqual(state["validation_metrics"]["val/nav/sr"], 0.42)


if __name__ == "__main__":
    unittest.main()
