#!/usr/bin/env python3
"""CPU-only comparison of step-300 and step-350 rollout trajectories.

The rollout JSONL contains training branches, not the 500-episode validation
outcomes.  Validation aggregate distance/episode length are extracted from
the console logs when available; branch-level statistics are reported as a
non-paired training proxy.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import statistics
import sys
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", required=True, type=pathlib.Path)
    parser.add_argument("--train-log", action="append", default=[], type=pathlib.Path)
    parser.add_argument("--steps", nargs=2, type=int, default=[300, 350])
    return parser.parse_args()


def load_effective_rows(path: pathlib.Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[int(row["step"])] = row
    return rows


def numeric_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "std": None}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def branch_stats(infos: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "branches": len(infos),
        "unique_episode_ids": len({info.get("episode_id") for info in infos}),
        "by_outcome": {},
    }
    for label, subset in (
        ("all", infos),
        ("success", [info for info in infos if bool(info.get("task_success"))]),
        ("failure", [info for info in infos if not bool(info.get("task_success"))]),
    ):
        distances = [float(info["distance_to_goal"]) for info in subset]
        lengths = [float(info["env_local_step"]) for info in subset]
        chunks = [float(len(info.get("gen_traj") or [])) for info in subset]
        result["by_outcome"][label] = {
            "distance_to_goal": numeric_stats(distances),
            "trajectory_length_env_actions": numeric_stats(lengths),
            "trajectory_length_model_chunks": numeric_stats(chunks),
            "rbs_branches": sum(bool(info.get("rbs_is_sample")) for info in subset),
            "normal_branches": sum(not bool(info.get("rbs_is_sample")) for info in subset),
        }
    result["success_rate_branch_level"] = sum(
        bool(info.get("task_success")) for info in infos
    ) / len(infos) if infos else None
    return result


def normal_only_stats(infos: list[dict[str, Any]]) -> dict[str, Any]:
    return branch_stats([info for info in infos if not bool(info.get("rbs_is_sample"))])


def validation_aggregate(paths: list[pathlib.Path], steps: list[int]) -> dict[str, Any]:
    metrics: dict[int, dict[str, float]] = collections.defaultdict(dict)
    patterns = {
        "sr": "val/nav/sr",
        "distance_to_goal_mean": "val/nav/distance_to_goal/mean",
        "episode_len_mean": "val/nav/episode_len/mean",
    }
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                step_match = re.search(r"step:(\d+)\s+-", line)
                if not step_match or "val/nav/sr:" not in line:
                    continue
                step = int(step_match.group(1))
                if step not in steps:
                    continue
                for key, pattern in patterns.items():
                    match = re.search(re.escape(pattern) + r":([-+0-9.eE]+)", line)
                    if match:
                        metrics[step][key] = float(match.group(1))
    return {
        str(step): metrics.get(step, {})
        for step in steps
    }


def delta(first: dict[str, Any], second: dict[str, Any], key: str) -> float | None:
    first_value = first.get(key, {}).get("mean") if isinstance(first.get(key), dict) else first.get(key)
    second_value = second.get(key, {}).get("mean") if isinstance(second.get(key), dict) else second.get(key)
    return second_value - first_value if first_value is not None and second_value is not None else None


def main() -> int:
    args = parse_args()
    rows = load_effective_rows(args.rollout)
    first_step, second_step = args.steps
    if first_step not in rows or second_step not in rows:
        raise ValueError(f"missing requested step: {first_step} or {second_step}")
    first_infos = rows[first_step]["info"]
    second_infos = rows[second_step]["info"]
    first = branch_stats(first_infos)
    second = branch_stats(second_infos)
    result = {
        "inputs": {
            "rollout": str(args.rollout.resolve()),
            "train_logs": [str(path.resolve()) for path in args.train_log],
            "steps": [first_step, second_step],
            "distance_field": "info.distance_to_goal (final endpoint distance)",
            "trajectory_length_field": "info.env_local_step (environment actions)",
        },
        "validation_aggregate_same_batch": validation_aggregate(
            args.train_log, [first_step, second_step]
        ),
        "training_rollout_proxy": {
            str(first_step): first,
            str(second_step): second,
            "delta_second_minus_first": {
                "all_distance_to_goal_mean": delta(
                    first["by_outcome"]["all"], second["by_outcome"]["all"], "distance_to_goal"
                ),
                "all_env_action_length_mean": delta(
                    first["by_outcome"]["all"], second["by_outcome"]["all"], "trajectory_length_env_actions"
                ),
                "success_distance_to_goal_mean": delta(
                    first["by_outcome"]["success"], second["by_outcome"]["success"], "distance_to_goal"
                ),
                "success_env_action_length_mean": delta(
                    first["by_outcome"]["success"], second["by_outcome"]["success"], "trajectory_length_env_actions"
                ),
                "failure_distance_to_goal_mean": delta(
                    first["by_outcome"]["failure"], second["by_outcome"]["failure"], "distance_to_goal"
                ),
                "failure_env_action_length_mean": delta(
                    first["by_outcome"]["failure"], second["by_outcome"]["failure"], "trajectory_length_env_actions"
                ),
            },
            "normal_only": {
                str(first_step): normal_only_stats(first_infos),
                str(second_step): normal_only_stats(second_infos),
            },
            "caveat": (
                "The 32 branches at step300 and step350 are different training "
                "episodes (8 source episode ids per step); these means are not a "
                "paired 500-episode validation comparison."
            ),
        },
    }
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
