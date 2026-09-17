from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import uuid
from collections import OrderedDict

import pandas as pd
import torch

from tools.rbs.length_frontier import (
    PROGRESSIVE_GROUP_WEIGHTS,
    progressive_group_score,
)


LEGACY_SCHEMA = "activevln.length_frontier.v1"
PROGRESSIVE_SCHEMA = "activevln.length_frontier.v3"
PROGRESSIVE31_SCHEMA = "activevln.length_frontier.v3.1"


def _rollout_groups(row: dict) -> list[dict]:
    infos = list(row.get("info", []))
    if len(infos) != 32:
        raise RuntimeError(
            f"step {row.get('step')} must contain 32 rollout infos, "
            f"got {len(infos)}"
        )
    grouped: OrderedDict[int, list[dict]] = OrderedDict()
    for info in infos:
        episode_id = int(info["initial_normal_episode_id"])
        grouped.setdefault(episode_id, []).append(info)
    if len(grouped) != 8 or any(
        len(values) != 4 for values in grouped.values()
    ):
        raise RuntimeError(
            "initial groups must contain eight unique episodes with four "
            f"branches each at step={row.get('step')}"
        )

    groups = []
    for episode_id, branch_rows in grouped.items():
        metadata = {
            (
                int(info["initial_normal_length_bin"]),
                int(info["initial_normal_group_success_count"]),
                str(info["initial_normal_frontier_role"]),
            )
            for info in branch_rows
        }
        if len(metadata) != 1:
            raise RuntimeError(
                "initial metadata differs across branches at "
                f"step={row.get('step')}, episode={episode_id}"
            )
        length_bin, success_count, role = metadata.pop()
        sampled_tokens = sum(
            int(
                info.get(
                    "total_sampled_policy_tokens",
                    info.get("policy_loss_tokens", 0),
                )
            )
            for info in branch_rows
        )
        simulator_actions = sum(
            int(info.get("discarded_simulator_actions", 0))
            + int(info.get("env_local_step", 0))
            + len(info.get("replay_history_actions", []))
            for info in branch_rows
        )
        groups.append(
            {
                "step": int(row["step"]),
                "episode_id": episode_id,
                "frontier_role": role,
                "length_bin": length_bin,
                "success_count": success_count,
                "sampled_tokens": sampled_tokens,
                "simulator_actions": simulator_actions,
            }
        )
    return groups


def _progressive_config(sampling_mode: str) -> dict:
    config = {
        "history_steps": 50,
        "min_groups": 20,
        "min_mixed_groups": 5,
        "bootstrap_samples": 1000,
        "ci_lower": 0.10,
        "ci_upper": 0.90,
        "promotion_windows": 2,
        "rollback_windows": 3,
        "cooldown_steps": 20,
        "hard_slot_r_high": 0.50,
        "hard_slot_r_low": 0.45,
        "hard_slot_tail_margin": 0.03,
        "hard_slot_windows": 2,
        "group_weights": list(PROGRESSIVE_GROUP_WEIGHTS),
    }
    if sampling_mode == "progressive_v3_1":
        config.update(
            {
                "signal": "successful_positive_advantage_squared",
                "probe_scope": "all_harder_bins",
                "probe_ratio": 0.80,
                "probe_probability": 0.80,
                "probe_score_threshold": 0.75,
                "transition_lcb_ratio": 0.70,
                "rollback_ratio": 0.70,
                "rollback_probability": 0.20,
                "fixed_frontier_slots": 2,
            }
        )
    return config


def migrate(
    *,
    source_state: pathlib.Path,
    rollout_jsonl: pathlib.Path,
    metrics_parquet: pathlib.Path,
    output_state: pathlib.Path,
    history_start: int,
    history_end: int,
    window_start: int,
    sampling_mode: str = "progressive_v3",
) -> dict:
    if sampling_mode not in {"progressive_v3", "progressive_v3_1"}:
        raise ValueError(f"unsupported progressive mode: {sampling_mode}")
    state = torch.load(source_state, map_location="cpu", weights_only=False)
    if state.get("schema_version") != LEGACY_SCHEMA:
        raise RuntimeError(
            f"expected {LEGACY_SCHEMA}, got {state.get('schema_version')}"
        )

    rows: dict[int, list[dict]] = {}
    with rollout_jsonl.open() as handle:
        for line in handle:
            row = json.loads(line)
            step = int(row.get("step", -1))
            if history_start <= step <= history_end:
                if step in rows:
                    raise RuntimeError(f"duplicate rollout row for step {step}")
                rows[step] = _rollout_groups(row)
    expected_steps = set(range(history_start, history_end + 1))
    if set(rows) != expected_steps:
        raise RuntimeError(
            "incomplete migration rollout history: "
            f"missing={sorted(expected_steps - set(rows))}"
        )

    metrics = pd.read_parquet(metrics_parquet)
    required_columns = {
        "step",
        "group_type",
        "K",
        "actor_effective_tokens",
        "reward_std",
        "advantage_squared_token_mass",
        "source_length_bin",
        "source_episode_id",
    }
    if sampling_mode == "progressive_v3_1":
        required_columns.update(
            {
                "branch_successes_json",
                "branch_policy_tokens_json",
                "branch_advantages_json",
            }
        )
    missing_columns = required_columns - set(metrics.columns)
    if missing_columns:
        raise RuntimeError(
            f"metrics parquet lacks columns: {sorted(missing_columns)}"
        )
    metrics = metrics[
        metrics["step"].between(history_start, history_end)
    ].copy()
    if len(metrics) != len(expected_steps) * 8:
        raise RuntimeError(
            f"expected {len(expected_steps) * 8} group metrics, "
            f"got {len(metrics)}"
        )
    metrics_per_step = metrics.groupby("step").size().to_dict()
    bad_step_sizes = {
        int(step): int(count)
        for step, count in metrics_per_step.items()
        if int(count) != 8
    }
    if bad_step_sizes:
        raise RuntimeError(
            f"each historical step must have eight final groups: {bad_step_sizes}"
        )
    # A normal initial K>0 group is retained and can be matched exactly by
    # episode ID. Initial 0/4 groups are replaced by retry/AMR groups, so the
    # final metric row may have a different source episode and must not be
    # attached to the failed initial group.
    initial_metric_rows = {}
    for _, metric in metrics.iterrows():
        if str(metric["group_type"]) != "initial_accepted":
            continue
        key = (int(metric["step"]), int(metric["source_episode_id"]))
        if key in initial_metric_rows:
            raise RuntimeError(f"duplicate initial group metric: {key}")
        initial_metric_rows[key] = metric

    alpha = [[1.0] * 5 for _ in range(5)]
    frontier_visits = [0] * 5
    observations = []
    for step in sorted(rows):
        for group in rows[step]:
            length_bin = int(group["length_bin"])
            success_count = int(group["success_count"])
            alpha[length_bin][success_count] += 1.0
            if str(group["frontier_role"]) == "frontier":
                frontier_visits[length_bin] += 1

            key = (step, int(group["episode_id"]))
            actor_tokens = 0.0
            g_all = 0.0
            e_expand = 0.0
            e_expand_numerator = 0.0
            reward_std = 0.0
            if success_count > 0:
                if key not in initial_metric_rows:
                    raise RuntimeError(
                        f"missing retained initial group metric: {key}"
                    )
                metric = initial_metric_rows.pop(key)
                if int(metric["source_length_bin"]) != length_bin:
                    raise RuntimeError(
                        f"length-bin mismatch for {key}: "
                        f"{metric['source_length_bin']} != {length_bin}"
                    )
                if int(metric["K"]) != success_count:
                    raise RuntimeError(
                        f"initial K mismatch for {key}: "
                        f"{metric['K']} != {success_count}"
                    )
                actor_tokens = float(metric["actor_effective_tokens"])
                if actor_tokens <= 0:
                    raise RuntimeError(
                        f"accepted initial group has no actor tokens: {key}"
                    )
                g_all = float(
                    metric["advantage_squared_token_mass"]
                ) / actor_tokens
                reward_std = max(0.0, float(metric["reward_std"]))
                if sampling_mode == "progressive_v3_1":
                    successes = [
                        bool(value)
                        for value in json.loads(
                            metric["branch_successes_json"]
                        )
                    ]
                    tokens = [
                        int(value)
                        for value in json.loads(
                            metric["branch_policy_tokens_json"]
                        )
                    ]
                    advantages = [
                        float(value)
                        for value in json.loads(
                            metric["branch_advantages_json"]
                        )
                    ]
                    if not (
                        len(successes)
                        == len(tokens)
                        == len(advantages)
                        == 4
                        and sum(successes) == success_count
                    ):
                        raise RuntimeError(
                            f"invalid branch expansion metadata for {key}"
                        )
                    if sum(tokens) != int(actor_tokens):
                        raise RuntimeError(
                            "branch policy-token mass mismatch for "
                            f"{key}: {sum(tokens)} != {actor_tokens}"
                        )
                    if 0 < success_count < 4:
                        e_expand_numerator = sum(
                            token * max(advantage, 0.0) ** 2
                            for success, token, advantage in zip(
                                successes, tokens, advantages
                            )
                            if success
                        )
                        e_expand = (
                            e_expand_numerator / actor_tokens
                        )
            g_acq = g_all if 0 < success_count < 4 else 0.0
            observations.append(
                {
                    **group,
                    "progress_score": progressive_group_score(
                        success_count
                    ),
                    "g_all": g_all,
                    "g_acq": g_acq,
                    "e_expand": e_expand,
                    "e_expand_numerator": e_expand_numerator,
                    "actor_tokens": actor_tokens,
                    "reward_std": reward_std,
                }
            )
    if initial_metric_rows:
        raise RuntimeError(
            "unmatched retained initial metrics remain: "
            f"{list(initial_metric_rows)[:5]}"
        )

    state["schema_version"] = (
        PROGRESSIVE31_SCHEMA
        if sampling_mode == "progressive_v3_1"
        else PROGRESSIVE_SCHEMA
    )
    state["sampling_mode"] = sampling_mode
    state["alpha"] = alpha
    state["frontier_slots"] = 2
    state["frontier_visit_counts"] = frontier_visits
    state["window_steps"] = [
        {
            "step": step,
            "groups": [
                [
                    int(group["length_bin"]),
                    int(group["success_count"]),
                ]
                for group in rows[step]
            ],
        }
        for step in range(window_start, history_end + 1)
    ]
    state["a_ref"] = None
    state["drift_windows"] = 0
    state["healthy_windows"] = 0
    state["last_control_step"] = history_end
    state["progressive_config"] = _progressive_config(sampling_mode)
    progressive_rng = random.Random(int(state["seed"]) + 1_000_003)
    state["progressive_rng_state"] = progressive_rng.getstate()
    state["progressive_history"] = observations
    # The real controller initializes deterministically during load. This
    # avoids duplicating bootstrap/controller code in the migration utility.
    state["frontier_level"] = None
    state["promotion_counter"] = 0
    state["promotion_probe_bin"] = None
    state["rollback_counter"] = 0
    state["cooldown_until"] = history_end
    state["progressive_last_report"] = None
    state["hard_slot_promotion_counter"] = 0
    state["hard_slot_rollback_counter"] = 0
    state["migration"] = {
        "source_schema": LEGACY_SCHEMA,
        "history_start": history_start,
        "history_end": history_end,
        "window_start": window_start,
        "rollout_jsonl": str(rollout_jsonl),
        "metrics_parquet": str(metrics_parquet),
        "target_sampling_mode": sampling_mode,
        "preserved_fields": [
            "rng_state",
            "bin_visit_counts",
            "bin_cycles",
            "bin_queues",
            "last_sample",
            "control_history",
        ],
    }

    output_state.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_state.with_name(
        f".{output_state.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )
    torch.save(state, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, output_state)
    return {
        "output": str(output_state),
        "sampling_mode": sampling_mode,
        "alpha": alpha,
        "frontier_visit_counts": frontier_visits,
        "history_groups": len(observations),
        "window_steps": len(state["window_steps"]),
        "queue_lengths": [len(queue) for queue in state["bin_queues"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Migrate a protected global-v1 Length Frontier state to "
            "adaptive progressive-v3."
        )
    )
    parser.add_argument("--source-state", required=True, type=pathlib.Path)
    parser.add_argument("--rollout-jsonl", required=True, type=pathlib.Path)
    parser.add_argument("--metrics-parquet", required=True, type=pathlib.Path)
    parser.add_argument("--output-state", required=True, type=pathlib.Path)
    parser.add_argument("--history-start", type=int, default=201)
    parser.add_argument("--history-end", type=int, default=250)
    parser.add_argument("--window-start", type=int, default=231)
    parser.add_argument(
        "--sampling-mode",
        choices=("progressive_v3", "progressive_v3_1"),
        default="progressive_v3",
    )
    args = parser.parse_args()
    if not (
        0 < args.history_start <= args.window_start <= args.history_end
        and args.history_end - args.history_start + 1 == 50
        and args.history_end - args.window_start + 1 == 20
    ):
        raise ValueError(
            "migration requires a 50-step history and 20-step outcome window"
        )
    print(
        json.dumps(
            migrate(
                source_state=args.source_state.resolve(),
                rollout_jsonl=args.rollout_jsonl.resolve(),
                metrics_parquet=args.metrics_parquet.resolve(),
                output_state=args.output_state.resolve(),
                history_start=args.history_start,
                history_end=args.history_end,
                window_start=args.window_start,
                sampling_mode=args.sampling_mode,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
