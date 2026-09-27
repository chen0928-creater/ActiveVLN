#!/usr/bin/env python3
"""CPU-only diagnostics for ActiveVLN online-RBS rollout logs.

The rollout writer logs environment ``info`` after token-length balancing, so
adjacent records are not necessarily members of the same GRPO group.  This
script reconstructs groups from stable provenance fields and refuses to use a
step unless every reconstructed group has exactly ``group_size`` branches.

When a resumed run appended duplicate logical steps to the same JSONL file, the
last occurrence of a step is used.  This matches the effective checkpoint
lineage after a resume from an earlier checkpoint.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import statistics
import sys
from typing import Any, Iterable


STEP_RE = re.compile(r"\bstep:(\d+)\s+-")
ENTROPY_RE = re.compile(r"\bactor/entropy:([-+0-9.eE]+)")
POLICY_TOKENS_RE = re.compile(r"\bcompute/policy_loss_tokens:([-+0-9.eE]+)")
SR_RE = re.compile(r"\bval/nav/sr:([-+0-9.eE]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", required=True, type=pathlib.Path)
    parser.add_argument(
        "--train-log",
        action="append",
        default=[],
        type=pathlib.Path,
        help=(
            "Training log in chronological run order. May be repeated; later "
            "logs overwrite duplicate logical steps after checkpoint resume."
        ),
    )
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--groups-per-step", type=int, default=8)
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--reward-zero-tol", type=float, default=1e-12)
    return parser.parse_args()


def canonical(value: Any) -> Any:
    """Convert a JSON value into a stable, hashable representation."""
    if isinstance(value, dict):
        return tuple(sorted((str(key), canonical(item)) for key, item in value.items()))
    if isinstance(value, list):
        return tuple(canonical(item) for item in value)
    if isinstance(value, float):
        # The parsed action representation is already normalized by the env.
        # Rounding only removes irrelevant JSON floating-point spelling noise.
        return round(value, 8)
    return value


def is_rbs_sample(info: dict[str, Any]) -> bool:
    return bool(info.get("rbs_is_sample", False))


def group_identity(info: dict[str, Any]) -> tuple[Any, ...]:
    """Reconstruct a GRPO group identity after batch balancing.

    Online-RBS branches retain a unique candidate id and branch index.  Normal
    groups do not retain the trainer ``uid``, so use a checked composite of the
    episode and replay-start provenance.
    """
    if is_rbs_sample(info):
        recovery = info.get("recovery_sampling") or {}
        candidate_id = recovery.get("candidate_id")
        if candidate_id in (None, ""):
            raise ValueError("RBS sample is missing recovery_sampling.candidate_id")
        return ("rbs", str(candidate_id))

    return (
        "normal",
        canonical(info.get("episode_id")),
        canonical(info.get("replay_state_key")),
        canonical(info.get("global_start_step")),
        canonical(info.get("instruction")),
    )


def first_action_chunk(info: dict[str, Any]) -> Any:
    """Return the first newly sampled action chunk in normalized env form."""
    trajectory = info.get("gen_traj")
    if not isinstance(trajectory, list) or not trajectory:
        return ("<missing-gen-traj>",)
    first_turn = trajectory[0]
    if not isinstance(first_turn, dict):
        return ("<invalid-gen-traj>",)
    actions = first_turn.get("extracted_actions")
    if actions is None:
        return ("<missing-extracted-actions>",)
    return canonical(actions)


def summarize_group(
    step: int,
    identity: tuple[Any, ...],
    infos: list[dict[str, Any]],
    *,
    group_size: int,
    reward_zero_tol: float,
) -> dict[str, Any]:
    if len(infos) != group_size:
        raise ValueError(
            f"step {step}: reconstructed group {identity!r} has "
            f"{len(infos)} branches, expected {group_size}"
        )

    rbs_flags = {is_rbs_sample(info) for info in infos}
    if len(rbs_flags) != 1:
        raise ValueError(f"step {step}: mixed RBS flags in group {identity!r}")
    is_rbs = rbs_flags.pop()

    if is_rbs:
        branch_indices = sorted(
            int((info.get("recovery_sampling") or {}).get("branch_index", -1))
            for info in infos
        )
        expected_indices = list(range(group_size))
        if branch_indices != expected_indices:
            raise ValueError(
                f"step {step}: RBS group {identity!r} has branch indices "
                f"{branch_indices}, expected {expected_indices}"
            )

    successes = [bool(info.get("task_success", False)) for info in infos]
    rewards = [float(info.get("total_reward", 0.0)) for info in infos]
    policy_tokens = [int(info.get("policy_loss_tokens", 0) or 0) for info in infos]
    chunks = [first_action_chunk(info) for info in infos]
    success_count = sum(successes)
    reward_zero_std = max(rewards) - min(rewards) <= reward_zero_tol
    admitted_to_actor_mask = sum(policy_tokens) > 0

    # In this GRPO setup, equal within-group outcome rewards yield zero
    # normalized advantages.  Keep this stricter diagnostic separate from the
    # direct mask-admission statistic.
    has_nonzero_grpo_signal = admitted_to_actor_mask and not reward_zero_std

    return {
        "step": step,
        "is_rbs": is_rbs,
        "success_count": success_count,
        "reward_zero_std": reward_zero_std,
        "admitted_to_actor_mask": admitted_to_actor_mask,
        "has_nonzero_grpo_signal": has_nonzero_grpo_signal,
        "policy_tokens": sum(policy_tokens),
        "unique_first_chunks": len(set(chunks)),
        "branches": [
            {
                "success": success,
                "chunk": chunk,
            }
            for success, chunk in zip(successes, chunks)
        ],
    }


def summarize_rollout_row(
    row: dict[str, Any],
    *,
    group_size: int,
    groups_per_step: int,
    reward_zero_tol: float,
) -> dict[str, Any]:
    step = int(row["step"])
    infos = row.get("info")
    if not isinstance(infos, list):
        raise ValueError(f"step {step}: info is not a list")
    if len(infos) != group_size * groups_per_step:
        raise ValueError(
            f"step {step}: found {len(infos)} branches, expected "
            f"{group_size * groups_per_step}"
        )

    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for info in infos:
        if not isinstance(info, dict):
            raise ValueError(f"step {step}: non-dict info record")
        grouped[group_identity(info)].append(info)

    if len(grouped) != groups_per_step:
        sizes = sorted(len(group) for group in grouped.values())
        raise ValueError(
            f"step {step}: reconstructed {len(grouped)} groups with sizes "
            f"{sizes}, expected {groups_per_step} groups"
        )

    groups = [
        summarize_group(
            step,
            identity,
            group,
            group_size=group_size,
            reward_zero_tol=reward_zero_tol,
        )
        for identity, group in grouped.items()
    ]
    return {"step": step, "groups": groups}


def load_effective_steps(
    rollout_path: pathlib.Path,
    *,
    group_size: int,
    groups_per_step: int,
    reward_zero_tol: float,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    effective: dict[int, dict[str, Any]] = {}
    occurrences: collections.Counter[int] = collections.Counter()
    raw_rows = 0

    with rollout_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw_rows += 1
            try:
                row = json.loads(line)
                summary = summarize_rollout_row(
                    row,
                    group_size=group_size,
                    groups_per_step=groups_per_step,
                    reward_zero_tol=reward_zero_tol,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"{rollout_path}:{line_number}: {exc}"
                ) from exc
            step = summary["step"]
            occurrences[step] += 1
            effective[step] = summary

    duplicate_steps = {
        str(step): count for step, count in sorted(occurrences.items()) if count > 1
    }
    metadata = {
        "raw_rows": raw_rows,
        "effective_steps": len(effective),
        "min_step": min(effective) if effective else None,
        "max_step": max(effective) if effective else None,
        "duplicate_step_count": len(duplicate_steps),
        "duplicate_extra_rows": sum(count - 1 for count in occurrences.values()),
        "duplicate_steps": duplicate_steps,
        "lineage_rule": "last occurrence per logical step",
    }
    return effective, metadata


def load_training_metrics(paths: Iterable[pathlib.Path]) -> dict[int, dict[str, float]]:
    """Extract per-step entropy and validation SR, with later logs winning."""
    metrics: dict[int, dict[str, float]] = collections.defaultdict(dict)
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                step_match = STEP_RE.search(line)
                if not step_match:
                    continue
                step = int(step_match.group(1))
                entropy_match = ENTROPY_RE.search(line)
                if entropy_match:
                    metrics[step]["entropy"] = float(entropy_match.group(1))
                policy_tokens_match = POLICY_TOKENS_RE.search(line)
                if policy_tokens_match:
                    metrics[step]["policy_tokens"] = float(
                        policy_tokens_match.group(1)
                    )
                sr_match = SR_RE.search(line)
                if sr_match:
                    metrics[step]["sr"] = float(sr_match.group(1))
    return dict(metrics)


def safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def empirical_branch_surprisal(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute a clearly labelled diversity proxy, not policy surprisal.

    For each RBS group, estimate p(chunk) from its four sibling branches and
    calculate -ln p(chunk).  This measures within-group collision/rarity only.
    """
    by_success: dict[bool, list[float]] = {True: [], False: []}
    for group in groups:
        if not group["is_rbs"]:
            continue
        branches = group["branches"]
        counts = collections.Counter(branch["chunk"] for branch in branches)
        total = len(branches)
        for branch in branches:
            probability = counts[branch["chunk"]] / total
            by_success[branch["success"]].append(-math.log(probability))
    return {
        "definition": "-ln(sibling frequency / group size), nats; diversity proxy only",
        "success_mean": mean_or_none(by_success[True]),
        "success_branches": len(by_success[True]),
        "failure_mean": mean_or_none(by_success[False]),
        "failure_branches": len(by_success[False]),
    }


def aggregate_window(
    start: int,
    end: int,
    effective_steps: dict[int, dict[str, Any]],
    training_metrics: dict[int, dict[str, float]],
    *,
    group_size: int,
) -> dict[str, Any]:
    present_steps = [step for step in range(start, end + 1) if step in effective_steps]
    groups = [
        group
        for step in present_steps
        for group in effective_steps[step]["groups"]
    ]
    group_count = len(groups)
    composition_counts = collections.Counter(group["success_count"] for group in groups)
    mixed_count = sum(
        composition_counts.get(success_count, 0)
        for success_count in range(1, group_size)
    )
    zero_std_count = sum(group["reward_zero_std"] for group in groups)
    admitted_count = sum(group["admitted_to_actor_mask"] for group in groups)
    signal_count = sum(group["has_nonzero_grpo_signal"] for group in groups)
    rbs_groups = [group for group in groups if group["is_rbs"]]
    # This is the scheduler's group acceptance criterion for this run
    # (require_success_group=true): at least one successful branch.  It is
    # intentionally independent of token count, since an accepted group can
    # still have an empty suffix in an edge case.
    rbs_accepted_count = sum(group["success_count"] > 0 for group in rbs_groups)
    total_policy_tokens = sum(group["policy_tokens"] for group in groups)
    rbs_policy_tokens = sum(group["policy_tokens"] for group in rbs_groups)
    unique_counts = collections.Counter(group["unique_first_chunks"] for group in groups)
    rbs_unique_counts = collections.Counter(
        group["unique_first_chunks"] for group in rbs_groups
    )
    entropies = [
        training_metrics[step]["entropy"]
        for step in present_steps
        if "entropy" in training_metrics.get(step, {})
    ]
    entropy_token_pairs = [
        (
            training_metrics[step]["entropy"],
            training_metrics[step]["policy_tokens"],
        )
        for step in present_steps
        if "entropy" in training_metrics.get(step, {})
        and "policy_tokens" in training_metrics.get(step, {})
        and training_metrics[step]["policy_tokens"] > 0
    ]
    entropy_token_weight = sum(tokens for _, tokens in entropy_token_pairs)
    entropy_token_weighted_mean = (
        sum(entropy * tokens for entropy, tokens in entropy_token_pairs)
        / entropy_token_weight
        if entropy_token_weight
        else None
    )
    validation_sr = training_metrics.get(end, {}).get("sr")

    return {
        "window": f"{start}-{end}",
        "steps_present": len(present_steps),
        "groups": group_count,
        "success_composition": {
            f"{success_count}/{group_size}": {
                "count": composition_counts.get(success_count, 0),
                "rate": safe_ratio(
                    composition_counts.get(success_count, 0), group_count
                ),
            }
            for success_count in range(group_size + 1)
        },
        "mixed_group_count": mixed_count,
        "mixed_group_rate": safe_ratio(mixed_count, group_count),
        "reward_zero_std_count": zero_std_count,
        "reward_zero_std_rate": safe_ratio(zero_std_count, group_count),
        "actor_mask_admitted_groups": admitted_count,
        "actor_mask_admitted_rate": safe_ratio(admitted_count, group_count),
        "nonzero_grpo_signal_groups": signal_count,
        "nonzero_grpo_signal_rate": safe_ratio(signal_count, group_count),
        "mixed_among_nonzero_signal_rate": safe_ratio(mixed_count, signal_count),
        "rbs_groups": len(rbs_groups),
        "rbs_group_rate": safe_ratio(len(rbs_groups), group_count),
        "rbs_accepted_groups": rbs_accepted_count,
        "rbs_pooled_accept_rate": safe_ratio(rbs_accepted_count, len(rbs_groups)),
        "actor_policy_tokens": total_policy_tokens,
        "rbs_actor_policy_tokens": rbs_policy_tokens,
        "rbs_actor_token_share": safe_ratio(rbs_policy_tokens, total_policy_tokens),
        "first_chunk_unique_count_distribution": {
            str(unique_count): {
                "count": unique_counts.get(unique_count, 0),
                "rate": safe_ratio(unique_counts.get(unique_count, 0), group_count),
            }
            for unique_count in range(1, group_size + 1)
        },
        "first_chunk_unique_mean": mean_or_none(
            [float(group["unique_first_chunks"]) for group in groups]
        ),
        "rbs_first_chunk_unique_count_distribution": {
            str(unique_count): {
                "count": rbs_unique_counts.get(unique_count, 0),
                "rate": safe_ratio(
                    rbs_unique_counts.get(unique_count, 0), len(rbs_groups)
                ),
            }
            for unique_count in range(1, group_size + 1)
        },
        "rbs_first_chunk_unique_mean": mean_or_none(
            [float(group["unique_first_chunks"]) for group in rbs_groups]
        ),
        "rbs_empirical_first_chunk_surprisal_proxy": empirical_branch_surprisal(groups),
        "actor_entropy_mean": entropy_token_weighted_mean,
        "actor_entropy_simple_step_mean": mean_or_none(entropies),
        "actor_entropy_token_weight": entropy_token_weight,
        "actor_entropy_steps": len(entropies),
        "validation_sr_at_window_end": validation_sr,
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    centered_x = [value - mean_x for value in xs]
    centered_y = [value - mean_y for value in ys]
    denominator = math.sqrt(
        sum(value * value for value in centered_x)
        * sum(value * value for value in centered_y)
    )
    if denominator == 0:
        return None
    return sum(x * y for x, y in zip(centered_x, centered_y)) / denominator


def add_change_metrics(windows: list[dict[str, Any]]) -> dict[str, Any]:
    for index, window in enumerate(windows):
        if index == 0:
            window["delta_actor_entropy"] = None
            window["delta_mixed_group_rate"] = None
            window["delta_validation_sr"] = None
            continue
        previous = windows[index - 1]
        for output_key, source_key in (
            ("delta_actor_entropy", "actor_entropy_mean"),
            ("delta_mixed_group_rate", "mixed_group_rate"),
            ("delta_validation_sr", "validation_sr_at_window_end"),
        ):
            current_value = window.get(source_key)
            previous_value = previous.get(source_key)
            window[output_key] = (
                current_value - previous_value
                if current_value is not None and previous_value is not None
                else None
            )

    complete = [
        window
        for window in windows
        if window["actor_entropy_mean"] is not None
        and window["mixed_group_rate"] is not None
        and window["validation_sr_at_window_end"] is not None
    ]
    entropy = [window["actor_entropy_mean"] for window in complete]
    mixed = [window["mixed_group_rate"] for window in complete]
    sr = [window["validation_sr_at_window_end"] for window in complete]

    delta_complete = [
        window
        for window in windows
        if window["delta_actor_entropy"] is not None
        and window["delta_mixed_group_rate"] is not None
        and window["delta_validation_sr"] is not None
    ]
    delta_entropy = [window["delta_actor_entropy"] for window in delta_complete]
    delta_mixed = [window["delta_mixed_group_rate"] for window in delta_complete]
    delta_sr = [window["delta_validation_sr"] for window in delta_complete]

    return {
        "level_window_count": len(complete),
        "level_pearson": {
            "entropy_vs_mixed_group_rate": pearson(entropy, mixed),
            "entropy_vs_sr": pearson(entropy, sr),
            "mixed_group_rate_vs_sr": pearson(mixed, sr),
        },
        "delta_window_pair_count": len(delta_complete),
        "delta_pearson": {
            "delta_entropy_vs_delta_mixed_group_rate": pearson(
                delta_entropy, delta_mixed
            ),
            "delta_entropy_vs_delta_sr": pearson(delta_entropy, delta_sr),
            "delta_mixed_group_rate_vs_delta_sr": pearson(delta_mixed, delta_sr),
        },
        "caveat": (
            "Only seven 50-step windows are available; correlations are "
            "descriptive and do not establish causality."
        ),
    }


def main() -> int:
    args = parse_args()
    if args.group_size <= 0 or args.groups_per_step <= 0 or args.window_size <= 0:
        raise ValueError("group size, groups per step, and window size must be positive")

    effective_steps, lineage = load_effective_steps(
        args.rollout,
        group_size=args.group_size,
        groups_per_step=args.groups_per_step,
        reward_zero_tol=args.reward_zero_tol,
    )
    training_metrics = load_training_metrics(args.train_log)

    if not effective_steps:
        raise RuntimeError("no rollout rows found")
    min_step = min(effective_steps)
    max_step = max(effective_steps)
    first_window = ((min_step - 1) // args.window_size) * args.window_size + 1
    windows = [
        aggregate_window(
            start,
            min(start + args.window_size - 1, max_step),
            effective_steps,
            training_metrics,
            group_size=args.group_size,
        )
        for start in range(first_window, max_step + 1, args.window_size)
    ]
    overall = aggregate_window(
        min_step,
        max_step,
        effective_steps,
        training_metrics,
        group_size=args.group_size,
    )
    change_metrics = add_change_metrics(windows)

    missing_steps = [
        step for step in range(min_step, max_step + 1) if step not in effective_steps
    ]
    result = {
        "inputs": {
            "rollout": str(args.rollout.resolve()),
            "train_logs": [str(path.resolve()) for path in args.train_log],
            "group_size": args.group_size,
            "groups_per_step": args.groups_per_step,
            "window_size": args.window_size,
            "reward_zero_tolerance": args.reward_zero_tol,
        },
        "lineage": {
            **lineage,
            "missing_logical_steps": missing_steps,
        },
        "definitions": {
            "mixed_group": f"success count is 1..{args.group_size - 1}",
            "reward_zero_std": (
                "max(total_reward)-min(total_reward) <= reward_zero_tolerance"
            ),
            "actor_mask_admitted": "sum(policy_loss_tokens) > 0",
            "nonzero_grpo_signal": (
                "actor_mask_admitted and reward std is nonzero; equal group "
                "rewards produce zero normalized GRPO advantages"
            ),
            "rbs_actor_token_share": (
                "RBS policy_loss_tokens / all policy_loss_tokens"
            ),
            "actor_entropy_mean": (
                "per-step actor/entropy weighted by compute/policy_loss_tokens"
            ),
            "first_chunk": "gen_traj[0].extracted_actions",
            "exact_first_chunk_policy_surprisal": (
                "unavailable: rollout.jsonl does not serialize per-token "
                "old_log_probs or token ids"
            ),
        },
        "windows": windows,
        "overall": overall,
        "synchrony": change_metrics,
    }
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
