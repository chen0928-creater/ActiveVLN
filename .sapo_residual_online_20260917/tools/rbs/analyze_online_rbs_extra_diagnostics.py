#!/usr/bin/env python3
"""CPU-only second-pass diagnostics for an online-RBS rollout JSONL.

This pass keeps the original branch records long enough to inspect reward
components and outcome advantages.  It deliberately distinguishes exact
quantities (mask/token exposure and reconstructed GRPO outcome advantages)
from quantities that cannot be recovered (per-sample PPO actor loss, because
the rollout JSONL does not contain old/new token log-probabilities).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import statistics
import sys
from typing import Any

from tools.rbs.analyze_online_rbs_diagnostics import (
    group_identity,
    load_training_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", required=True, type=pathlib.Path)
    parser.add_argument("--train-log", action="append", default=[], type=pathlib.Path)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--groups-per-step", type=int, default=8)
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--reward-epsilon", type=float, default=1e-12)
    parser.add_argument("--advantage-epsilon", type=float, default=1e-6)
    return parser.parse_args()


def load_effective_rows(path: pathlib.Path) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    occurrences: collections.Counter[int] = collections.Counter()
    raw_rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            raw_rows += 1
            row = json.loads(line)
            step = int(row["step"])
            if not isinstance(row.get("info"), list):
                raise ValueError(f"{path}:{line_number}: info is not a list")
            occurrences[step] += 1
            rows[step] = row
    return rows, {
        "raw_rows": raw_rows,
        "effective_steps": len(rows),
        "duplicate_extra_rows": sum(n - 1 for n in occurrences.values()),
        "duplicate_steps": {
            str(step): n for step, n in sorted(occurrences.items()) if n > 1
        },
        "lineage_rule": "last occurrence per logical step",
    }


def group_infos(
    row: dict[str, Any], *, group_size: int, groups_per_step: int
) -> list[list[dict[str, Any]]]:
    step = int(row["step"])
    infos = row["info"]
    if len(infos) != group_size * groups_per_step:
        raise ValueError(f"step {step}: expected {group_size * groups_per_step} infos")
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for info in infos:
        grouped[group_identity(info)].append(info)
    if len(grouped) != groups_per_step or any(
        len(group) != group_size for group in grouped.values()
    ):
        raise ValueError(
            f"step {step}: expected {groups_per_step} groups of {group_size}, "
            f"got {[len(group) for group in grouped.values()]}"
        )
    return list(grouped.values())


def float_components(infos: list[dict[str, Any]]) -> list[dict[str, float]]:
    components: list[dict[str, float]] = []
    for info in infos:
        raw = info.get("reward_components") or {}
        components.append({str(key): float(value) for key, value in raw.items()})
    return components


def group_record(
    infos: list[dict[str, Any]], *, advantage_epsilon: float
) -> dict[str, Any]:
    rewards = [float(info.get("total_reward", 0.0)) for info in infos]
    successes = [bool(info.get("task_success", False)) for info in infos]
    tokens = [int(info.get("policy_loss_tokens", 0) or 0) for info in infos]
    components = float_components(infos)
    component_keys = sorted({key for item in components for key in item})
    reward_mean = statistics.fmean(rewards)
    reward_std = statistics.stdev(rewards) if len(rewards) > 1 else 0.0
    advantages = [
        (reward - reward_mean) / (reward_std + advantage_epsilon)
        for reward in rewards
    ]
    return {
        "success_count": sum(successes),
        "is_rbs": bool(infos[0].get("rbs_is_sample", False)),
        "episode_ids": sorted({info.get("episode_id") for info in infos}),
        "rewards": rewards,
        "successes": successes,
        "policy_tokens": tokens,
        "total_policy_tokens": sum(tokens),
        "reward_mean": reward_mean,
        "reward_std_sample": reward_std,
        "advantages": advantages,
        "advantage_abs_token_mass": sum(
            abs(advantage) * token for advantage, token in zip(advantages, tokens)
        ),
        "advantage_signed_token_mass": sum(
            advantage * token for advantage, token in zip(advantages, tokens)
        ),
        "components": components,
        "component_keys": component_keys,
    }


def collect_groups(
    rows: dict[int, dict[str, Any]],
    *,
    group_size: int,
    groups_per_step: int,
    advantage_epsilon: float,
) -> dict[int, list[dict[str, Any]]]:
    return {
        step: [
            group_record(group, advantage_epsilon=advantage_epsilon)
            for group in group_infos(
                row, group_size=group_size, groups_per_step=groups_per_step
            )
        ]
        for step, row in rows.items()
    }


def safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def reward_component_breakdown(groups: list[dict[str, Any]]) -> dict[str, Any]:
    four = [group for group in groups if group["success_count"] == 4]
    keys = sorted({key for group in four for key in group["component_keys"]})
    sums = {key: 0.0 for key in keys}
    for group in four:
        for branch in group["components"]:
            for key in keys:
                sums[key] += branch.get(key, 0.0)
    total = sum(sums.values())
    return {
        "four_of_four_groups": len(four),
        "branch_count": 4 * len(four),
        "component_sum": sums,
        "component_mean_per_4_of_4_group": {
            key: safe_ratio(value, len(four)) for key, value in sums.items()
        },
        "component_share_of_component_sum": {
            key: safe_ratio(value, total) for key, value in sums.items()
        },
        "component_keys": keys,
    }


def contribution_by_composition(
    groups: list[dict[str, Any]], *, group_size: int
) -> dict[str, Any]:
    by_k: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for group in groups:
        by_k[group["success_count"]].append(group)
    total_tokens = sum(group["total_policy_tokens"] for group in groups)
    total_adv_abs = sum(group["advantage_abs_token_mass"] for group in groups)
    total_adv_signed = sum(group["advantage_signed_token_mass"] for group in groups)
    result: dict[str, Any] = {}
    for k in range(group_size + 1):
        selected = by_k.get(k, [])
        tokens = sum(group["total_policy_tokens"] for group in selected)
        adv_abs = sum(group["advantage_abs_token_mass"] for group in selected)
        adv_signed = sum(group["advantage_signed_token_mass"] for group in selected)
        result[f"{k}/{group_size}"] = {
            "groups": len(selected),
            "group_rate": safe_ratio(len(selected), len(groups)),
            "actor_loss_exposure_token_share": safe_ratio(tokens, total_tokens),
            "policy_tokens": tokens,
            "advantage_abs_token_mass": adv_abs,
            "advantage_abs_token_mass_share": safe_ratio(adv_abs, total_adv_abs),
            "advantage_signed_token_mass": adv_signed,
            "advantage_signed_token_mass_share": safe_ratio(
                adv_signed, total_adv_signed
            ),
        }
    return {
        "definition": {
            "actor_loss_exposure_token_share": (
                "policy_loss_tokens in the k/4 groups / all policy_loss_tokens; "
                "exact mask exposure, not actual PPO loss magnitude"
            ),
            "advantage_abs_token_mass_share": (
                "sum(abs(reconstructed GRPO outcome advantage) * policy_loss_tokens) "
                "in k/4 groups / all groups"
            ),
            "advantage_signed_token_mass_share": (
                "same with signed advantage; can be unstable near zero"
            ),
            "reconstructed_advantage": (
                "(total_reward - group mean) / (unbiased group std + 1e-6), "
                "matching compute_grpo_outcome_advantage with norm_adv_by_std_in_grpo"
            ),
        },
        "by_success_count": result,
        "totals": {
            "groups": len(groups),
            "policy_tokens": total_tokens,
            "advantage_abs_token_mass": total_adv_abs,
            "advantage_signed_token_mass": total_adv_signed,
        },
    }


def reward_inversion(
    groups: list[dict[str, Any]], *, epsilon: float
) -> dict[str, Any]:
    mixed = [group for group in groups if 0 < group["success_count"] < len(group["rewards"])]
    total_pairs = strict_pairs = tied_pairs = 0
    groups_with_inversion = 0
    by_k: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"groups": 0, "inverted_groups": 0, "pairs": 0, "inverted_pairs": 0}
    )
    for group in mixed:
        successes = [reward for reward, ok in zip(group["rewards"], group["successes"]) if ok]
        failures = [reward for reward, ok in zip(group["rewards"], group["successes"]) if not ok]
        inverted_here = False
        for success_reward in successes:
            for failure_reward in failures:
                total_pairs += 1
                by_k[f"{group['success_count']}/{len(group['rewards'])}"]["pairs"] += 1
                if success_reward < failure_reward - epsilon:
                    strict_pairs += 1
                    inverted_here = True
                    by_k[f"{group['success_count']}/{len(group['rewards'])}"]["inverted_pairs"] += 1
                elif abs(success_reward - failure_reward) <= epsilon:
                    tied_pairs += 1
        key = f"{group['success_count']}/{len(group['rewards'])}"
        by_k[key]["groups"] += 1
        if inverted_here:
            groups_with_inversion += 1
            by_k[key]["inverted_groups"] += 1
    return {
        "definition": {
            "strict_inversion": "a successful branch has total_reward lower than a failed branch",
            "pair_rate": "strict inverted success-failure pairs / all success-failure pairs in mixed groups",
            "group_rate": "mixed groups containing at least one strict inversion / mixed groups",
            "ties_reported_separately": True,
        },
        "mixed_groups": len(mixed),
        "groups_with_inversion": groups_with_inversion,
        "group_rate": safe_ratio(groups_with_inversion, len(mixed)),
        "total_pairs": total_pairs,
        "strict_inverted_pairs": strict_pairs,
        "tied_pairs": tied_pairs,
        "pair_rate": safe_ratio(strict_pairs, total_pairs),
        "by_success_count": dict(by_k),
    }


def step_pairing(
    rows: dict[int, dict[str, Any]],
    training_metrics: dict[int, dict[str, float]],
    *,
    first_step: int = 300,
    second_step: int = 350,
) -> dict[str, Any]:
    def episode_outcomes(step: int) -> dict[Any, list[bool]]:
        outcomes: dict[Any, list[bool]] = collections.defaultdict(list)
        for info in rows[step]["info"]:
            outcomes[info.get("episode_id")].append(bool(info.get("task_success", False)))
        return dict(outcomes)

    first = episode_outcomes(first_step)
    second = episode_outcomes(second_step)
    overlap = sorted(set(first) & set(second))
    validation_first = training_metrics.get(first_step, {}).get("sr")
    validation_second = training_metrics.get(second_step, {}).get("sr")
    return {
        "comparison": f"step{first_step}_vs_step{second_step}",
        "source": "training rollout rows; validation log has aggregate SR only",
        "first_unique_episode_ids": len(first),
        "second_unique_episode_ids": len(second),
        "overlap_episode_ids": len(overlap),
        "paired_episode_success_transitions": None,
        "paired_bootstrap": {
            "status": "unavailable",
            "reason": (
                "No overlapping episode_id in training rollouts, and no per-episode "
                "validation JSON was saved; aggregate SR cannot provide paired transitions."
            ),
            "required_artifact": "per-episode validation outcomes for both checkpoints",
        },
        "validation_sr": {
            "step300": validation_first,
            "step350": validation_second,
            "delta_step350_minus_step300": (
                validation_second - validation_first
                if validation_first is not None and validation_second is not None
                else None
            ),
        },
        "training_episode_id_overlap": overlap,
    }


def aggregate_window_extra(
    start: int,
    end: int,
    groups_by_step: dict[int, list[dict[str, Any]]],
    training_metrics: dict[int, dict[str, float]],
    *,
    group_size: int,
    reward_epsilon: float,
) -> dict[str, Any]:
    groups = [
        group
        for step in range(start, end + 1)
        if step in groups_by_step
        for group in groups_by_step[step]
    ]
    return {
        "window": f"{start}-{end}",
        "groups": len(groups),
        "reward_components_for_4_of_4": reward_component_breakdown(groups),
        "contribution_by_success_count": contribution_by_composition(
            groups, group_size=group_size
        ),
        "mixed_reward_inversion": reward_inversion(groups, epsilon=reward_epsilon),
        "validation_sr_at_window_end": training_metrics.get(end, {}).get("sr"),
    }


def main() -> int:
    args = parse_args()
    rows, lineage = load_effective_rows(args.rollout)
    if not rows:
        raise RuntimeError("no rollout rows found")
    training_metrics = load_training_metrics(args.train_log)
    groups_by_step = collect_groups(
        rows,
        group_size=args.group_size,
        groups_per_step=args.groups_per_step,
        advantage_epsilon=args.advantage_epsilon,
    )
    min_step, max_step = min(rows), max(rows)
    windows = [
        aggregate_window_extra(
            start,
            min(start + args.window_size - 1, max_step),
            groups_by_step,
            training_metrics,
            group_size=args.group_size,
            reward_epsilon=args.reward_epsilon,
        )
        for start in range(1, max_step + 1, args.window_size)
    ]
    all_groups = [group for groups in groups_by_step.values() for group in groups]
    result = {
        "inputs": {
            "rollout": str(args.rollout.resolve()),
            "train_logs": [str(path.resolve()) for path in args.train_log],
            "group_size": args.group_size,
            "groups_per_step": args.groups_per_step,
            "window_size": args.window_size,
            "reward_epsilon": args.reward_epsilon,
            "advantage_epsilon": args.advantage_epsilon,
        },
        "lineage": lineage,
        "step300_vs_step350": step_pairing(rows, training_metrics),
        "windows": windows,
        "overall": {
            "groups": len(all_groups),
            "reward_components_for_4_of_4": reward_component_breakdown(all_groups),
            "contribution_by_success_count": contribution_by_composition(
                all_groups, group_size=args.group_size
            ),
            "mixed_reward_inversion": reward_inversion(
                all_groups, epsilon=args.reward_epsilon
            ),
        },
    }
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
