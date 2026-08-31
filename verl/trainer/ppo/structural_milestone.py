"""Structural-milestone dual-scale advantage for ActiveVLN GRPO.

This module changes only the already-computed token advantages.  Rollout,
task reward, PPO clipping, KL, optimizer state, and replay-prefix masking stay
on the official ActiveVLN path.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping

import numpy as np
import torch

from verl import DataProto


def _finite_float(value: Any, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite structural milestone {name}: {value}")
    return value


def _validated_spans(info: Mapping[str, Any], actor_mask: torch.Tensor) -> list[dict]:
    spans = list(info.get("policy_action_token_spans") or [])
    output = []
    previous_end = 0
    for turn_index, span in enumerate(spans):
        start = int(span.get("start", -1))
        end = int(span.get("end", -1))
        if int(span.get("turn_index", -1)) != turn_index:
            raise ValueError("policy action span turn indices are not contiguous")
        if start < previous_end or end <= start or end > actor_mask.numel():
            raise ValueError(
                f"invalid policy action span turn={turn_index}: {start}:{end}"
            )
        if not bool(actor_mask[start:end].all().item()):
            raise RuntimeError(
                "structural milestone span includes a non-policy or replay-prefix token"
            )
        output.append(
            {
                "turn_index": turn_index,
                "start": start,
                "end": end,
            }
        )
        previous_end = end
    return output


def _validated_events(info: Mapping[str, Any], span_count: int) -> list[dict]:
    structural = info.get("structural_milestones") or {}
    events = list(structural.get("events") or [])
    output = []
    previous_index = -1
    previous_turn = -1
    previous_action_step = -1
    for event in events:
        milestone_index = int(event.get("milestone_index", -1))
        turn = int(event.get("decision_turn", -1))
        action_step = int(event.get("env_local_step", turn + 1))
        if milestone_index <= previous_index or turn < previous_turn:
            raise ValueError("structural milestone events are not strictly ordered")
        if action_step < previous_action_step:
            raise ValueError(
                "structural milestone physical-action steps are not ordered"
            )
        if turn < 0 or turn >= span_count:
            raise ValueError(
                "milestone decision turn has no exact actor-token span: "
                f"turn={turn}, spans={span_count}"
            )
        output.append(
            {
                "milestone_index": milestone_index,
                "turn": turn,
                "action_step": action_step,
                "type": str(event.get("type", "unknown")),
            }
        )
        previous_index = milestone_index
        previous_turn = turn
        previous_action_step = action_step
    return output


def apply_structural_milestone_advantage(
    data: DataProto,
    config: Mapping[str, Any],
    *,
    phase_active: bool | None = None,
    phase_scale: float | None = None,
    phase_report: Mapping[str, Any] | None = None,
) -> tuple[DataProto, dict[str, float], list[dict]]:
    """Add BEACON-style segment advantage to standard GRPO advantages.

    Segment comparisons are conditioned on the same ordered milestone index.
    With ActiveVLN's n=4 groups, a milestone completed by only one branch is
    diagnostic only; it cannot manufacture a singleton policy gradient.
    """

    if not bool(config.get("enable", False)):
        return data, {}, []
    required = {"advantages", "returns"}
    missing = sorted(required - set(data.batch.keys()))
    if missing:
        raise RuntimeError(f"structural milestone advantage missing tensors: {missing}")
    policy_mask_key = (
        "loss_mask"
        if "loss_mask" in data.batch
        else "action_mask"
        if "action_mask" in data.batch
        else None
    )
    if policy_mask_key is None:
        raise RuntimeError(
            "structural milestone advantage requires loss_mask or action_mask"
        )
    if "uid" not in data.non_tensor_batch or "info" not in data.non_tensor_batch:
        raise RuntimeError("structural milestone advantage requires uid and info rows")

    advantages = data.batch["advantages"]
    response_length = int(advantages.shape[-1])
    actor_mask = data.batch[policy_mask_key][:, -response_length:].to(torch.bool)
    if actor_mask.shape != advantages.shape:
        raise RuntimeError(
            "structural milestone actor mask/advantage shape mismatch: "
            f"{tuple(actor_mask.shape)} != {tuple(advantages.shape)}"
        )
    if "replay_prefix_mask" in data.batch:
        replay_prefix = data.batch["replay_prefix_mask"][:, -response_length:].bool()
        if torch.any(actor_mask & replay_prefix):
            raise RuntimeError(
                "structural milestone invariant failed: replay prefix enters actor loss"
            )

    lifecycle_enable = bool(config.get("lifecycle_enable", False))
    downstream_consistency_enable = bool(
        config.get("downstream_consistency_enable", False)
    )
    terminal_bridge_enable = bool(config.get("terminal_bridge_enable", False))
    if lifecycle_enable and (downstream_consistency_enable or terminal_bridge_enable):
        raise ValueError(
            "completion-aligned structural credit is mutually exclusive with lifecycle mode"
        )
    gamma = _finite_float(config.get("gamma", 0.95), "gamma")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("structural milestone gamma must be in (0, 1]")
    requested_lambda = _finite_float(config.get("lambda", 1.0), "lambda")
    if requested_lambda < 0.0:
        raise ValueError("structural milestone lambda must be non-negative")
    adaptive_phase_enabled = phase_active is not None
    if phase_scale is None:
        adaptive_phase_scale = 0.0 if phase_active is False else 1.0
    else:
        adaptive_phase_scale = _finite_float(
            phase_scale, "adaptive structural phase scale"
        )
        if not 0.0 <= adaptive_phase_scale <= 1.0:
            raise ValueError(
                "adaptive structural phase scale must be in [0, 1]"
            )
        if phase_active is False and adaptive_phase_scale != 0.0:
            raise RuntimeError(
                "inactive adaptive structural phase has nonzero scale"
            )
    applied_requested_lambda = requested_lambda * adaptive_phase_scale
    min_completers = int(config.get("min_completers", 2))
    if min_completers < 2:
        raise ValueError("structural milestone min_completers must be at least 2")
    max_segment_rms = _finite_float(
        config.get("max_segment_rms", 1.0), "max_segment_rms"
    )
    if max_segment_rms <= 0.0:
        raise ValueError("structural milestone max_segment_rms must be positive")
    max_relative_rms = _finite_float(
        config.get("max_relative_rms", 1.0), "max_relative_rms"
    )
    if max_relative_rms <= 0.0:
        raise ValueError(
            "structural milestone max_relative_rms must be positive"
        )

    info_rows = list(data.non_tensor_batch["info"])
    uids = list(data.non_tensor_batch["uid"])
    if len(info_rows) != len(data.batch) or len(uids) != len(data.batch):
        raise RuntimeError("structural milestone row metadata is not batch-aligned")

    segment_sum = torch.zeros_like(advantages, dtype=torch.float32)
    segment_count = torch.zeros_like(advantages, dtype=torch.float32)
    row_records = []
    invalid_rows = 0
    masked_rows = 0
    planned_counts = []
    completed_counts = []
    partial_successes = 0
    actor_tokens = int(actor_mask.sum().item())
    rbs_actor_tokens = 0
    for row_index, info in enumerate(info_rows):
        mask = actor_mask[row_index]
        structural = info.get("structural_milestones") or {}
        planned_counts.append(int(structural.get("planned_count", 0)))
        completed_counts.append(len(structural.get("events") or []))
        task_success = bool(info.get("task_success", False))
        partial_successes += int(
            bool(structural.get("events")) and not task_success
        )
        is_rbs = bool(info.get("rbs_is_sample", False))
        if is_rbs:
            rbs_actor_tokens += int(mask.sum().item())
        if not bool(mask.any().item()):
            # Official dynamic sampling masks a group that is still 0/4 after
            # all attempts.  Its simulator trace can contain partial
            # milestones, but no token in the row participates in task or
            # structural policy loss.  Keep it as an explicit diagnostic row
            # instead of mistaking the intentional all-zero mask for a token
            # alignment failure.
            masked_rows += 1
            spans = []
            events = []
        else:
            try:
                spans = _validated_spans(info, mask)
                events = _validated_events(info, len(spans))
            except (KeyError, TypeError, ValueError, RuntimeError):
                # Non-standard paths (for example a shared-prefix RACT shadow)
                # are excluded fail-closed. They still retain the unmodified
                # task advantage and are counted explicitly in evidence.
                if not bool(info.get("ract_enabled", False)):
                    raise
                invalid_rows += 1
                spans = []
                events = []
        row_records.append(
            {
                "row_index": row_index,
                "uid": str(uids[row_index]),
                "episode_id": int(info.get("episode_id", -1)),
                "is_rbs": is_rbs,
                "task_success": task_success,
                "length_bin": int(
                    info.get("initial_normal_length_bin", -1)
                ),
                "frontier_role": str(
                    info.get("initial_normal_frontier_role", "unknown")
                ),
                "raw_gt_length": int(
                    info.get("initial_normal_raw_gt_length", -1)
                ),
                "final_env_actions": int(info.get("env_local_step", 0)),
                "actor_tokens": int(mask.sum().item()),
                "spans": spans,
                "events": events,
            }
        )

    groups = defaultdict(list)
    for record in row_records:
        groups[record["uid"]].append(record)

    comparable_segments = 0
    singleton_segments = 0
    lifecycle_suppressed_segments = 0
    nondiscriminative_segments = 0
    terminal_bridge_segments = 0
    terminal_bridge_groups = 0
    terminal_bridge_actor_tokens = 0
    downstream_gated_segments = 0
    downstream_suppressed_segments = 0
    downstream_scale_sum = 0.0
    completed_segments = 0
    segment_turn_lengths = []
    segment_action_lengths = []
    lifecycle_group_counts = [0, 0, 0, 0, 0]
    evidence_rows = []
    for uid, records in groups.items():
        episode_ids = {record["episode_id"] for record in records}
        if len(episode_ids) != 1:
            raise RuntimeError(
                f"one GRPO uid contains multiple physical episodes: {uid} {episode_ids}"
            )
        by_milestone = defaultdict(list)
        goal_entry_counts = 0
        for record in records:
            previous_turn = -1
            previous_action_step = 0
            for event in record["events"]:
                if terminal_bridge_enable and event["type"] in {
                    "goal_entry",
                    "correct_stop",
                }:
                    # The terminal pair is trained below as one exact
                    # entry-to-STOP comparison.  Keeping the two legacy
                    # singleton objectives would double count arrival and
                    # preserve the OSR-without-SR failure mode.
                    goal_entry_counts += int(event["type"] == "goal_entry")
                    continue
                if lifecycle_enable and event["type"] == "goal_entry":
                    # Entering the 3m success region is not a completed task.
                    # Keep it as a diagnostic event, but do not create a
                    # separate policy objective or cut the terminal segment.
                    # A later correct_stop therefore credits the complete
                    # approach-to-STOP segment rather than arrival alone.
                    goal_entry_counts += 1
                    terminal_bridge_segments += 1
                    continue
                start_turn = previous_turn + 1
                end_turn = int(event["turn"])
                if end_turn < start_turn:
                    # goal_entry and correct_stop may happen in one decision;
                    # the terminal event still credits that exact STOP chunk.
                    start_turn = end_turn
                length = end_turn - start_turn + 1
                action_steps = max(
                    1,
                    int(event["action_step"]) - int(previous_action_step),
                )
                shaped = [
                    gamma ** (end_turn - turn)
                    for turn in range(start_turn, end_turn + 1)
                ]
                by_milestone[int(event["milestone_index"])].append(
                    {
                        "record": record,
                        "event": event,
                        "start_turn": start_turn,
                        "end_turn": end_turn,
                        "rewards": shaped,
                        "mean_reward": float(sum(shaped) / length),
                        "action_steps": action_steps,
                    }
                )
                completed_segments += 1
                segment_turn_lengths.append(length)
                segment_action_lengths.append(action_steps)
                previous_turn = end_turn
                previous_action_step = int(event["action_step"])

        task_success_count = sum(record["task_success"] for record in records)
        if task_success_count < 0 or task_success_count > 4:
            raise RuntimeError(
                f"invalid structural lifecycle K={task_success_count} for {uid}"
            )
        lifecycle_group_counts[task_success_count] += 1
        length_bins = {record["length_bin"] for record in records}
        frontier_roles = {record["frontier_role"] for record in records}
        raw_gt_lengths = {record["raw_gt_length"] for record in records}
        if (
            len(length_bins) != 1
            or len(frontier_roles) != 1
            or len(raw_gt_lengths) != 1
        ):
            raise RuntimeError(
                f"structural group metadata differs across branches: {uid}"
            )
        group_evidence = {
            "uid": uid,
            "episode_id": next(iter(episode_ids)),
            "branches": len(records),
            "task_success_count": task_success_count,
            "length_bin": next(iter(length_bins)),
            "frontier_role": next(iter(frontier_roles)),
            "raw_gt_length": next(iter(raw_gt_lengths)),
            "final_env_actions": [
                int(record["final_env_actions"]) for record in records
            ],
            "lifecycle_phase": (
                "legacy"
                if not lifecycle_enable
                else (
                    "recover"
                    if task_success_count == 0
                    else "acquire"
                    if task_success_count <= 2
                    else "consolidate"
                    if task_success_count == 3
                    else "retain"
                )
            ),
            "milestones": [],
        }
        if lifecycle_enable and goal_entry_counts:
            group_evidence["milestones"].append(
                {
                    "milestone_index": -1,
                    "type": "goal_entry",
                    "completers": goal_entry_counts,
                    "trained": False,
                    "reason": "terminal_bridge_requires_correct_stop",
                }
            )
        for milestone_index in sorted(by_milestone):
            completions = by_milestone[milestone_index]
            if len(completions) < min_completers:
                singleton_segments += 1
                group_evidence["milestones"].append(
                    {
                        "milestone_index": milestone_index,
                        "type": completions[0]["event"]["type"],
                        "completers": len(completions),
                        "trained": False,
                        "reason": "insufficient_completers",
                    }
                )
                continue
            success_completers = sum(
                completion["record"]["task_success"]
                for completion in completions
            )
            failure_completers = len(completions) - success_completers
            success_completion_rate = (
                success_completers / task_success_count
                if task_success_count
                else 0.0
            )
            failure_count = len(records) - task_success_count
            failure_completion_rate = (
                failure_completers / failure_count if failure_count else 0.0
            )
            if lifecycle_enable and task_success_count <= 2:
                lifecycle_suppressed_segments += 1
                group_evidence["milestones"].append(
                    {
                        "milestone_index": milestone_index,
                        "type": completions[0]["event"]["type"],
                        "completers": len(completions),
                        "trained": False,
                        "reason": "task_acquisition_priority",
                        "success_completion_rate": success_completion_rate,
                        "failure_completion_rate": failure_completion_rate,
                    }
                )
                continue
            if (
                lifecycle_enable
                and task_success_count == 3
                and success_completion_rate <= failure_completion_rate
            ):
                nondiscriminative_segments += 1
                group_evidence["milestones"].append(
                    {
                        "milestone_index": milestone_index,
                        "type": completions[0]["event"]["type"],
                        "completers": len(completions),
                        "trained": False,
                        "reason": "not_success_discriminative",
                        "success_completion_rate": success_completion_rate,
                        "failure_completion_rate": failure_completion_rate,
                    }
                )
                continue
            if lifecycle_enable:
                # Task-mature groups refine physical efficiency, not the
                # number of language-model turns. Centered relative simulator
                # action cost has no free reward scale and sums to zero across
                # completers of the same physical milestone.
                baseline_actions = float(
                    sum(row["action_steps"] for row in completions)
                    / len(completions)
                )
                completion_values = [
                    (baseline_actions - float(row["action_steps"]))
                    / max(baseline_actions, 1.0)
                    for row in completions
                ]
                baseline = 0.0
            else:
                baseline = float(
                    sum(row["mean_reward"] for row in completions)
                    / len(completions)
                )
                completion_values = [None] * len(completions)
            downstream_scale = 1.0
            downstream_labels = []
            if downstream_consistency_enable and not lifecycle_enable:
                local_values = [float(row["mean_reward"]) for row in completions]
                downstream_labels = [
                    float(
                        any(
                            int(later["milestone_index"]) > int(milestone_index)
                            for later in row["record"]["events"]
                        )
                    )
                    for row in completions
                ]
                if len(set(downstream_labels)) >= 2 and len(set(local_values)) >= 2:
                    local = np.asarray(local_values, dtype=np.float64)
                    labels = np.asarray(downstream_labels, dtype=np.float64)
                    correlation = float(np.corrcoef(local, labels)[0, 1])
                    downstream_scale = max(0.0, min(1.0, correlation))
                else:
                    downstream_scale = 0.0
                downstream_gated_segments += 1
                downstream_scale_sum += downstream_scale
                downstream_suppressed_segments += int(downstream_scale == 0.0)
            comparable_segments += 1
            for completion, lifecycle_value in zip(
                completions, completion_values
            ):
                record = completion["record"]
                row_index = int(record["row_index"])
                for turn, shaped_reward in zip(
                    range(completion["start_turn"], completion["end_turn"] + 1),
                    completion["rewards"],
                ):
                    span = record["spans"][turn]
                    start, end = int(span["start"]), int(span["end"])
                    value = (
                        lifecycle_value
                        if lifecycle_enable
                        else (shaped_reward - baseline) * downstream_scale
                    )
                    segment_sum[row_index, start:end] += float(value)
                    segment_count[row_index, start:end] += 1.0
            group_evidence["milestones"].append(
                {
                    "milestone_index": milestone_index,
                    "type": completions[0]["event"]["type"],
                    "completers": len(completions),
                    "trained": True,
                    "credit_mode": (
                        "physical_action_efficiency"
                        if lifecycle_enable
                        else "decision_turn_discount"
                    ),
                    "baseline_mean_step_reward": baseline,
                    "mean_segment_actions": float(
                        sum(row["action_steps"] for row in completions)
                        / len(completions)
                    ),
                    "mean_segment_turns": float(
                        sum(len(row["rewards"]) for row in completions)
                        / len(completions)
                    ),
                    "success_completion_rate": success_completion_rate,
                    "failure_completion_rate": failure_completion_rate,
                    "downstream_consistency_scale": downstream_scale,
                    "downstream_completion_labels": downstream_labels,
                    "branches": [
                        {
                            "row_index": int(row["record"]["row_index"]),
                            "task_success": bool(
                                row["record"]["task_success"]
                            ),
                            "is_rbs": bool(row["record"]["is_rbs"]),
                            "action_steps": int(row["action_steps"]),
                            "turns": int(len(row["rewards"])),
                            "structural_value": float(
                                value if value is not None else 0.0
                            ),
                        }
                        for row, value in zip(
                            completions, completion_values
                        )
                    ],
                }
            )

        if terminal_bridge_enable and not any(record["is_rbs"] for record in records):
            entrants = []
            for record in records:
                goal_events = [
                    event for event in record["events"] if event["type"] == "goal_entry"
                ]
                if goal_events and record["spans"]:
                    entrants.append((record, int(goal_events[0]["turn"])))
            successful_entrants = sum(record["task_success"] for record, _ in entrants)
            if (
                len(entrants) >= 2
                and 0 < successful_entrants < len(entrants)
            ):
                terminal_bridge_groups += 1
                terminal_bridge_segments += 1
                success_baseline = successful_entrants / float(len(entrants))
                bridge_rows = []
                for record, entry_turn in entrants:
                    row_index = int(record["row_index"])
                    value = float(record["task_success"]) - success_baseline
                    first_token = int(record["spans"][entry_turn]["start"])
                    last_token = int(record["spans"][-1]["end"])
                    if last_token <= first_token:
                        raise RuntimeError("terminal bridge has an empty actor suffix")
                    branch_tokens = 0
                    for span in record["spans"][entry_turn:]:
                        start, end = int(span["start"]), int(span["end"])
                        segment_sum[row_index, start:end] += value
                        segment_count[row_index, start:end] += 1.0
                        branch_tokens += end - start
                    terminal_bridge_actor_tokens += branch_tokens
                    bridge_rows.append(
                        {
                            "row_index": row_index,
                            "task_success": bool(record["task_success"]),
                            "entry_turn": entry_turn,
                            "actor_token_start": first_token,
                            "actor_token_end": last_token,
                            "bridge_value": value,
                        }
                    )
                group_evidence["terminal_bridge"] = {
                    "trained": True,
                    "entrant_branches": len(entrants),
                    "successful_entrants": successful_entrants,
                    "failed_entrants": len(entrants) - successful_entrants,
                    "prefix_masked": True,
                    "branches": bridge_rows,
                }
            else:
                group_evidence["terminal_bridge"] = {
                    "trained": False,
                    "entrant_branches": len(entrants),
                    "successful_entrants": successful_entrants,
                    "reason": "requires_mixed_success_among_at_least_two_entrants",
                }
        evidence_rows.append(group_evidence)

    segment_advantage = torch.where(
        segment_count > 0,
        segment_sum / segment_count.clamp_min(1.0),
        torch.zeros_like(segment_sum),
    )
    segment_advantage *= actor_mask
    credited_mask = segment_count > 0
    credited_tokens = int(credited_mask.sum().item())
    segment_rms = (
        float(segment_advantage[credited_mask].square().mean().sqrt().item())
        if credited_tokens
        else 0.0
    )
    absolute_rms_scale = (
        min(1.0, max_segment_rms / max(segment_rms, 1.0e-12))
        if credited_tokens
        else 0.0
    )
    task_rms = (
        float(advantages[actor_mask].float().square().mean().sqrt().item())
        if actor_tokens
        else 0.0
    )
    # The relative cap is a scale-free safety rail across training stages.  It
    # leaves V9 unchanged when structural credit is smaller than the ordinary
    # task advantage, but prevents a sparse milestone batch from dominating a
    # weak task batch.  A genuinely zero task advantage does not suppress
    # structural learning; the absolute cap remains authoritative there.
    relative_rms_scale = 1.0
    if credited_tokens and task_rms > 0.0:
        relative_rms_scale = min(
            1.0,
            max_relative_rms * task_rms / max(segment_rms, 1.0e-12),
        )
    rms_scale = min(absolute_rms_scale, relative_rms_scale)
    effective_lambda = applied_requested_lambda * rms_scale
    weighted_segment = segment_advantage.to(advantages.dtype) * effective_lambda
    combined = advantages + weighted_segment
    combined *= actor_mask.to(combined.dtype)
    # Preserve the exact pre-structural GRPO tensor for Frontier attribution.
    # The actor still optimizes only ``advantages`` below; this copy is a
    # diagnostic/control signal and never creates an extra loss term.
    data.batch["task_trajectory_advantages"] = advantages.clone()
    if lifecycle_enable:
        # The lifecycle actor optimizes this component in its own exact PPO
        # pass and may project it in parameter space. A token-level sum is no
        # longer the actor's actual objective, so exposing ``combined`` as the
        # canonical GRPO advantage would corrupt Frontier/data diagnostics.
        data.batch["advantages"] = advantages.clone()
        data.batch["returns"] = advantages.clone()
    else:
        # Preserve V9/V10 behavior byte-for-byte when lifecycle mode is off.
        data.batch["advantages"] = combined
        data.batch["returns"] = combined.clone()
    data.batch["structural_segment_advantages"] = weighted_segment

    traj_abs = (
        float(advantages[actor_mask].abs().mean().item()) if actor_tokens else 0.0
    )
    seg_abs = (
        float(weighted_segment[credited_mask].abs().mean().item())
        if credited_tokens
        else 0.0
    )
    task_actor = advantages[actor_mask].float()
    segment_actor = weighted_segment[actor_mask].float()
    task_segment_dot = (
        float(torch.sum(task_actor * segment_actor).item())
        if actor_tokens
        else 0.0
    )
    task_norm = float(torch.linalg.vector_norm(task_actor).item())
    segment_norm = float(torch.linalg.vector_norm(segment_actor).item())
    task_segment_cosine = (
        task_segment_dot / (task_norm * segment_norm)
        if task_norm > 0.0 and segment_norm > 0.0
        else 0.0
    )
    rbs_credited_tokens = sum(
        int(credited_mask[record["row_index"]].sum().item())
        for record in row_records
        if record["is_rbs"]
    )
    evidence_by_uid = {row["uid"]: row for row in evidence_rows}
    for uid, records in groups.items():
        indices = [int(record["row_index"]) for record in records]
        local_mask = actor_mask[indices]
        local_task = advantages[indices].float() * local_mask
        local_structural = weighted_segment[indices].float() * local_mask
        evidence_by_uid[uid]["actor_signal"] = {
            "actor_tokens": int(local_mask.sum().item()),
            "credited_tokens": int(
                (credited_mask[indices] & local_mask).sum().item()
            ),
            "task_positive_energy": float(
                local_task.clamp_min(0.0).square().sum().item()
            ),
            "task_negative_energy": float(
                local_task.clamp_max(0.0).square().sum().item()
            ),
            "structural_positive_energy": float(
                local_structural.clamp_min(0.0).square().sum().item()
            ),
            "structural_negative_energy": float(
                local_structural.clamp_max(0.0).square().sum().item()
            ),
            "task_structural_dot": float(
                torch.sum(local_task * local_structural).item()
            ),
        }

    # A hard projection against one noisy on-policy task gradient treats that
    # mini-batch as ground truth.  The lifecycle guard instead exposes a
    # parameter-free empirical precision for the task comparison itself.  A
    # K/4 group contributes its Bernoulli balance 4p(1-p): K=1/3 contributes
    # 0.75, K=2 contributes 1, and homogeneous K=0/4 contributes no relative
    # task information.  Groups whose actor mask or actual task advantage is
    # zero are diagnostic-only and cannot inflate the precision.
    #
    # The reliability I/(I+1) is the standard precision weight obtained by
    # shrinking the effective information I against one unit of prior
    # uncertainty.  It has no step schedule or dataset-specific threshold and
    # is computed once on the global batch before actor dispatch.
    effective_task_information = 0.0
    informative_task_groups = 0
    task_information_weight = torch.zeros(
        len(row_records),
        device=advantages.device,
        dtype=torch.float32,
    )
    for group in evidence_rows:
        signal = group.get("actor_signal") or {}
        actor_token_count = int(signal.get("actor_tokens", 0))
        task_energy = float(signal.get("task_positive_energy", 0.0)) + float(
            signal.get("task_negative_energy", 0.0)
        )
        if actor_token_count <= 0 or task_energy <= 0.0:
            continue
        success_fraction = float(group["task_success_count"]) / float(
            max(1, int(group["branches"]))
        )
        balance = 4.0 * success_fraction * (1.0 - success_fraction)
        if balance > 0.0:
            informative_task_groups += 1
            effective_task_information += balance
            active_records = [
                record
                for record in groups[group["uid"]]
                if int(record["actor_tokens"]) > 0
            ]
            if not active_records:
                raise RuntimeError(
                    "informative structural group has no active actor row"
                )
            row_weight = balance / float(len(active_records))
            for record in active_records:
                task_information_weight[int(record["row_index"])] = row_weight
    task_evidence_reliability = effective_task_information / (
        effective_task_information + 1.0
    )
    # The actor may split one trainer batch into multiple optimizer
    # mini-batches. Carry additive per-row information so each FSDP update can
    # synchronize only the evidence belonging to that exact update instead of
    # borrowing confidence from a different half of the batch.
    data.batch["structural_task_information_weight"] = task_information_weight
    metrics = {
        "structural_milestone/enabled": 1.0,
        "structural_milestone/adaptive_phase_enabled": float(
            adaptive_phase_enabled
        ),
        "structural_milestone/adaptive_phase_active": float(
            phase_active is not False
        ),
        "structural_milestone/adaptive_phase_scale": float(
            adaptive_phase_scale
        ),
        "structural_milestone/requested_lambda": float(requested_lambda),
        "structural_milestone/applied_actor_tokens": float(
            credited_tokens if effective_lambda > 0.0 else 0
        ),
        "structural_milestone/lifecycle_enabled": float(lifecycle_enable),
        "structural_milestone/uses_action_mask": float(
            policy_mask_key == "action_mask"
        ),
        "structural_milestone/groups": float(len(groups)),
        "structural_milestone/invalid_rows": float(invalid_rows),
        "structural_milestone/masked_rows": float(masked_rows),
        "structural_milestone/avg_planned_per_rollout": float(
            np.mean(planned_counts) if planned_counts else 0.0
        ),
        "structural_milestone/avg_completed_per_rollout": float(
            np.mean(completed_counts) if completed_counts else 0.0
        ),
        "structural_milestone/partial_success_rate": float(
            partial_successes / max(1, len(row_records))
        ),
        "structural_milestone/completed_segments": float(completed_segments),
        "structural_milestone/comparable_segments": float(comparable_segments),
        "structural_milestone/singleton_segments": float(singleton_segments),
        "structural_milestone/lifecycle_suppressed_segments": float(
            lifecycle_suppressed_segments
        ),
        "structural_milestone/nondiscriminative_segments": float(
            nondiscriminative_segments
        ),
        "structural_milestone/terminal_bridge_segments": float(
            terminal_bridge_segments
        ),
        "structural_milestone/terminal_bridge_groups": float(
            terminal_bridge_groups
        ),
        "structural_milestone/terminal_bridge_actor_tokens": float(
            terminal_bridge_actor_tokens
        ),
        "structural_milestone/downstream_consistency_enabled": float(
            downstream_consistency_enable
        ),
        "structural_milestone/downstream_gated_segments": float(
            downstream_gated_segments
        ),
        "structural_milestone/downstream_suppressed_segments": float(
            downstream_suppressed_segments
        ),
        "structural_milestone/downstream_mean_scale": float(
            downstream_scale_sum / max(1, downstream_gated_segments)
        ),
        "structural_milestone/mean_segment_turns": float(
            np.mean(segment_turn_lengths) if segment_turn_lengths else 0.0
        ),
        "structural_milestone/mean_segment_actions": float(
            np.mean(segment_action_lengths) if segment_action_lengths else 0.0
        ),
        "structural_milestone/credited_actor_tokens": float(credited_tokens),
        "structural_milestone/actor_token_ratio": float(
            credited_tokens / max(1, actor_tokens)
        ),
        "structural_milestone/rbs_actor_tokens": float(rbs_actor_tokens),
        "structural_milestone/rbs_credited_tokens": float(rbs_credited_tokens),
        "structural_milestone/traj_adv_abs_mean": traj_abs,
        "structural_milestone/seg_adv_abs_mean": seg_abs,
        "structural_milestone/raw_seg_rms": segment_rms,
        "structural_milestone/task_adv_rms": task_rms,
        "structural_milestone/absolute_rms_scale": float(
            absolute_rms_scale
        ),
        "structural_milestone/relative_rms_scale": float(
            relative_rms_scale
        ),
        "structural_milestone/effective_lambda": float(effective_lambda),
        "structural_milestone/task_segment_dot": task_segment_dot,
        "structural_milestone/task_segment_cosine": task_segment_cosine,
        "structural_milestone/task_positive_energy": float(
            task_actor.clamp_min(0.0).square().sum().item()
        ),
        "structural_milestone/task_negative_energy": float(
            task_actor.clamp_max(0.0).square().sum().item()
        ),
        "structural_milestone/segment_positive_energy": float(
            segment_actor.clamp_min(0.0).square().sum().item()
        ),
        "structural_milestone/segment_negative_energy": float(
            segment_actor.clamp_max(0.0).square().sum().item()
        ),
        "structural_milestone/positive_tokens": float(
            (weighted_segment > 0).sum().item()
        ),
        "structural_milestone/negative_tokens": float(
            (weighted_segment < 0).sum().item()
        ),
        "structural_milestone/informative_task_groups": float(
            informative_task_groups
        ),
        "structural_milestone/effective_task_information": float(
            effective_task_information
        ),
        "structural_milestone/task_evidence_reliability": float(
            task_evidence_reliability
        ),
    }
    if phase_report is not None:
        numeric_phase_fields = {
            "reference_group_count": "reference_group_count",
            "acquisition_share": "acquisition_share",
            "mature_share": "mature_share",
            "mature_minus_acquisition": "mature_minus_acquisition",
            "contrast_standard_error": "contrast_standard_error",
            "probability_mature_ge_acquisition": (
                "probability_mature_ge_acquisition"
            ),
            "readiness_probability_floor": "readiness_probability_floor",
            "readiness_streak": "readiness_streak",
            "rollback_streak": "rollback_streak",
            "structural_scale": "structural_scale",
            "task_efficiency": "task_efficiency",
            "task_efficiency_standard_error": (
                "task_efficiency_standard_error"
            ),
            "task_efficiency_effective_groups": (
                "task_efficiency_effective_groups"
            ),
            "task_efficiency_anchor": "task_efficiency_anchor",
            "task_efficiency_anchor_standard_error": (
                "task_efficiency_anchor_standard_error"
            ),
            "task_efficiency_anchor_observation_step": (
                "task_efficiency_anchor_observation_step"
            ),
            "decline_probability": "decline_probability",
            "improvement_probability": "improvement_probability",
            "decline_streak": "decline_streak",
            "recovery_streak": "recovery_streak",
            "last_transition_step": "last_transition_step",
            "cooldown_until": "cooldown_until",
        }
        for metric_name, report_name in numeric_phase_fields.items():
            if report_name in phase_report:
                metrics[f"structural_phase/{metric_name}"] = float(
                    phase_report[report_name]
                )
        for metric_name in (
            "evidence_ready",
            "refinement_ready",
            "confidently_degraded",
            "confidently_improved",
            "active",
            "controlled",
        ):
            if metric_name in phase_report:
                metrics[f"structural_phase/{metric_name}"] = float(
                    bool(phase_report[metric_name])
                )
        for group in evidence_rows:
            group["adaptive_objective_phase"] = str(
                phase_report.get("phase", "unknown")
            )
            group["adaptive_objective_active"] = bool(
                phase_report.get("active", False)
            )
    for success_count, group_count in enumerate(lifecycle_group_counts):
        metrics[f"structural_milestone/lifecycle_K{success_count}_groups"] = float(
            group_count
        )
    return data, metrics, evidence_rows
