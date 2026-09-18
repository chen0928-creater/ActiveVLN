"""Checkpointable risk-set flow credit for ActiveVLN GRPO.

The controller implements the V16 group-conditional firewall:

1. historical Uniform/reference evidence is used only for acquisition;
2. current actor credit is estimated only inside the current episode's fixed
   G=4 sibling group from the already-computed task GRPO advantage;
3. only after actor credit is frozen are current reference observations added
   to the capability-flow model used by future sampling decisions.

The model is deliberately CPU-resident and stores sufficient statistics only.
It does not retain tensors, observations, KV caches, or autograd graphs.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from verl import DataProto


REFERENCE_ROLES = frozenset({"uniform", "moving_reference_uniform"})
TERMINAL_TYPES = frozenset({"goal_entry", "correct_stop"})


def _finite(value: Any, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite risk-set-flow {name}: {value}")
    return value


def _reference_role(role: Any) -> bool:
    return str(role) in REFERENCE_ROLES


def _group_balance(
    *, positive_count: int, risk_count: int, group_size: int = 4
) -> float:
    """Support-aware binary contrast weight for one fixed-size group."""

    positive_count = int(positive_count)
    risk_count = int(risk_count)
    group_size = int(group_size)
    if group_size <= 0 or not 0 <= positive_count <= risk_count <= group_size:
        raise ValueError(
            "invalid risk-set-flow group counts: "
            f"positive={positive_count}, risk={risk_count}, group={group_size}"
        )
    if risk_count == 0:
        return 0.0
    p = positive_count / float(risk_count)
    coverage = risk_count / float(group_size)
    return coverage * 4.0 * p * (1.0 - p)


def _actor_spans(info: Mapping[str, Any], mask: torch.Tensor) -> list[dict]:
    spans = list(info.get("policy_action_token_spans") or [])
    output = []
    previous_end = 0
    for expected_turn, span in enumerate(spans):
        turn = int(span.get("turn_index", -1))
        start = int(span.get("start", -1))
        end = int(span.get("end", -1))
        if turn != expected_turn:
            raise ValueError("risk-set-flow action turns are not contiguous")
        if start < previous_end or end <= start or end > mask.numel():
            raise ValueError(
                f"invalid risk-set-flow actor span {turn}: {start}:{end}"
            )
        if not bool(mask[start:end].all().item()):
            raise RuntimeError(
                "risk-set-flow span contains replay-prefix/non-policy tokens"
            )
        output.append({"turn": turn, "start": start, "end": end})
        previous_end = end
    return output


def _event_map(events: Sequence[Mapping[str, Any]], span_count: int) -> dict[int, dict]:
    output: dict[int, dict] = {}
    previous_index = -1
    previous_turn = -1
    for raw in events:
        milestone_index = int(raw.get("milestone_index", -1))
        turn = int(raw.get("decision_turn", -1))
        event_type = str(raw.get("type", "unknown"))
        if event_type in TERMINAL_TYPES:
            # V16 consumes terminal events only from the independent channel.
            continue
        if milestone_index <= previous_index or turn < previous_turn:
            raise ValueError("risk-set-flow route events are not ordered")
        if turn < 0 or turn >= span_count:
            raise ValueError(
                "risk-set-flow route event has no actor-token span: "
                f"turn={turn}, spans={span_count}"
            )
        output[milestone_index] = {
            "milestone_index": milestone_index,
            "turn": turn,
            "type": event_type,
        }
        previous_index = milestone_index
        previous_turn = turn
    return output


def _terminal_event_map(
    structural: Mapping[str, Any], span_count: int
) -> dict[str, dict]:
    raw_events = list(structural.get("terminal_events") or [])
    # Compatibility for diagnostic/unit-test inputs.  V16 production runs
    # require the independent channel and validate that requirement below.
    if not raw_events and not bool(
        structural.get("independent_terminal_edges", False)
    ):
        raw_events = [
            event
            for event in list(structural.get("events") or [])
            if str(event.get("type", "")) in TERMINAL_TYPES
        ]
    output = {}
    previous_turn = -1
    for raw in raw_events:
        event_type = str(raw.get("type", ""))
        if event_type not in TERMINAL_TYPES:
            raise ValueError(
                f"unexpected independent terminal event: {event_type!r}"
            )
        turn = int(raw.get("decision_turn", -1))
        if turn < previous_turn or turn < 0 or turn >= span_count:
            raise ValueError(
                "independent terminal event has no ordered actor span: "
                f"type={event_type}, turn={turn}, spans={span_count}"
            )
        if event_type in output:
            raise ValueError(f"duplicate terminal event: {event_type}")
        output[event_type] = {
            "type": event_type,
            "turn": turn,
        }
        previous_turn = turn
    return output


def _progress_band(route_s: float, terminal_s: float) -> int:
    """Map route progress to one of three scale-free structural strata."""

    if terminal_s <= 0.0:
        return 0
    fraction = min(1.0, max(0.0, float(route_s) / float(terminal_s)))
    return min(2, int(3.0 * fraction))


def _edge_key(length_bin: int, edge_type: str, progress_band: int) -> str:
    return f"B{int(length_bin)}|{str(edge_type)}|P{int(progress_band)}"


class RiskSetFlowController:
    """Sampling posterior plus within-group token-level transition credit."""

    schema_version = (
        "activevln.risk_set_flow.group_conditional_local_horizon_v3"
    )

    def __init__(
        self,
        *,
        decay: float = 0.85,
        decay_period: int = 20,
        prior_information: float = 1.0,
    ) -> None:
        self.decay = _finite(decay, "decay")
        self.decay_period = int(decay_period)
        self.prior_information = _finite(
            prior_information, "prior_information"
        )
        if not 0.0 < self.decay <= 1.0:
            raise ValueError("risk-set-flow decay must be in (0, 1]")
        if self.decay_period <= 0:
            raise ValueError("risk-set-flow decay_period must be positive")
        if self.prior_information <= 0.0:
            raise ValueError(
                "risk-set-flow prior_information must be positive"
            )
        self.stats: dict[str, dict[str, Any]] = {}
        self.last_decay_step = 0
        self.last_applied_step = 0
        self.last_report: dict[str, Any] | None = None

    def _new_stat(
        self, *, length_bin: int, edge_type: str, progress_band: int
    ) -> dict[str, Any]:
        return {
            "length_bin": int(length_bin),
            "edge_type": str(edge_type),
            "progress_band": int(progress_band),
            "eligible": 0.0,
            "risk": 0.0,
            "transition": 0.0,
            # Each mixed sibling group contributes one effective observation
            # to each arm.  Siblings are never treated as independent trials.
            "plus_units": 0.0,
            "plus_success": 0.0,
            "minus_units": 0.0,
            "minus_success": 0.0,
            "mixed_groups": 0.0,
            "cost_units": 0.0,
            "simulator_cost": 0.0,
        }

    def _decay_if_due(self, step: int) -> None:
        while int(step) - self.last_decay_step >= self.decay_period:
            for stat in self.stats.values():
                for name in (
                    "eligible",
                    "risk",
                    "transition",
                    "plus_units",
                    "plus_success",
                    "minus_units",
                    "minus_success",
                    "mixed_groups",
                    "cost_units",
                    "simulator_cost",
                ):
                    stat[name] = float(stat[name]) * self.decay
            self.last_decay_step += self.decay_period

    def _model(self, key: str, *, terminal: bool = False) -> dict[str, float]:
        stat = self.stats.get(key)
        if stat is None:
            return {
                "v_plus": 0.0,
                "v_minus": 0.0,
                "downstream_gap": 0.0,
                "effective_information": 0.0,
                "reliability": 0.0,
            }
        plus_units = float(stat["plus_units"])
        minus_units = float(stat["minus_units"])
        v_plus = float(stat["plus_success"]) / max(plus_units, 1.0e-12)
        v_minus = float(stat["minus_success"]) / max(minus_units, 1.0e-12)
        information = (
            2.0
            * plus_units
            * minus_units
            / max(plus_units + minus_units, 1.0e-12)
        )
        reliability = information / (
            information + self.prior_information
        )
        return {
            "v_plus": v_plus,
            "v_minus": v_minus,
            "downstream_gap": 1.0
            if terminal
            else max(0.0, v_plus - v_minus),
            "effective_information": information,
            "reliability": 1.0 if terminal else reliability,
        }

    @staticmethod
    def _record(info: Mapping[str, Any], uid: Any, row_index: int, mask: torch.Tensor) -> dict:
        structural = info.get("structural_milestones") or {}
        spans = _actor_spans(info, mask) if bool(mask.any().item()) else []
        plan = list(structural.get("plan") or [])
        if not plan:
            raise RuntimeError("risk-set-flow requires the structural plan")
        if bool(structural.get("independent_terminal_edges", False)) is False:
            raise RuntimeError(
                "risk-set-flow requires independent_terminal_edges=true"
            )
        # A deliberately masked 0/4 row is diagnostic-only.  Its physical
        # events have no exact actor-token support after collation and must
        # not be allowed to update either flow credit or the reference model.
        events = (
            _event_map(structural.get("events") or [], len(spans))
            if spans
            else {}
        )
        terminal_events = (
            _terminal_event_map(structural, len(spans)) if spans else {}
        )
        length_bin = int(info.get("initial_normal_length_bin", -1))
        if not 0 <= length_bin < 5:
            raise RuntimeError(
                f"risk-set-flow requires a valid length bin, got {length_bin}"
            )
        return {
            "uid": str(uid),
            "row_index": int(row_index),
            "episode_id": int(info.get("episode_id", -1)),
            "task_success": bool(info.get("task_success", False)),
            "is_rbs": bool(info.get("rbs_is_sample", False)),
            "length_bin": length_bin,
            "frontier_role": str(
                info.get("initial_normal_frontier_role", "unknown")
            ),
            "precommitted_fixed_g4": bool(
                info.get("precommitted_fixed_g4", False)
            ),
            "dynamic_resample_rounds": int(
                info.get("dynamic_resample_rounds", 0)
            ),
            "final_env_actions": int(info.get("env_local_step", 0)),
            "spans": spans,
            "plan": plan,
            "prefix_count": int(structural.get("prefix_completed_count", 0)),
            "events": events,
            "terminal_events": terminal_events,
            "terminal_prefix_entry": bool(
                structural.get("terminal_prefix_goal_entry", False)
            ),
        }

    @staticmethod
    def _route_edges(record: Mapping[str, Any]) -> dict[int, dict]:
        plan = list(record["plan"])
        if not record["spans"]:
            return {}
        terminal_s = max(float(row.get("route_s", 0.0)) for row in plan)
        prefix_count = int(record["prefix_count"])
        events = record["events"]
        spans = record["spans"]
        output = {}
        for milestone_index, milestone in enumerate(plan):
            edge_type = str(milestone.get("type", "unknown"))
            if edge_type in TERMINAL_TYPES or milestone_index < prefix_count:
                continue
            if milestone_index == prefix_count:
                at_risk = True
                start_turn = 0
            else:
                predecessor = events.get(milestone_index - 1)
                at_risk = predecessor is not None
                start_turn = (
                    int(predecessor["turn"]) + 1 if predecessor else 0
                )
            transition_event = events.get(milestone_index)
            transitioned = transition_event is not None
            end_turn = (
                int(transition_event["turn"])
                if transitioned
                else len(spans) - 1
            )
            if at_risk and spans and start_turn > end_turn:
                # Two physical milestones may complete inside one generated
                # action chunk.  Attribute both to that exact chunk.
                start_turn = end_turn
            progress = _progress_band(
                float(milestone.get("route_s", 0.0)), terminal_s
            )
            key = _edge_key(record["length_bin"], edge_type, progress)
            output[milestone_index] = {
                "key": key,
                "milestone_index": milestone_index,
                "edge_type": edge_type,
                "progress_band": progress,
                "at_risk": bool(at_risk),
                "transitioned": bool(transitioned),
                "start_turn": int(start_turn),
                "end_turn": int(end_turn),
            }
        return output

    @staticmethod
    def _terminal_edge(record: Mapping[str, Any]) -> dict:
        goal_event = record["terminal_events"].get("goal_entry")
        at_risk = bool(
            record["spans"]
            and (goal_event is not None or record["terminal_prefix_entry"])
        )
        start_turn = (
            int(goal_event["turn"])
            if goal_event is not None
            else 0
        )
        return {
            "key": _edge_key(record["length_bin"], "correct_stop", 3),
            "edge_type": "correct_stop",
            "progress_band": 3,
            "at_risk": at_risk,
            "transitioned": bool(record["task_success"]),
            "start_turn": start_turn,
            "end_turn": len(record["spans"]) - 1,
        }

    @staticmethod
    def _add_span_value(
        total: torch.Tensor,
        count: torch.Tensor,
        record: Mapping[str, Any],
        edge: Mapping[str, Any],
        value: float,
        *,
        gamma: float,
    ) -> int:
        spans = record["spans"]
        start_turn = max(0, int(edge["start_turn"]))
        end_turn = min(len(spans) - 1, int(edge["end_turn"]))
        if not spans or end_turn < start_turn:
            return 0
        tokens = 0
        row = int(record["row_index"])
        for turn in range(start_turn, end_turn + 1):
            start = int(spans[turn]["start"])
            end = int(spans[turn]["end"])
            # Preserve V15's causal segment decay: the action chunk that
            # completes (or finally fails to complete) the transition receives
            # full credit, while earlier decisions in the same span receive a
            # geometrically smaller share.
            turn_value = float(value) * float(gamma) ** (end_turn - turn)
            total[row, start:end] += turn_value
            count[row, start:end] += 1.0
            tokens += end - start
        return tokens

    def _update_stat(
        self,
        *,
        key: str,
        prototype: Mapping[str, Any],
        eligible: int,
        risk_rows: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
        group_cost: float,
    ) -> None:
        stat = self.stats.setdefault(
            key,
            self._new_stat(
                length_bin=int(prototype["length_bin"]),
                edge_type=str(prototype["edge_type"]),
                progress_band=int(prototype["progress_band"]),
            ),
        )
        stat["eligible"] += float(eligible)
        stat["risk"] += float(len(risk_rows))
        positives = [
            record
            for record, edge in risk_rows
            if bool(edge["transitioned"])
        ]
        negatives = [
            record
            for record, edge in risk_rows
            if not bool(edge["transitioned"])
        ]
        stat["transition"] += float(len(positives))
        stat["cost_units"] += 1.0
        stat["simulator_cost"] += float(group_cost)
        if positives and negatives:
            stat["plus_units"] += 1.0
            stat["minus_units"] += 1.0
            stat["plus_success"] += sum(
                float(record["task_success"]) for record in positives
            ) / len(positives)
            stat["minus_success"] += sum(
                float(record["task_success"]) for record in negatives
            ) / len(negatives)
            stat["mixed_groups"] += 1.0

    def residual_report(self, *, step: int) -> dict[str, Any]:
        rows = []
        bins = {
            length_bin: {
                "length_bin": length_bin,
                "edge_count": 0,
                "residual_priority": 0.0,
                "dominant_edge": None,
            }
            for length_bin in range(5)
        }
        for key, stat in sorted(self.stats.items()):
            eligible = float(stat["eligible"])
            risk = float(stat["risk"])
            transition = float(stat["transition"])
            reach_probability = risk / max(eligible, 1.0e-12)
            transition_probability = transition / max(risk, 1.0e-12)
            residual_mass = reach_probability * (1.0 - transition_probability)
            contrast = 1.0 - transition_probability**4 - (
                1.0 - transition_probability
            ) ** 4
            terminal = str(stat["edge_type"]) == "correct_stop"
            model = self._model(key, terminal=terminal)
            # Screening is optimistic; deployment remains governed by the
            # separate conservative multi-resource uplift gate.
            downstream_ucb = (
                1.0
                if terminal
                else min(
                    1.0,
                    model["downstream_gap"]
                    + math.sqrt(
                        1.0 / (model["effective_information"] + 1.0)
                    ),
                )
            )
            mean_cost = float(stat["simulator_cost"]) / max(
                float(stat["cost_units"]), 1.0e-12
            )
            priority = (
                residual_mass
                * max(0.0, contrast)
                * downstream_ucb
                / max(1.0, mean_cost)
            )
            row = {
                "key": key,
                "length_bin": int(stat["length_bin"]),
                "edge_type": str(stat["edge_type"]),
                "progress_band": int(stat["progress_band"]),
                "eligible": eligible,
                "risk": risk,
                "transition": transition,
                "reach_probability": reach_probability,
                "transition_probability": transition_probability,
                "residual_mass": residual_mass,
                "contrast_availability_g4": max(0.0, contrast),
                "downstream_gap": model["downstream_gap"],
                "downstream_ucb": downstream_ucb,
                "effective_information": model["effective_information"],
                "reliability": model["reliability"],
                "mean_simulator_cost": mean_cost,
                "residual_priority": priority,
            }
            rows.append(row)
            bin_row = bins[int(stat["length_bin"])]
            bin_row["edge_count"] += 1
            if priority > float(bin_row["residual_priority"]):
                bin_row["residual_priority"] = priority
                bin_row["dominant_edge"] = key
        return {
            "step": int(step),
            "temporal_firewall": True,
            "actor_group_size": 4,
            "bins": [bins[index] for index in range(5)],
            "edges": rows,
        }

    def apply(
        self,
        data: DataProto,
        config: Mapping[str, Any],
        *,
        step: int,
    ) -> tuple[DataProto, dict[str, float], list[dict], dict[str, Any]]:
        if not bool(config.get("enable", False)):
            return data, {}, [], self.residual_report(step=step)
        if int(step) <= self.last_applied_step:
            raise RuntimeError(
                "risk-set-flow step must be strictly increasing: "
                f"{step} <= {self.last_applied_step}"
            )
        self._decay_if_due(int(step))
        max_absolute_rms = _finite(
            config.get("max_absolute_rms", 1.0), "max_absolute_rms"
        )
        max_relative_rms = _finite(
            config.get("max_relative_rms", 1.0), "max_relative_rms"
        )
        flow_lambda = _finite(config.get("lambda", 1.0), "lambda")
        warmup_steps = int(config.get("warmup_steps", 0))
        gamma = _finite(config.get("gamma", 0.95), "gamma")
        if max_absolute_rms <= 0.0 or max_relative_rms <= 0.0:
            raise ValueError("risk-set-flow RMS caps must be positive")
        if flow_lambda < 0.0:
            raise ValueError("risk-set-flow lambda must be non-negative")
        if warmup_steps < 0:
            raise ValueError("risk-set-flow warmup_steps must be non-negative")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("risk-set-flow gamma must be in (0, 1]")

        required = {"advantages", "returns"}
        if not required.issubset(data.batch.keys()):
            raise RuntimeError("risk-set-flow requires advantages and returns")
        mask_key = (
            "loss_mask"
            if "loss_mask" in data.batch
            else "action_mask"
            if "action_mask" in data.batch
            else None
        )
        if mask_key is None:
            raise RuntimeError("risk-set-flow requires loss_mask/action_mask")
        advantages = data.batch["advantages"]
        response_length = int(advantages.shape[-1])
        actor_mask = data.batch[mask_key][:, -response_length:].bool()
        if actor_mask.shape != advantages.shape:
            raise RuntimeError("risk-set-flow actor mask shape mismatch")
        if "replay_prefix_mask" in data.batch:
            replay = data.batch["replay_prefix_mask"][:, -response_length:].bool()
            if bool(torch.any(actor_mask & replay).item()):
                raise RuntimeError("risk-set-flow replay prefix enters actor loss")
        if "uid" not in data.non_tensor_batch or "info" not in data.non_tensor_batch:
            raise RuntimeError("risk-set-flow requires uid and info metadata")

        records = []
        for row, (uid, info) in enumerate(
            zip(data.non_tensor_batch["uid"], data.non_tensor_batch["info"])
        ):
            records.append(self._record(info, uid, row, actor_mask[row]))
        groups = defaultdict(list)
        for record in records:
            groups[record["uid"]].append(record)
        if any(len(rows) != 4 for rows in groups.values()):
            sizes = {uid: len(rows) for uid, rows in groups.items()}
            raise RuntimeError(
                f"risk-set-flow actor groups must remain fixed G=4: {sizes}"
            )

        # Standard outcome-GRPO broadcasts one scalar advantage over every
        # actor token in a trajectory.  Taking the actor-token mean keeps this
        # definition explicit and remains well-defined if a future estimator
        # produces token-varying task advantages.
        trajectory_advantages: dict[int, float] = {}
        for record in records:
            row = int(record["row_index"])
            row_mask = actor_mask[row]
            trajectory_advantages[row] = (
                float(advantages[row][row_mask].float().mean().item())
                if bool(row_mask.any().item())
                else 0.0
            )

        flow_sum = torch.zeros_like(advantages, dtype=torch.float32)
        flow_count = torch.zeros_like(advantages, dtype=torch.float32)
        evidence = []
        pending_updates = []
        credited_edges = 0
        terminal_groups = 0
        truncated_failure_branches = 0
        truncated_failure_turns = 0
        lagged_stats = copy.deepcopy(self.stats)

        # Historical statistics are frozen while current credit is formed.
        # They are read below for sampling diagnostics only and never enter
        # ``value`` or any actor tensor.
        live_stats = self.stats
        self.stats = lagged_stats
        try:
            for uid, group in groups.items():
                episodes = {row["episode_id"] for row in group}
                length_bins = {row["length_bin"] for row in group}
                roles = {row["frontier_role"] for row in group}
                if len(episodes) != 1 or len(length_bins) != 1 or len(roles) != 1:
                    raise RuntimeError(
                        f"risk-set-flow group metadata mismatch for {uid}"
                    )
                role = next(iter(roles))
                if role in {
                    "moving_frontier_trial",
                    "moving_frontier_marginal",
                }:
                    if not all(
                        row["precommitted_fixed_g4"] for row in group
                    ) or any(
                        row["dynamic_resample_rounds"] != 0 for row in group
                    ):
                        raise RuntimeError(
                            "V16 intervention was selected/replaced after "
                            f"observing outcomes: uid={uid}, role={role}"
                        )
                route_by_row = {
                    row["row_index"]: self._route_edges(row) for row in group
                }
                plan_signatures = {
                    tuple(str(item.get("type", "")) for item in row["plan"])
                    for row in group
                }
                if len(plan_signatures) != 1:
                    raise RuntimeError(
                        f"risk-set-flow sibling plans differ for {uid}"
                    )
                group_row = {
                    "uid": uid,
                    "episode_id": next(iter(episodes)),
                    "length_bin": next(iter(length_bins)),
                    "frontier_role": next(iter(roles)),
                    "task_success_count": sum(
                        int(row["task_success"]) for row in group
                    ),
                    "edges": [],
                }
                max_milestones = max(
                    (max(edges.keys()) if edges else -1)
                    for edges in route_by_row.values()
                )
                for milestone_index in range(max_milestones + 1):
                    observations = [
                        (row, route_by_row[row["row_index"]][milestone_index])
                        for row in group
                        if milestone_index
                        in route_by_row[row["row_index"]]
                    ]
                    if not observations:
                        continue
                    risk_rows = [
                        pair for pair in observations if pair[1]["at_risk"]
                    ]
                    positives = [
                        pair for pair in risk_rows if pair[1]["transitioned"]
                    ]
                    negatives = [
                        pair for pair in risk_rows if not pair[1]["transitioned"]
                    ]
                    key = str(observations[0][1]["key"])
                    model = self._model(key)
                    positive_task_advantage = (
                        float(
                            np.mean(
                                [
                                    trajectory_advantages[
                                        int(row["row_index"])
                                    ]
                                    for row, _ in positives
                                ]
                            )
                        )
                        if positives
                        else 0.0
                    )
                    negative_task_advantage = (
                        float(
                            np.mean(
                                [
                                    trajectory_advantages[
                                        int(row["row_index"])
                                    ]
                                    for row, _ in negatives
                                ]
                            )
                        )
                        if negatives
                        else 0.0
                    )
                    raw_beta = (
                        positive_task_advantage - negative_task_advantage
                        if positives and negatives
                        else 0.0
                    )
                    beta = max(0.0, raw_beta)
                    p = (
                        len(positives) / float(len(risk_rows))
                        if risk_rows
                        else 0.0
                    )
                    risk_coverage = len(risk_rows) / 4.0
                    balance = _group_balance(
                        positive_count=len(positives),
                        risk_count=len(risk_rows),
                        group_size=4,
                    )
                    positive_latencies = sorted(
                        max(
                            0,
                            int(edge["end_turn"])
                            - int(edge["start_turn"]),
                        )
                        for _, edge in positives
                    )
                    # The upper median is deterministic and conservative for
                    # the tiny G=4 group: a failed sibling gets at least as
                    # much local decision time as half of successful siblings,
                    # without extending its edge to the trajectory end.
                    failure_horizon = (
                        positive_latencies[len(positive_latencies) // 2]
                        if positive_latencies
                        else 0
                    )
                    negative_original_end_turns = []
                    negative_credit_end_turns = []
                    group_truncated_branches = 0
                    group_truncated_turns = 0
                    trained = bool(positives and negatives and beta > 0.0)
                    if trained:
                        for row, edge in risk_rows:
                            centered = float(edge["transitioned"]) - p
                            value = balance * beta * centered
                            credit_edge = edge
                            if not bool(edge["transitioned"]):
                                original_end = int(edge["end_turn"])
                                local_end = min(
                                    original_end,
                                    int(edge["start_turn"])
                                    + int(failure_horizon),
                                )
                                credit_edge = dict(edge)
                                credit_edge["end_turn"] = local_end
                                negative_original_end_turns.append(original_end)
                                negative_credit_end_turns.append(local_end)
                                removed = max(0, original_end - local_end)
                                group_truncated_branches += int(removed > 0)
                                group_truncated_turns += removed
                            self._add_span_value(
                                flow_sum,
                                flow_count,
                                row,
                                credit_edge,
                                value,
                                gamma=gamma,
                            )
                        truncated_failure_branches += group_truncated_branches
                        truncated_failure_turns += group_truncated_turns
                        credited_edges += 1
                    group_row["edges"].append(
                        {
                            "milestone_index": milestone_index,
                            "key": key,
                            "edge_type": observations[0][1]["edge_type"],
                            "risk_branches": len(risk_rows),
                            "transition_branches": len(positives),
                            "trained": trained,
                            "group_positive_task_advantage": positive_task_advantage,
                            "group_negative_task_advantage": negative_task_advantage,
                            "group_raw_beta": raw_beta,
                            "group_beta": beta,
                            "group_transition_probability": p,
                            "group_risk_coverage": risk_coverage,
                            "group_balance": balance,
                            "positive_latency_turns": positive_latencies,
                            "failure_horizon_turns": failure_horizon,
                            "negative_original_end_turns": negative_original_end_turns,
                            "negative_credit_end_turns": negative_credit_end_turns,
                            "truncated_failure_branches": group_truncated_branches,
                            "truncated_failure_turns": group_truncated_turns,
                            # Historical quantities are diagnostics for the
                            # acquisition controller only.  Their explicit
                            # names prevent treating them as actor weights.
                            "lagged_downstream_gap": model["downstream_gap"],
                            "lagged_reliability": model["reliability"],
                            "history_used_for_actor_credit": False,
                        }
                    )
                    if _reference_role(role) and not any(
                        row["is_rbs"] for row in group
                    ):
                        pending_updates.append(
                            (
                                key,
                                {
                                    "length_bin": next(iter(length_bins)),
                                    "edge_type": observations[0][1]["edge_type"],
                                    "progress_band": observations[0][1]["progress_band"],
                                },
                                len(observations),
                                risk_rows,
                                float(
                                    np.mean(
                                        [row["final_env_actions"] for row in group]
                                    )
                                ),
                            )
                        )

                terminal_observations = [
                    (row, self._terminal_edge(row)) for row in group
                ]
                terminal_risk = [
                    pair
                    for pair in terminal_observations
                    if pair[1]["at_risk"]
                ]
                terminal_success = [
                    pair
                    for pair in terminal_risk
                    if pair[1]["transitioned"]
                ]
                terminal_failure = [
                    pair
                    for pair in terminal_risk
                    if not pair[1]["transitioned"]
                ]
                terminal_trained = bool(
                    terminal_success and terminal_failure
                )
                if terminal_trained:
                    p = len(terminal_success) / float(len(terminal_risk))
                    for row, edge in terminal_risk:
                        # For goal_entry -> correct_stop, T is exactly final
                        # task success.  The entrant-only centered contrast is
                        # therefore analytic and needs neither a historical
                        # downstream estimate nor small-G standardization.
                        value = float(edge["transitioned"]) - p
                        self._add_span_value(
                            flow_sum,
                            flow_count,
                            row,
                            edge,
                            value,
                            gamma=gamma,
                        )
                    credited_edges += 1
                    terminal_groups += 1
                terminal_key = terminal_observations[0][1]["key"]
                group_row["terminal_edge"] = {
                    "key": terminal_key,
                    "entrant_branches": len(terminal_risk),
                    "successful_entrants": len(terminal_success),
                    "failed_entrants": len(terminal_failure),
                    "trained": terminal_trained,
                    "group_transition_probability": (
                        len(terminal_success) / float(len(terminal_risk))
                        if terminal_risk
                        else 0.0
                    ),
                    "downstream_gap": 1.0,
                    "reliability": 1.0 if terminal_trained else 0.0,
                    "history_used_for_actor_credit": False,
                }
                if _reference_role(role) and not any(
                    row["is_rbs"] for row in group
                ):
                    pending_updates.append(
                        (
                            terminal_key,
                            {
                                "length_bin": next(iter(length_bins)),
                                "edge_type": "correct_stop",
                                "progress_band": 3,
                            },
                            sum(bool(row["spans"]) for row in group),
                            terminal_risk,
                            float(
                                np.mean(
                                    [row["final_env_actions"] for row in group]
                                )
                            ),
                        )
                    )
                evidence.append(group_row)
        finally:
            self.stats = live_stats

        raw_flow = torch.where(
            flow_count > 0,
            flow_sum / flow_count.clamp_min(1.0),
            torch.zeros_like(flow_sum),
        )
        raw_flow *= actor_mask
        credited_mask = flow_count > 0
        credited_tokens = int(credited_mask.sum().item())
        actor_tokens = int(actor_mask.sum().item())
        flow_rms = (
            float(raw_flow[credited_mask].square().mean().sqrt().item())
            if credited_tokens
            else 0.0
        )
        task_rms = (
            float(
                advantages[actor_mask].float().square().mean().sqrt().item()
            )
            if actor_tokens
            else 0.0
        )
        absolute_scale = (
            min(1.0, max_absolute_rms / max(flow_rms, 1.0e-12))
            if credited_tokens
            else 0.0
        )
        relative_scale = 1.0
        if credited_tokens and task_rms > 0.0:
            relative_scale = min(
                1.0,
                max_relative_rms * task_rms / max(flow_rms, 1.0e-12),
            )
        warmup_active = int(step) <= warmup_steps
        effective_lambda = (
            0.0
            if warmup_active
            else flow_lambda * min(absolute_scale, relative_scale)
        )
        weighted_flow = raw_flow.to(advantages.dtype) * effective_lambda
        data.batch["task_trajectory_advantages"] = advantages.clone()
        data.batch["risk_set_flow_advantages"] = weighted_flow
        combined = (advantages + weighted_flow) * actor_mask.to(advantages.dtype)
        data.batch["advantages"] = combined
        data.batch["returns"] = combined.clone()

        # Preserve enough group-level evidence to decide whether a future
        # update-level conflict treatment is warranted.  V16 records these
        # quantities but deliberately performs no gradient projection.
        evidence_by_uid = {row["uid"]: row for row in evidence}
        for uid, group in groups.items():
            indices = [int(row["row_index"]) for row in group]
            local_mask = actor_mask[indices]
            local_task = advantages[indices].float() * local_mask
            local_flow = weighted_flow[indices].float() * local_mask
            local_credited = credited_mask[indices] & local_mask
            evidence_by_uid[uid]["actor_signal"] = {
                "actor_tokens": int(local_mask.sum().item()),
                "flow_credited_tokens": int(local_credited.sum().item()),
                "task_positive_energy": float(
                    local_task.clamp_min(0.0).square().sum().item()
                ),
                "task_negative_energy": float(
                    local_task.clamp_max(0.0).square().sum().item()
                ),
                "flow_positive_energy": float(
                    local_flow.clamp_min(0.0).square().sum().item()
                ),
                "flow_negative_energy": float(
                    local_flow.clamp_max(0.0).square().sum().item()
                ),
                "task_flow_dot": float(
                    torch.sum(local_task * local_flow).item()
                ),
                "precommitted_fixed_g4": bool(
                    all(row["precommitted_fixed_g4"] for row in group)
                ),
                "dynamic_resample_rounds": int(
                    sum(row["dynamic_resample_rounds"] for row in group)
                ),
                "simulator_actions": int(
                    sum(row["final_env_actions"] for row in group)
                ),
            }

        # Only now may current Uniform/reference data affect future steps.
        for key, prototype, eligible, risk_rows, group_cost in pending_updates:
            self._update_stat(
                key=key,
                prototype=prototype,
                eligible=eligible,
                risk_rows=risk_rows,
                group_cost=group_cost,
            )
        self.last_applied_step = int(step)
        residual = self.residual_report(step=step)
        task_actor = advantages[actor_mask].float()
        flow_actor = weighted_flow[actor_mask].float()
        task_flow_dot = float(torch.sum(task_actor * flow_actor).item())
        task_norm = float(torch.linalg.vector_norm(task_actor).item())
        flow_norm = float(torch.linalg.vector_norm(flow_actor).item())
        task_flow_cosine = (
            task_flow_dot / (task_norm * flow_norm)
            if task_norm > 0.0 and flow_norm > 0.0
            else 0.0
        )
        metrics = {
            "risk_set_flow/enabled": 1.0,
            "risk_set_flow/temporal_firewall": 1.0,
            "risk_set_flow/history_sampling_only": 1.0,
            "risk_set_flow/group_conditional_credit": 1.0,
            "risk_set_flow/fixed_actor_group_size": 4.0,
            "risk_set_flow/groups": float(len(groups)),
            "risk_set_flow/reference_updates": float(len(pending_updates)),
            "risk_set_flow/credited_edges": float(credited_edges),
            "risk_set_flow/terminal_mixed_groups": float(terminal_groups),
            "risk_set_flow/truncated_failure_branches": float(
                truncated_failure_branches
            ),
            "risk_set_flow/truncated_failure_turns": float(
                truncated_failure_turns
            ),
            "risk_set_flow/actor_tokens": float(actor_tokens),
            "risk_set_flow/credited_actor_tokens": float(credited_tokens),
            "risk_set_flow/credited_actor_ratio": float(
                credited_tokens / max(1, actor_tokens)
            ),
            "risk_set_flow/raw_rms": float(flow_rms),
            "risk_set_flow/task_rms": float(task_rms),
            "risk_set_flow/configured_lambda": float(flow_lambda),
            "risk_set_flow/warmup_steps": float(warmup_steps),
            "risk_set_flow/warmup_active": float(warmup_active),
            "risk_set_flow/absolute_rms_scale": float(absolute_scale),
            "risk_set_flow/relative_rms_scale": float(relative_scale),
            "risk_set_flow/effective_lambda": float(effective_lambda),
            "risk_set_flow/positive_tokens": float((weighted_flow > 0).sum().item()),
            "risk_set_flow/negative_tokens": float((weighted_flow < 0).sum().item()),
            "risk_set_flow/task_flow_dot": task_flow_dot,
            "risk_set_flow/task_flow_cosine": task_flow_cosine,
            "risk_set_flow/task_energy": float(task_norm * task_norm),
            "risk_set_flow/flow_energy": float(flow_norm * flow_norm),
        }
        self.last_report = {
            "step": int(step),
            "metrics": metrics,
            "residual": residual,
        }
        return data, metrics, evidence, residual

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "config": {
                "decay": self.decay,
                "decay_period": self.decay_period,
                "prior_information": self.prior_information,
            },
            "stats": copy.deepcopy(self.stats),
            "last_decay_step": self.last_decay_step,
            "last_applied_step": self.last_applied_step,
            "last_report": copy.deepcopy(self.last_report),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema_version") != self.schema_version:
            raise RuntimeError(
                f"unsupported risk-set-flow state: {state.get('schema_version')}"
            )
        expected = {
            "decay": self.decay,
            "decay_period": self.decay_period,
            "prior_information": self.prior_information,
        }
        if dict(state.get("config") or {}) != expected:
            raise RuntimeError(
                "risk-set-flow configuration mismatch: "
                f"saved={state.get('config')}, current={expected}"
            )
        self.stats = copy.deepcopy(dict(state.get("stats") or {}))
        self.last_decay_step = int(state.get("last_decay_step", 0))
        self.last_applied_step = int(state.get("last_applied_step", 0))
        self.last_report = copy.deepcopy(state.get("last_report"))
