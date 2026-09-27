from __future__ import annotations

import copy
import json
import math
from collections import Counter, OrderedDict, defaultdict
from typing import Any, Mapping, Sequence

import torch

from tools.rbs.pac_anchor import (
    PAC_ANCHOR_SCHEMA_VERSION,
    PACAnchorMemory,
)


ROUTE_BOTTLENECK_SCHEMA_VERSION = (
    "activevln.route_bottleneck.causal_consolidation_v2"
)
LEGACY_ROUTE_BOTTLENECK_SCHEMA_VERSION = (
    "activevln.route_bottleneck.closed_loop_capability_v1"
)


def _contiguous_spans(mask: torch.Tensor) -> list[tuple[int, int]]:
    """Return inclusive contiguous spans from a one-dimensional bool mask."""

    positions = torch.nonzero(mask.to(torch.bool), as_tuple=False).reshape(-1)
    if positions.numel() == 0:
        return []
    values = [int(value) for value in positions.tolist()]
    spans: list[tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            spans.append((start, previous))
            start = value
        previous = value
    spans.append((start, previous))
    return spans


def _normalise_action_chunk(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _rows_or_empty(value: Any) -> list[Any]:
    """Materialize list/tuple/NumPy object arrays without truth testing them."""

    if value is None:
        return []
    return list(value)


class RouteBottleneckMemory(PACAnchorMemory):
    """Causal critical-decision memory with closed-loop consolidation.

    Historical PAC routes are useful behavioral sentinels but do not contain
    enough evidence to identify a causal decision.  They are therefore frozen
    and never enter the policy-gradient constraint.  A new gradient anchor is
    admitted only from a K=1/2 group when at least two route-failed siblings
    diverge from a successful branch at an exactly matching physical/model
    prefix.  This fail-closed rule prevents terminal/low-logp heuristics from
    becoming a model-sized gradient direction.
    """

    def __init__(
        self,
        *,
        critical_chunks_per_route: int = 4,
        sentinel_period_steps: int = 10,
        retention_cooldown_steps: int = 10,
        retention_risk_threshold: float = 0.0,
        causal_min_sibling_votes: int = 2,
        online_capacity: int = 24,
        **kwargs,
    ) -> None:
        self.causal_dual_init = float(kwargs.get("dual_init", 0.05))
        super().__init__(**kwargs)
        if not 1 <= int(critical_chunks_per_route) <= 8:
            raise ValueError("critical_chunks_per_route must be in [1, 8]")
        if int(sentinel_period_steps) <= 0:
            raise ValueError("sentinel_period_steps must be positive")
        if int(retention_cooldown_steps) < 0:
            raise ValueError("retention_cooldown_steps must be nonnegative")
        if float(retention_risk_threshold) < 0.0:
            raise ValueError("retention_risk_threshold must be nonnegative")
        if int(causal_min_sibling_votes) < 1:
            raise ValueError("causal_min_sibling_votes must be positive")
        if int(online_capacity) < 1:
            raise ValueError("online_capacity must be positive")
        self.critical_chunks_per_route = int(critical_chunks_per_route)
        self.sentinel_period_steps = int(sentinel_period_steps)
        self.retention_cooldown_steps = int(retention_cooldown_steps)
        self.retention_risk_threshold = float(retention_risk_threshold)
        self.causal_min_sibling_votes = int(causal_min_sibling_votes)
        self.online_capacity = int(online_capacity)
        self.last_retention_request_step = -1
        self.last_retention_episode_id: int | None = None
        self.retention_outcome_history: list[dict[str, Any]] = []
        self.total_counterfactual_critical_chunks = 0
        self.total_fallback_critical_chunks = 0
        self.total_causal_candidates_rejected = 0
        self.causal_rejection_counts: Counter = Counter()
        self.legacy_migration_summary: dict[str, Any] = {}

    @property
    def route_config(self) -> dict[str, Any]:
        return {
            "critical_chunks_per_route": self.critical_chunks_per_route,
            "sentinel_period_steps": self.sentinel_period_steps,
            "retention_cooldown_steps": self.retention_cooldown_steps,
            "retention_risk_threshold": self.retention_risk_threshold,
            "causal_min_sibling_votes": self.causal_min_sibling_votes,
            "online_capacity": self.online_capacity,
        }

    @staticmethod
    def _branch_oracle_success(info: Mapping[str, Any]) -> bool:
        return bool(
            info.get(
                "initial_normal_branch_oracle_success",
                info.get("orcale_success", info.get("oracle_success", False)),
            )
        )

    @staticmethod
    def _candidate_key(info: Mapping[str, Any]) -> tuple[Any, ...]:
        # Parent PAC used only the final environment action list, so a new
        # causal route could collide with a frozen legacy "stop" anchor from
        # the same episode.  The full generated decision trace separates the
        # two memories without changing any model input.
        trace = tuple(RouteBottleneckMemory._trace_responses(info))
        return (
            int(info.get("initial_normal_episode_id", info.get("episode_id", -1))),
            str(info.get("state_id", "")),
            trace,
        )

    @staticmethod
    def _canonical_signature(value: Any) -> str | None:
        if not isinstance(value, Mapping):
            return None
        required = ("state_key", "rgb_sha256", "model_observation_sha256")
        if any(not value.get(key) for key in required):
            return None
        return json.dumps(value, sort_keys=True, separators=(",", ":"))

    def _predecision_signature(
        self, info: Mapping[str, Any], turn_index: int
    ) -> tuple[str | None, str]:
        if int(turn_index) == 0:
            replay_trace = _rows_or_empty(info.get("replay_trace"))
            if replay_trace:
                signature = self._canonical_signature(replay_trace[-1])
                return signature, "replay_root_signature"
            # A normal initial group is reset from the same immutable R2R
            # episode and has no generated history. The model prefix is the
            # identical instruction/initial observation by construction.
            episode_id = int(
                info.get("initial_normal_episode_id", info.get("episode_id", -1))
            )
            return f"deterministic_normal_root:{episode_id}", "normal_root"
        trace = _rows_or_empty(info.get("gen_traj"))
        if int(turn_index) > len(trace):
            return None, "missing_previous_turn"
        previous = trace[int(turn_index) - 1]
        if not isinstance(previous, Mapping):
            return None, "invalid_previous_turn"
        return (
            self._canonical_signature(previous.get("physical_state_signature")),
            "generated_prefix_signature",
        )

    @staticmethod
    def _trace_responses(info: Mapping[str, Any]) -> list[str]:
        rows = _rows_or_empty(info.get("gen_traj"))
        return [
            _normalise_action_chunk(row.get("response", ""))
            for row in rows
            if isinstance(row, Mapping)
        ]

    def _critical_turn_evidence(
        self,
        *,
        successful_info: Mapping[str, Any] | None,
        sibling_infos: Sequence[Mapping[str, Any]],
        span_count: int,
    ) -> tuple[Counter, dict[int, set[str]], dict[int, dict[str, Any]], Counter]:
        votes: Counter = Counter()
        negative_chunks: dict[int, set[str]] = defaultdict(set)
        prefix_evidence: dict[int, dict[str, Any]] = {}
        rejected: Counter = Counter()
        if successful_info is None:
            rejected["missing_success_info"] += 1
            return votes, negative_chunks, prefix_evidence, rejected
        successful_trace = self._trace_responses(successful_info)
        if not successful_trace:
            rejected["missing_success_trace"] += 1
            return votes, negative_chunks, prefix_evidence, rejected
        for sibling in sibling_infos:
            if sibling is successful_info or bool(sibling.get("task_success", False)):
                continue
            if self._branch_oracle_success(sibling):
                rejected["completion_failure_not_route_failure"] += 1
                continue
            failed_trace = self._trace_responses(sibling)
            for turn_index, (safe, failed) in enumerate(
                zip(successful_trace, failed_trace)
            ):
                if safe == failed:
                    continue
                if turn_index >= span_count:
                    rejected["divergence_outside_actor_spans"] += 1
                    break
                safe_signature, signature_source = self._predecision_signature(
                    successful_info, turn_index
                )
                failed_signature, _ = self._predecision_signature(
                    sibling, turn_index
                )
                if safe_signature is None or failed_signature is None:
                    rejected["missing_physical_or_model_signature"] += 1
                    break
                if safe_signature != failed_signature:
                    rejected["physical_or_model_prefix_mismatch"] += 1
                    break
                votes[turn_index] += 1
                if failed:
                    negative_chunks[turn_index].add(failed)
                prefix_evidence[turn_index] = {
                    "signature_source": signature_source,
                    "signature_sha256": __import__("hashlib").sha256(
                        safe_signature.encode("utf-8")
                    ).hexdigest(),
                    "exact_physical_model_prefix": True,
                }
                break
        return votes, negative_chunks, prefix_evidence, rejected

    def _install_critical_chunks(
        self,
        anchor: dict[str, Any],
        *,
        successful_info: Mapping[str, Any] | None = None,
        sibling_infos: Sequence[Mapping[str, Any]] = (),
        count_totals: bool = True,
    ) -> bool:
        mask = anchor["anchor_mask"].to(torch.bool)
        spans = _contiguous_spans(mask)
        if not spans:
            raise RuntimeError("route-bottleneck anchor has no action chunks")
        ref_log_probs = anchor["ref_log_probs"].to(torch.float32)
        votes, negative_chunks, prefix_evidence, rejected = (
            self._critical_turn_evidence(
            successful_info=successful_info,
            sibling_infos=sibling_infos,
            span_count=len(spans),
            )
        )
        self.causal_rejection_counts.update(rejected)

        selected = [
            int(turn_index)
            for turn_index, vote_count in sorted(
                votes.items(), key=lambda row: (-int(row[1]), int(row[0]))
            )
            if int(vote_count) >= self.causal_min_sibling_votes
        ][: self.critical_chunks_per_route]
        chunk_ids = torch.full_like(
            anchor["anchor_mask"], -1, dtype=torch.int64, device="cpu"
        )
        rows = []
        successful_trace = (
            self._trace_responses(successful_info)
            if successful_info is not None
            else []
        )
        for chunk_id, turn_index in enumerate(selected):
            start, end = spans[turn_index]
            chunk_ids[start : end + 1] = int(chunk_id)
            reason = "exact_prefix_route_success_failure_divergence"
            if count_totals:
                self.total_counterfactual_critical_chunks += 1
            rows.append(
                {
                    "chunk_id": int(chunk_id),
                    "turn_index": int(turn_index),
                    "token_start": int(start),
                    "token_end": int(end),
                    "reference_mean_logp": float(
                        ref_log_probs[start : end + 1].mean().item()
                    ),
                    "reason": reason,
                    "sibling_votes": int(votes.get(turn_index, 0)),
                    "safe_action_chunk": (
                        successful_trace[turn_index]
                        if turn_index < len(successful_trace)
                        else ""
                    ),
                    "observed_failed_action_chunks": sorted(
                        negative_chunks.get(turn_index, set())
                    ),
                    **copy.deepcopy(prefix_evidence[turn_index]),
                }
            )
        anchor["critical_chunk_ids"] = chunk_ids
        anchor["critical_chunks"] = rows
        closed_loop = anchor.setdefault("closed_loop", {})
        # The admission branch is a real on-policy route success at this
        # exact prefix. It proves the safe decision existed, but does not by
        # itself justify a retention gradient.
        closed_loop["admission_safe_route_successes"] = 1 if rows else 0
        anchor["metadata"]["anchor_type"] = "strict_causal_route_decision"
        anchor["metadata"]["critical_chunk_count"] = len(rows)
        anchor["metadata"]["counterfactual_chunk_count"] = len(rows)
        anchor["metadata"]["causal_gradient_available"] = bool(rows)
        # Closed-loop evidence, not token drift alone, activates projection.
        anchor["metadata"]["gradient_eligible"] = False
        anchor["metadata"]["memory_tier"] = "fragile" if rows else "rejected"
        anchor["metadata"]["causal_rejection_counts"] = dict(rejected)
        return bool(rows)

    def _remove_anchor(self, anchor_id: int) -> None:
        anchor = self.anchors.pop(int(anchor_id), None)
        if anchor is not None:
            self.key_to_id.pop(tuple(anchor["key"]), None)

    def _evict_if_needed(self) -> None:
        """Keep immutable source sentinels plus a bounded online memory."""

        for anchor in self.anchors.values():
            anchor["metadata"].setdefault("memory_tier", "fragile")
            anchor["metadata"].setdefault("gradient_eligible", True)
        while sum(
            anchor["metadata"].get("memory_tier") != "frozen_core"
            for anchor in self.anchors.values()
        ) > self.online_capacity:
            candidates = [
                anchor
                for anchor in self.anchors.values()
                if anchor["metadata"].get("memory_tier") != "frozen_core"
            ]
            victim = min(
                candidates,
                key=lambda anchor: (
                    anchor["metadata"].get("memory_tier") != "consolidated",
                    float(anchor.get("closed_loop", {}).get("risk_ema", 0.0)),
                    int(anchor.get("confirm_count", 1)),
                    -int(anchor["created_step"]),
                ),
            )
            self._remove_anchor(int(victim["anchor_id"]))
            self.total_evicted += 1

    def observe_successes(self, batch, *, step: int) -> list[dict[str, Any]]:
        infos = _rows_or_empty(batch.non_tensor_batch.get("info"))
        grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        info_by_key: dict[tuple[Any, ...], Mapping[str, Any]] = {}
        for info in infos:
            if not isinstance(info, Mapping):
                continue
            episode_id = int(
                info.get("initial_normal_episode_id", info.get("episode_id", -1))
            )
            grouped[episode_id].append(info)
            if bool(info.get("task_success", False)):
                info_by_key[self._candidate_key(info)] = info

        original_candidate_mask = batch.batch["pac_anchor_candidate_mask"]
        filtered_mask = original_candidate_mask.clone()
        evidence_by_key: dict[tuple[Any, ...], tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]] = {}
        for row_index, info in enumerate(infos):
            if not isinstance(info, Mapping) or not bool(
                info.get("task_success", False)
            ):
                filtered_mask[row_index].zero_()
                continue
            success_count = int(info.get("initial_normal_group_success_count", -1))
            if success_count not in {1, 2}:
                filtered_mask[row_index].zero_()
                self.causal_rejection_counts["group_not_k1_or_k2"] += 1
                continue
            spans = _contiguous_spans(filtered_mask[row_index].to(torch.bool))
            episode_id = int(
                info.get("initial_normal_episode_id", info.get("episode_id", -1))
            )
            votes, _, _, rejected = self._critical_turn_evidence(
                successful_info=info,
                sibling_infos=grouped.get(episode_id, ()),
                span_count=len(spans),
            )
            self.causal_rejection_counts.update(rejected)
            if max(votes.values(), default=0) < self.causal_min_sibling_votes:
                filtered_mask[row_index].zero_()
                self.causal_rejection_counts["insufficient_route_failure_votes"] += 1
                continue
            evidence_by_key[self._candidate_key(info)] = (
                info,
                grouped.get(episode_id, ()),
            )

        # Frozen source sentinels and online causal anchors have independent
        # scene budgets. Temporarily bypass the parent's combined scene count;
        # the online count was already enforced above by the strict mask.
        for row_index, info in enumerate(infos):
            if not bool(filtered_mask[row_index].any().item()):
                continue
            scene_id = str(
                info.get(
                    "initial_normal_scene_id",
                    info.get("source_scene_id", info.get("scene_id", "")),
                )
            )
            online_scene_count = sum(
                anchor["metadata"].get("memory_tier") != "frozen_core"
                and str(anchor["metadata"].get("scene_id", "")) == scene_id
                for anchor in self.anchors.values()
            )
            if self.max_per_scene > 0 and online_scene_count >= self.max_per_scene:
                filtered_mask[row_index].zero_()
                self.causal_rejection_counts["online_scene_capacity"] += 1

        batch.batch["pac_anchor_candidate_mask"] = filtered_mask
        saved_max_per_scene = self.max_per_scene
        self.max_per_scene = self.capacity + self.online_capacity
        try:
            added = super().observe_successes(batch, step=step)
        finally:
            self.max_per_scene = saved_max_per_scene
            batch.batch["pac_anchor_candidate_mask"] = original_candidate_mask
        for row in added:
            anchor_id = int(row["anchor_id"])
            # The bounded parent memory evicts only after collecting the
            # whole mini-batch.  Its diagnostic ``added`` rows can therefore
            # include a just-collected candidate that was immediately evicted
            # to preserve stratified capacity.  Such a route must stay in the
            # collection audit, but it no longer has payload to compress.
            anchor = self.anchors.get(anchor_id)
            if anchor is None:
                row.update(
                    {
                        "retained": False,
                        "critical_chunk_count": 0,
                        "counterfactual_chunk_count": 0,
                    }
                )
                continue
            evidence = evidence_by_key.get(tuple(anchor["key"]))
            successful_info = None if evidence is None else evidence[0]
            sibling_infos = () if evidence is None else evidence[1]
            installed = self._install_critical_chunks(
                anchor,
                successful_info=successful_info,
                sibling_infos=sibling_infos,
            )
            if not installed:
                self._remove_anchor(anchor_id)
                self.total_causal_candidates_rejected += 1
            row.update(
                {
                    "retained": bool(installed),
                    "critical_chunk_count": int(
                        anchor["metadata"]["critical_chunk_count"]
                    ),
                    "counterfactual_chunk_count": int(
                        anchor["metadata"]["counterfactual_chunk_count"]
                    ),
                }
            )
            if installed and successful_info is not None:
                baseline_oracle = int(
                    successful_info.get(
                        "initial_normal_group_oracle_success_count",
                        successful_info.get("initial_normal_group_success_count", 1),
                    )
                )
                closed = anchor.setdefault("closed_loop", {})
                closed["admission_oracle_success_count"] = max(
                    1, min(4, baseline_oracle)
                )
                closed["admission_source"] = (
                    "strict_same_prefix_causal_group"
                )
                closed["stable_checks"] = 0
        return added

    def attach(self, batch, **kwargs) -> dict[str, Any]:
        report = super().attach(batch, **kwargs)
        selected_id = int(report["selected_anchor_id"])
        selected = self.anchors.get(selected_id)
        if selected is None:
            source_ids = torch.full_like(
                batch.batch["responses"][0], -1, dtype=torch.int64, device="cpu"
            )
            closed_loop_risk = 0.0
        else:
            source_ids = selected["critical_chunk_ids"].to(
                dtype=torch.int64, device="cpu"
            )
            closed = selected.get("closed_loop", {})
            closed_loop_risk = float(closed.get("risk_ema", 0.0))

        present = batch.batch["pac_anchor_present"].reshape(-1).to(torch.bool)
        rows = [
            source_ids if bool(present[index].item()) else torch.full_like(source_ids, -1)
            for index in range(len(batch))
        ]
        batch.batch["pac_anchor_chunk_ids"] = torch.stack(rows).to(
            batch.batch["responses"].device
        )
        batch.batch["pac_anchor_closed_loop_risk"] = torch.full(
            (len(batch), 1),
            closed_loop_risk,
            dtype=torch.float32,
            device=batch.batch["responses"].device,
        )
        report["critical_chunk_count"] = (
            0 if selected is None else len(selected.get("critical_chunks", []))
        )
        report["closed_loop_risk"] = closed_loop_risk
        report["selected_memory_tier"] = (
            "none" if selected is None else selected["metadata"]["memory_tier"]
        )
        report["strict_causal_gradient"] = bool(selected is not None)
        report["protection_mode"] = "route_bottleneck"
        return report

    def select_anchor(self, *, step: int) -> dict[str, Any] | None:
        """Select only strict causal online anchors for gradient control."""

        step = int(step)
        mature = [
            anchor
            for anchor in self.anchors.values()
            if step - int(anchor["created_step"])
            >= self.min_anchor_age_steps
            and bool(anchor["metadata"].get("gradient_eligible", False))
            and bool(anchor.get("critical_chunks"))
            and anchor["metadata"].get("memory_tier") == "regression"
        ]
        if not mature:
            self.last_selected_anchor_id = None
            self.last_selected_bin = None
            self.last_selection_reason = "no_strict_causal_gradient_anchor"
            return None
        selected = max(
            mature,
            key=lambda anchor: (
                anchor["metadata"].get("memory_tier") == "regression",
                float(anchor.get("closed_loop", {}).get("risk_ema", 0.0)),
                float(anchor.get("last_violation", 0.0)),
                step - int(anchor.get("last_used_step", -1)),
                -int(anchor.get("use_count", 0)),
                -int(anchor["anchor_id"]),
            ),
        )
        selected["last_used_step"] = step
        selected["use_count"] = int(selected.get("use_count", 0)) + 1
        selected_bin = int(selected["metadata"]["length_bin"])
        self.last_selected_anchor_id = int(selected["anchor_id"])
        self.last_selected_bin = selected_bin
        self.last_selection_reason = "strict_causal_regression_tail"
        self.last_bin_check_step[selected_bin] = step
        return selected

    def observe_retention_groups(
        self, *, step: int, groups: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Update consolidation from decision-attributed closed-loop evidence.

        Frozen V6 sentinels have no causal decision trace and therefore only
        provide a low-gain episode-level controller signal. New anchors may
        affect gradients only when current branches reach the exact saved
        physical/model prefix, no branch preserves a route-successful action,
        and at least the admission-strength number of divergent branches lose
        the route. This prevents stochastic K changes or failures occurring
        before/after the saved decision from being blamed on that decision.
        """

        outcomes = []
        for group in groups:
            if str(group.get("frontier_role", "")) != "moving_retention":
                continue
            episode_id = int(group["episode_id"])
            success_count = int(group["success_count"])
            oracle_count = int(group.get("oracle_success_count", 0))
            anchors = [
                anchor
                for anchor in self.anchors.values()
                if int(anchor["metadata"].get("episode_id", -1)) == episode_id
            ]
            route_loss = 1.0 - oracle_count / 4.0
            regression_risks = []
            calibrated = False
            decision_totals: Counter = Counter()
            branches = list(group.get("closed_loop_branches", []) or [])
            for anchor in anchors:
                closed = anchor.setdefault("closed_loop", {})
                if anchor.get("critical_chunks"):
                    evidence = self._closed_loop_decision_evidence(
                        anchor=anchor,
                        branches=branches,
                    )
                    decision_totals.update(evidence)
                    reached = int(evidence["prefix_reached"])
                    safe_success = int(evidence["safe_route_success"])
                    alternative_success = int(
                        evidence["divergent_route_success"]
                    )
                    divergent_failure = int(
                        evidence["divergent_route_failure"]
                    )
                    attributable_collapse = (
                        safe_success == 0
                        and alternative_success == 0
                        and divergent_failure
                        >= self.causal_min_sibling_votes
                    )
                    if attributable_collapse:
                        regression_risk = divergent_failure / max(1.0, reached)
                        anchor["metadata"]["memory_tier"] = "regression"
                        anchor["metadata"]["gradient_eligible"] = True
                    elif safe_success > 0 or alternative_success > 0:
                        regression_risk = 0.0
                        anchor["metadata"]["memory_tier"] = "consolidated"
                        anchor["metadata"]["gradient_eligible"] = False
                    else:
                        # No exact-prefix causal evidence, or only a failure
                        # after replaying the old safe decision. A local
                        # projection cannot repair that upstream/downstream
                        # regression and is deliberately disabled.
                        regression_risk = 0.0
                        anchor["metadata"]["memory_tier"] = (
                            "unreachable"
                            if reached == 0
                            else "downstream_regression"
                        )
                        anchor["metadata"]["gradient_eligible"] = False
                    comparable = reached > 0
                    calibrated = calibrated or comparable
                    closed["last_decision_evidence"] = dict(evidence)
                    closed["last_attributable_collapse"] = bool(
                        attributable_collapse
                    )
                    closed["decision_comparable_checks"] = int(
                        closed.get("decision_comparable_checks", 0)
                    ) + int(comparable)
                else:
                    # Legacy full-route memories cannot identify a decision.
                    # Calibrate them under the exact resumed policy, then use
                    # only the absolute lost branch mass as a soft controller
                    # signal. They never become gradient labels.
                    baseline = closed.get("baseline_oracle_success_count")
                    if baseline is None:
                        closed["baseline_oracle_success_count"] = oracle_count
                        closed["baseline_source"] = (
                            "first_closed_loop_calibration"
                        )
                        regression_risk = 0.0
                        closed["stable_checks"] = 1
                        comparable = False
                    else:
                        comparable = True
                        calibrated = True
                        regression_risk = max(
                            0.0,
                            (int(baseline) - min(int(baseline), oracle_count))
                            / 4.0,
                        )
                    anchor["metadata"]["gradient_eligible"] = False
                previous = float(closed.get("risk_ema", regression_risk))
                closed["risk_ema"] = 0.7 * previous + 0.3 * regression_risk
                closed["last_success_count"] = success_count
                closed["last_oracle_success_count"] = oracle_count
                closed["last_regression_risk"] = regression_risk
                closed["last_checked_step"] = int(step)
                closed["check_count"] = int(closed.get("check_count", 0)) + 1
                regression_risks.append(regression_risk)
            risk = max(regression_risks, default=0.0)
            row = {
                "step": int(step),
                "episode_id": episode_id,
                "success_count": success_count,
                "oracle_success_count": oracle_count,
                "route_loss_rate": route_loss,
                "closed_loop_risk": risk,
                "regression_risk": risk,
                "calibrated_comparison": calibrated,
                "anchor_count": len(anchors),
                "decision_evidence": dict(decision_totals),
            }
            outcomes.append(row)
            self.retention_outcome_history.append(row)
        self.retention_outcome_history = self.retention_outcome_history[-200:]
        return outcomes

    @staticmethod
    def _closed_loop_decision_evidence(
        *,
        anchor: Mapping[str, Any],
        branches: Sequence[Mapping[str, Any]],
    ) -> dict[str, int]:
        evidence: Counter = Counter()
        critical = sorted(
            anchor.get("critical_chunks", []),
            key=lambda row: int(row.get("turn_index", 0)),
        )
        for branch in branches:
            trace = list(branch.get("trace", []) or [])
            matched = None
            matched_chunk = None
            for chunk in critical:
                signature = str(chunk.get("signature_sha256", ""))
                if not signature:
                    continue
                matched = next(
                    (
                        decision
                        for decision in trace
                        if str(decision.get("signature_sha256", ""))
                        == signature
                    ),
                    None,
                )
                if matched is not None:
                    matched_chunk = chunk
                    break
            if matched is None or matched_chunk is None:
                continue
            evidence["prefix_reached"] += 1
            action = _normalise_action_chunk(matched.get("action_chunk", ""))
            safe = _normalise_action_chunk(
                matched_chunk.get("safe_action_chunk", "")
            )
            oracle_success = bool(branch.get("oracle_success", False))
            if action == safe:
                evidence["safe_action"] += 1
                evidence[
                    "safe_route_success" if oracle_success else "safe_route_failure"
                ] += 1
            else:
                evidence["divergent_action"] += 1
                evidence[
                    "divergent_route_success"
                    if oracle_success
                    else "divergent_route_failure"
                ] += 1
        return {
            name: int(evidence.get(name, 0))
            for name in (
                "prefix_reached",
                "safe_action",
                "safe_route_success",
                "safe_route_failure",
                "divergent_action",
                "divergent_route_success",
                "divergent_route_failure",
            )
        }

    def consolidation_signal(self) -> dict[str, Any]:
        comparable = [
            row
            for row in self.retention_outcome_history
            if bool(row.get("calibrated_comparison", False))
        ]
        # The horizon grows automatically with evidence: it reacts quickly
        # early and becomes less noisy later, without a user-chosen window.
        effective_window = (
            max(2, int(math.ceil(math.sqrt(len(comparable)))))
            if comparable
            else 0
        )
        recent = comparable[-effective_window:] if effective_window else []
        mean_risk = (
            sum(float(row["regression_risk"]) for row in recent)
            / len(recent)
            if recent
            else 0.0
        )
        return {
            "learned_regression_probability": mean_risk,
            "comparable_checks": len(comparable),
            "effective_window": effective_window,
            "recent_regression_mass": sum(
                float(row["regression_risk"]) for row in recent
            ),
        }

    def next_retention_request(self, *, step: int) -> dict[str, Any] | None:
        step = int(step)
        uncalibrated_panel = [
            anchor
            for anchor in self.anchors.values()
            if bool(anchor["metadata"].get("sentinel_panel", False))
            and "baseline_oracle_success_count"
            not in anchor.get("closed_loop", {})
        ]
        uncalibrated_ids = {
            int(anchor["anchor_id"]) for anchor in uncalibrated_panel
        }
        if (
            not uncalibrated_panel
            and
            self.last_retention_request_step >= 0
            and step - self.last_retention_request_step
            < self.sentinel_period_steps
        ):
            return None
        candidates = []
        for anchor in self.anchors.values():
            tier = str(anchor["metadata"].get("memory_tier", "unknown"))
            if tier == "frozen_core" and not bool(
                anchor["metadata"].get("sentinel_panel", False)
            ):
                continue
            if step - int(anchor["created_step"]) < self.min_anchor_age_steps:
                continue
            closed = anchor.get("closed_loop", {})
            last_checked = int(closed.get("last_checked_step", -1))
            if (
                last_checked >= 0
                and step - last_checked < self.retention_cooldown_steps
            ):
                continue
            closed_risk = float(closed.get("risk_ema", 0.0))
            if closed_risk < self.retention_risk_threshold:
                continue
            staleness = (
                step - last_checked
                if last_checked >= 0
                else step - int(anchor["created_step"])
            )
            candidates.append(
                (
                    tier == "regression",
                    int(anchor["anchor_id"]) in uncalibrated_ids,
                    tier == "fragile",
                    min(1000, staleness),
                    closed_risk,
                    -int(anchor.get("use_count", 0)),
                    -int(anchor["anchor_id"]),
                    anchor,
                )
            )
        if not candidates:
            return None
        anchor = max(candidates)[-1]
        episode_id = int(anchor["metadata"]["episode_id"])
        self.last_retention_request_step = step
        self.last_retention_episode_id = episode_id
        return {
            "episode_id": episode_id,
            "anchor_id": int(anchor["anchor_id"]),
            "risk": max(
                float(anchor.get("closed_loop", {}).get("risk_ema", 0.0)),
                0.0,
            ),
            "requested_step": step,
            "reason": "periodic_closed_loop_capability_sentinel",
            "memory_tier": str(anchor["metadata"].get("memory_tier", "unknown")),
            "gradient_eligible": bool(
                anchor["metadata"].get("gradient_eligible", False)
            ),
        }

    def observe_actor_metrics(self, **kwargs) -> dict[str, Any]:
        report = super().observe_actor_metrics(**kwargs)
        actor_metrics = kwargs["actor_metrics"]
        selected_id = self.last_selected_anchor_id
        if selected_id is not None and selected_id in self.anchors:
            anchor = self.anchors[selected_id]
            closed = anchor.setdefault("closed_loop", {})
            closed["last_constraint_check_count"] = int(
                closed.get("check_count", 0)
            )
            closed["last_constraint_violation"] = float(
                actor_metrics.get("actor/pac_anchor_violation", 0.0)
            )
            closed["last_constraint_step"] = int(kwargs["step"])
        for key in (
            "actor/pac_anchor_violation",
            "actor/pac_route_closed_loop_risk",
            "actor/pac_route_effective_margin",
            "actor/pac_route_grad_main_norm",
            "actor/pac_route_grad_retention_norm",
            "actor/pac_route_grad_dot",
            "actor/pac_route_grad_cosine",
            "actor/pac_route_grad_conflict",
            "actor/pac_route_grad_projection_applied",
            "actor/pac_route_grad_reference_fallback",
            "actor/pac_route_grad_correction_ratio",
            "actor/pac_route_grad_dual_lambda_raw",
            "actor/pac_route_grad_dual_coefficient",
            "actor/pac_route_grad_dual_update_ratio",
            "actor/pac_route_grad_post_margin",
            "actor/pac_route_grad_control_active",
        ):
            if key in actor_metrics:
                report[key.removeprefix("actor/")] = float(actor_metrics[key])
        report["total_counterfactual_critical_chunks"] = int(
            self.total_counterfactual_critical_chunks
        )
        report["total_fallback_critical_chunks"] = int(
            self.total_fallback_critical_chunks
        )
        report["total_causal_candidates_rejected"] = int(
            self.total_causal_candidates_rejected
        )
        report["causal_rejection_counts"] = dict(self.causal_rejection_counts)
        report["memory_tiers"] = dict(
            Counter(
                anchor["metadata"].get("memory_tier", "unknown")
                for anchor in self.anchors.values()
            )
        )
        report["gradient_eligible_anchors"] = sum(
            bool(anchor["metadata"].get("gradient_eligible", False))
            for anchor in self.anchors.values()
        )
        report["consolidation"] = self.consolidation_signal()
        report["legacy_migration_summary"] = copy.deepcopy(
            self.legacy_migration_summary
        )
        return report

    def evidence_rows(self) -> list[dict[str, Any]]:
        rows = super().evidence_rows()
        by_id = {int(anchor["anchor_id"]): anchor for anchor in self.anchors.values()}
        for row in rows:
            anchor = by_id[int(row["anchor_id"])]
            row["critical_chunks"] = copy.deepcopy(anchor.get("critical_chunks", []))
            row["closed_loop"] = copy.deepcopy(anchor.get("closed_loop", {}))
            row["memory_tier"] = str(
                anchor["metadata"].get("memory_tier", "unknown")
            )
            row["gradient_eligible"] = bool(
                anchor["metadata"].get("gradient_eligible", False)
            )
        return rows

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["schema_version"] = ROUTE_BOTTLENECK_SCHEMA_VERSION
        state["route_config"] = self.route_config
        state["last_retention_request_step"] = self.last_retention_request_step
        state["last_retention_episode_id"] = self.last_retention_episode_id
        state["retention_outcome_history"] = self.retention_outcome_history
        state["total_counterfactual_critical_chunks"] = (
            self.total_counterfactual_critical_chunks
        )
        state["total_fallback_critical_chunks"] = self.total_fallback_critical_chunks
        state["total_causal_candidates_rejected"] = (
            self.total_causal_candidates_rejected
        )
        state["causal_rejection_counts"] = dict(self.causal_rejection_counts)
        state["legacy_migration_summary"] = copy.deepcopy(
            self.legacy_migration_summary
        )
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        schema = state.get("schema_version")
        if schema not in {
            PAC_ANCHOR_SCHEMA_VERSION,
            LEGACY_ROUTE_BOTTLENECK_SCHEMA_VERSION,
            ROUTE_BOTTLENECK_SCHEMA_VERSION,
        }:
            raise RuntimeError(f"unsupported route-bottleneck state: {schema}")
        base_state = dict(state)
        base_state["schema_version"] = PAC_ANCHOR_SCHEMA_VERSION
        super().load_state_dict(base_state)
        if schema == ROUTE_BOTTLENECK_SCHEMA_VERSION:
            if dict(state.get("route_config", {})) != self.route_config:
                raise RuntimeError(
                    "route-bottleneck configuration mismatch: "
                    f"saved={state.get('route_config')}, current={self.route_config}"
                )
            self.last_retention_request_step = int(
                state.get("last_retention_request_step", -1)
            )
            saved_episode = state.get("last_retention_episode_id")
            self.last_retention_episode_id = (
                None if saved_episode is None else int(saved_episode)
            )
            self.retention_outcome_history = list(
                state.get("retention_outcome_history", [])
            )[-200:]
            self.total_counterfactual_critical_chunks = int(
                state.get("total_counterfactual_critical_chunks", 0)
            )
            self.total_fallback_critical_chunks = int(
                state.get("total_fallback_critical_chunks", 0)
            )
            self.total_causal_candidates_rejected = int(
                state.get("total_causal_candidates_rejected", 0)
            )
            self.causal_rejection_counts = Counter(
                state.get("causal_rejection_counts", {})
            )
            self.legacy_migration_summary = dict(
                state.get("legacy_migration_summary", {})
            )
        else:
            # PAC/V7 histories lack strict same-prefix causal evidence. Keep
            # them as immutable closed-loop sentinels, never gradient labels.
            self.last_retention_request_step = -1
            self.last_retention_episode_id = None
            self.retention_outcome_history = []
            self.total_counterfactual_critical_chunks = 0
            self.total_fallback_critical_chunks = 0
            self.total_causal_candidates_rejected = 0
            self.causal_rejection_counts = Counter()
            self.legacy_migration_summary = {
                "source_schema": str(schema),
                "frozen_anchor_count": len(self.anchors),
                "discarded_dual_lambda": float(self.dual_lambda),
                "discarded_constraint_forwards": int(
                    self.total_constraint_forwards
                ),
                "discarded_constraint_updates": int(
                    self.total_constraint_updates
                ),
                "discarded_nonzero_violations": int(
                    self.total_nonzero_violations
                ),
                "discarded_rejected_over_budget": int(
                    self.total_rejected_over_budget
                ),
            }
            # The old statistics were learned for full-route teacher-forced
            # CVaR and have no semantics under exact-decision consolidation.
            # All model/optimizer/sampler states remain untouched; only the
            # newly replaced controller starts from its declared prior.
            self.dual_lambda = float(self.causal_dual_init)
            self.last_selected_anchor_id = None
            self.last_selected_bin = None
            self.last_selection_reason = "legacy_controller_reset"
            self.last_bin_check_step = [-1] * 5
            self.bin_drift_ema = [0.0] * 5
            self.bin_measurement_counts = [0] * 5
            self.total_constraint_forwards = 0
            self.total_constraint_updates = 0
            self.total_nonzero_violations = 0
            self.total_nonzero_anchor_losses = 0
            self.total_rejected_over_budget = 0
            self.last_rejected_over_budget = 0
            self.total_rejected_over_budget_by_bin = [0] * 5
            self.last_rejected_over_budget_by_bin = [0] * 5
            self.outcome_history = []
        for anchor in self.anchors.values():
            if schema != ROUTE_BOTTLENECK_SCHEMA_VERSION:
                anchor["critical_chunk_ids"] = torch.full_like(
                    anchor["anchor_mask"], -1, dtype=torch.int64, device="cpu"
                )
                anchor["critical_chunks"] = []
                anchor["metadata"]["memory_tier"] = "frozen_core"
                anchor["metadata"]["gradient_eligible"] = False
                anchor["metadata"]["anchor_type"] = (
                    "legacy_success_sentinel_no_causal_gradient"
                )
                anchor.setdefault("closed_loop", {})
            else:
                anchor["metadata"].setdefault("memory_tier", "fragile")
                anchor["metadata"].setdefault(
                    "gradient_eligible", bool(anchor.get("critical_chunks"))
                )
        if schema != ROUTE_BOTTLENECK_SCHEMA_VERSION:
            self._install_frozen_sentinel_panel()
        self.anchors = OrderedDict(
            (int(anchor_id), anchor)
            for anchor_id, anchor in self.anchors.items()
        )

    def _install_frozen_sentinel_panel(self) -> None:
        frozen = [
            anchor
            for anchor in self.anchors.values()
            if anchor["metadata"].get("memory_tier") == "frozen_core"
        ]
        for anchor in frozen:
            anchor["metadata"]["sentinel_panel"] = False
        if not frozen:
            return
        panel_size = min(len(frozen), max(1, int(math.ceil(math.sqrt(len(frozen))))))
        selected: list[dict[str, Any]] = []
        selected_ids: set[int] = set()
        used_scenes: set[str] = set()
        for length_bin in range(5):
            candidates = [
                anchor
                for anchor in frozen
                if int(anchor["metadata"].get("length_bin", -1)) == length_bin
                and int(anchor["anchor_id"]) not in selected_ids
            ]
            if not candidates or len(selected) >= panel_size:
                continue
            anchor = min(
                candidates,
                key=lambda row: (
                    str(row["metadata"].get("scene_id", "")) in used_scenes,
                    int(row["anchor_id"]),
                ),
            )
            selected.append(anchor)
            selected_ids.add(int(anchor["anchor_id"]))
            used_scenes.add(str(anchor["metadata"].get("scene_id", "")))
        for anchor in sorted(frozen, key=lambda row: int(row["anchor_id"])):
            if len(selected) >= panel_size:
                break
            if int(anchor["anchor_id"]) not in selected_ids:
                selected.append(anchor)
                selected_ids.add(int(anchor["anchor_id"]))
        for anchor in selected:
            anchor["metadata"]["sentinel_panel"] = True
