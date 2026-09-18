from __future__ import annotations

import copy
import math
import random
from collections import OrderedDict, defaultdict
from typing import Any, Mapping

import numpy as np
import torch


PAC_ANCHOR_SCHEMA_VERSION = (
    "activevln.pac_anchor.stratified_age_gated_route_cvar_v4"
)


def _cpu_clone(value: Any) -> Any:
    """Clone an anchor payload without retaining rollout/GPU storage."""

    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu").clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    return copy.deepcopy(value)


def _object_array(values: list[Any]) -> np.ndarray:
    output = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        output[index] = value
    return output


class PACAnchorMemory:
    """Checkpointable successful-action memory for PAC-GRPO.

    All current-policy action chunks of an accepted successful trajectory are
    protected. Replay-prefix and observation tokens can be present in the
    causal input, but their anchor-loss mask is always zero. The actor applies
    the constraint to the worst token-drift tail instead of diluting a route
    regression in a trajectory-wide mean.

    To keep FSDP collectives identical across data-parallel ranks, one selected
    anchor is placed at the first row of every rank shard.  The same example is
    therefore evaluated on every rank and contributes one data-parallel-
    averaged constraint gradient, not ``world_size`` independent gradients.
    """

    def __init__(
        self,
        *,
        seed: int,
        capacity: int = 16,
        margin_nats: float = 0.02,
        dual_init: float = 0.05,
        dual_lr: float = 0.02,
        dual_max: float = 0.50,
        target_violation: float = 0.005,
        warmup_steps: int = 2,
        max_per_scene: int = 2,
        max_context_tokens: int = 3200,
        prefer_length_bins: tuple[int, ...] = (0, 1, 2, 3, 4),
        min_anchor_age_steps: int = 5,
        max_bin_check_gap_steps: int = 5,
        bin_drift_ema_decay: float = 0.80,
    ) -> None:
        if int(capacity) <= 0:
            raise ValueError("PAC anchor capacity must be positive")
        if float(margin_nats) < 0.0:
            raise ValueError("PAC anchor margin must be nonnegative")
        if not 0.0 <= float(dual_init) <= float(dual_max):
            raise ValueError("PAC dual_init must lie in [0, dual_max]")
        if float(dual_lr) < 0.0 or float(target_violation) < 0.0:
            raise ValueError("PAC dual update parameters must be nonnegative")
        if int(max_context_tokens) <= 0:
            raise ValueError("PAC max_context_tokens must be positive")
        if int(min_anchor_age_steps) < 1:
            raise ValueError("PAC min_anchor_age_steps must be positive")
        if int(max_bin_check_gap_steps) < 1:
            raise ValueError("PAC max_bin_check_gap_steps must be positive")
        if not 0.0 <= float(bin_drift_ema_decay) < 1.0:
            raise ValueError("PAC bin_drift_ema_decay must be in [0, 1)")
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.capacity = int(capacity)
        self.margin_nats = float(margin_nats)
        self.dual_lambda = float(dual_init)
        self.dual_lr = float(dual_lr)
        self.dual_max = float(dual_max)
        self.target_violation = float(target_violation)
        self.warmup_steps = int(warmup_steps)
        self.max_per_scene = int(max_per_scene)
        self.max_context_tokens = int(max_context_tokens)
        self.prefer_length_bins = tuple(int(value) for value in prefer_length_bins)
        if sorted(self.prefer_length_bins) != [0, 1, 2, 3, 4]:
            raise ValueError("PAC length-bin preference must be a permutation of 0..4")
        self.min_anchor_age_steps = int(min_anchor_age_steps)
        self.max_bin_check_gap_steps = int(max_bin_check_gap_steps)
        self.bin_drift_ema_decay = float(bin_drift_ema_decay)
        # With capacity=24 this reserves four durable contexts per length bin
        # and leaves four adaptive positions. Smaller unit-test memories keep
        # as much stratification as their capacity permits.
        self.min_per_bin = self.capacity // 5

        self.anchors: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self.key_to_id: dict[tuple[Any, ...], int] = {}
        self.next_anchor_id = 0
        self.last_selected_anchor_id: int | None = None
        self.last_selected_bin: int | None = None
        self.last_selection_reason = "none"
        self.last_bin_check_step = [-1] * 5
        self.bin_drift_ema = [0.0] * 5
        self.bin_measurement_counts = [0] * 5
        self.total_collected = 0
        self.total_evicted = 0
        self.total_constraint_forwards = 0
        self.total_constraint_updates = 0
        self.total_nonzero_violations = 0
        self.total_nonzero_anchor_losses = 0
        self.total_rejected_over_budget = 0
        self.last_rejected_over_budget = 0
        self.total_rejected_over_budget_by_bin = [0] * 5
        self.last_rejected_over_budget_by_bin = [0] * 5
        self.outcome_history: list[dict[str, Any]] = []

    @staticmethod
    def _candidate_key(info: Mapping[str, Any]) -> tuple[Any, ...]:
        actions = tuple(str(action).lower() for action in info.get("actions", []))
        return (
            int(info.get("initial_normal_episode_id", info.get("episode_id", -1))),
            str(info.get("state_id", "")),
            actions,
        )

    @staticmethod
    def _priority(anchor: Mapping[str, Any], *, step: int) -> tuple[float, ...]:
        # Selection happens only after a bin has been chosen.  Within that bin
        # retain the worst measured route while a bounded staleness/under-use
        # bonus eventually rechecks every other mature route.
        last_drift = float(anchor.get("last_drift", 0.0))
        last_used = int(anchor.get("last_used_step", -1))
        created_step = int(anchor.get("created_step", 0))
        age_since_use = (
            max(0, int(step) - last_used)
            if last_used >= 0
            else max(0, int(step) - created_step)
        )
        return (
            last_drift + min(0.05, 0.001 * age_since_use),
            -int(anchor.get("use_count", 0)),
            int(anchor.get("confirm_count", 1)),
            -int(anchor["metadata"].get("context_tokens", 0)),
            -int(anchor["anchor_id"]),
        )

    def _bin_counts(self) -> list[int]:
        counts = [0] * 5
        for anchor in self.anchors.values():
            length_bin = int(anchor["metadata"].get("length_bin", -1))
            if 0 <= length_bin < 5:
                counts[length_bin] += 1
        return counts

    def _evict_if_needed(self) -> None:
        while len(self.anchors) > self.capacity:
            bin_counts = self._bin_counts()
            scene_counts: dict[str, int] = defaultdict(int)
            for anchor in self.anchors.values():
                scene_counts[str(anchor["metadata"].get("scene_id", ""))] += 1

            # A bucket's reserved floor is never used to subsidize another
            # bucket.  Since five floors occupy at most ``capacity`` entries,
            # at least one above-floor victim always exists when overfull.
            candidates = [
                anchor_id
                for anchor_id, anchor in self.anchors.items()
                if bin_counts[
                    int(anchor["metadata"].get("length_bin", -1))
                ]
                > self.min_per_bin
            ]
            if not candidates:
                raise RuntimeError(
                    "PAC stratified eviction found no above-floor anchor"
                )

            # Prefer duplicate-scene, low-drift, weakly confirmed, *newer*
            # entries. Previously measured historical anchors are not evicted
            # merely because they have been used by the guard.
            victim_id = min(
                candidates,
                key=lambda anchor_id: (
                    scene_counts[
                        str(self.anchors[anchor_id]["metadata"].get("scene_id", ""))
                    ]
                    <= self.max_per_scene,
                    float(self.anchors[anchor_id].get("last_drift", 0.0)),
                    int(self.anchors[anchor_id].get("confirm_count", 1)),
                    -int(self.anchors[anchor_id]["created_step"]),
                ),
            )
            victim = self.anchors.pop(victim_id)
            self.key_to_id.pop(tuple(victim["key"]), None)
            self.total_evicted += 1

    def observe_successes(self, batch, *, step: int) -> list[dict[str, Any]]:
        """Add successful current-policy routes after old log-probs exist."""

        if "pac_anchor_candidate_mask" not in batch.batch:
            raise RuntimeError("PAC rollout is missing pac_anchor_candidate_mask")
        if "old_log_probs" not in batch.batch:
            raise RuntimeError("PAC anchor collection requires old_log_probs")
        infos = batch.non_tensor_batch.get("info")
        multi_modal_inputs = batch.non_tensor_batch.get("multi_modal_inputs")
        if infos is None or multi_modal_inputs is None:
            raise RuntimeError("PAC anchor collection requires rollout info and multimodal inputs")

        candidate_mask = batch.batch["pac_anchor_candidate_mask"].to(torch.bool)
        replay_prefix = batch.batch.get("replay_prefix_mask")
        response_length = int(batch.batch["responses"].shape[-1])
        if replay_prefix is not None:
            overlap = candidate_mask & replay_prefix[:, -response_length:].to(torch.bool)
            if torch.any(overlap):
                raise RuntimeError("PAC anchor mask overlaps replay-prefix tokens")

        added: list[dict[str, Any]] = []
        bin_rank = {
            length_bin: rank
            for rank, length_bin in enumerate(self.prefer_length_bins)
        }
        current_bin_counts = self._bin_counts()
        candidates = []
        rejected_over_budget = 0
        rejected_over_budget_by_bin = [0] * 5
        for row_index, info in enumerate(infos):
            # K=1/2/3 successes are the newly acquired behaviors most likely
            # to disappear later. K=4 remains useful, but an initial 0/4 that
            # succeeded only through retry/RBS must not masquerade as a normal
            # reference-distribution anchor.
            if int(info.get("initial_normal_group_success_count", -1)) <= 0:
                continue
            if not bool(info.get("task_success", False)):
                continue
            token_count = int(candidate_mask[row_index].sum().item())
            if token_count <= 0:
                continue
            context_tokens = int(
                batch.batch["attention_mask"][row_index]
                .to(torch.int64)
                .sum()
                .item()
            )
            length_bin = int(info.get("initial_normal_length_bin", 4))
            if not 0 <= length_bin < 5:
                raise RuntimeError(
                    f"PAC candidate has invalid length bin: {length_bin}"
                )
            if context_tokens > self.max_context_tokens:
                rejected_over_budget += 1
                rejected_over_budget_by_bin[length_bin] += 1
                continue
            masked_ref = batch.batch["old_log_probs"][row_index][
                candidate_mask[row_index]
            ]
            mean_ref_logp = float(masked_ref.float().mean().item())
            candidates.append(
                (
                    length_bin,
                    bin_rank.get(length_bin, 99),
                    mean_ref_logp,
                    row_index,
                    info,
                    token_count,
                    context_tokens,
                )
            )

        self.last_rejected_over_budget = int(rejected_over_budget)
        self.total_rejected_over_budget += int(rejected_over_budget)
        self.last_rejected_over_budget_by_bin = list(
            rejected_over_budget_by_bin
        )
        self.total_rejected_over_budget_by_bin = [
            int(total) + int(current)
            for total, current in zip(
                self.total_rejected_over_budget_by_bin,
                rejected_over_budget_by_bin,
            )
        ]

        # Fill under-covered buckets before using adaptive capacity. Within
        # the same deficit, retain the historical evidence-driven preference
        # only as a tie-break. This prevents B1/B3 priority from starving B4.
        candidates.sort(
            key=lambda row: (
                current_bin_counts[row[0]] >= self.min_per_bin,
                -max(0, self.min_per_bin - current_bin_counts[row[0]]),
                row[1],
                row[2],
                int(row[4].get("env_local_step", 0)),
                row[3],
            )
        )
        unique_candidates: list[tuple[Any, ...]] = []
        seen_episodes = set()
        for candidate in candidates:
            episode_id = int(
                candidate[4].get(
                    "initial_normal_episode_id",
                    candidate[4].get("episode_id", -1),
                )
            )
            if episode_id in seen_episodes:
                continue
            seen_episodes.add(episode_id)
            unique_candidates.append(candidate)

        # Prefer two different length bins in one optimizer step. If only one
        # successful bin is present, the remaining candidates are still used.
        diverse_candidates = []
        deferred_candidates = []
        selected_bins = set()
        for candidate in unique_candidates:
            length_bin = int(candidate[0])
            if length_bin in selected_bins:
                deferred_candidates.append(candidate)
            else:
                diverse_candidates.append(candidate)
                selected_bins.add(length_bin)
        candidate_sequence = diverse_candidates + deferred_candidates

        # At most two new contexts per optimizer step bounds host memory and
        # prevents one easy batch from replacing the whole memory.
        for (
            length_bin,
            _,
            mean_ref_logp,
            row_index,
            info,
            token_count,
            context_tokens,
        ) in candidate_sequence:
            if len(added) >= 2:
                break
            key = self._candidate_key(info)
            if key in self.key_to_id:
                anchor = self.anchors[self.key_to_id[key]]
                anchor["last_confirmed_step"] = int(step)
                anchor["confirm_count"] = int(anchor.get("confirm_count", 1)) + 1
                continue

            scene_id = str(
                info.get(
                    "initial_normal_scene_id",
                    info.get("source_scene_id", info.get("scene_id", "")),
                )
            )
            scene_count = sum(
                str(anchor["metadata"].get("scene_id", "")) == scene_id
                for anchor in self.anchors.values()
            )
            if self.max_per_scene > 0 and scene_count >= self.max_per_scene:
                continue

            anchor_id = self.next_anchor_id
            self.next_anchor_id += 1
            anchor = {
                "anchor_id": anchor_id,
                "key": key,
                "created_step": int(step),
                "last_confirmed_step": int(step),
                "confirm_count": 1,
                "last_used_step": -1,
                "use_count": 0,
                "last_drift": 0.0,
                "last_violation": 0.0,
                "tensors": {
                    name: batch.batch[name][row_index].detach().to("cpu").clone()
                    for name in ("input_ids", "attention_mask", "position_ids", "responses")
                },
                "anchor_mask": candidate_mask[row_index].to("cpu").clone(),
                "ref_log_probs": batch.batch["old_log_probs"][row_index]
                .detach()
                .to("cpu")
                .clone(),
                "multi_modal_inputs": _cpu_clone(multi_modal_inputs[row_index]),
                "metadata": {
                    "episode_id": int(info.get("initial_normal_episode_id", -1)),
                    "scene_id": scene_id,
                    "length_bin": int(length_bin),
                    "raw_gt_length": int(info.get("initial_normal_raw_gt_length", -1)),
                    "frontier_role": str(info.get("initial_normal_frontier_role", "uniform")),
                    "state_id": str(info.get("state_id", "")),
                    "actions": [str(action) for action in info.get("actions", [])],
                    "anchor_type": "successful_current_policy_route_actions",
                    "anchor_tokens": token_count,
                    "context_tokens": context_tokens,
                    "max_context_tokens": self.max_context_tokens,
                    "reference_mean_logp": mean_ref_logp,
                    "distance_to_goal": float(info.get("distance_to_goal", math.nan)),
                    "env_local_step": int(info.get("env_local_step", 0)),
                    "end_reason": str(info.get("end_reason", "")),
                },
            }
            self.anchors[anchor_id] = anchor
            self.key_to_id[key] = anchor_id
            self.total_collected += 1
            added.append(copy.deepcopy(anchor["metadata"]) | {"anchor_id": anchor_id})
        self._evict_if_needed()
        return added

    def select_anchor(self, *, step: int) -> dict[str, Any] | None:
        step = int(step)
        mature_anchors = [
            anchor
            for anchor in self.anchors.values()
            if step - int(anchor["created_step"])
            >= self.min_anchor_age_steps
        ]
        if not mature_anchors:
            self.last_selected_anchor_id = None
            self.last_selected_bin = None
            self.last_selection_reason = "no_mature_anchor"
            return None

        by_bin: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for anchor in mature_anchors:
            by_bin[int(anchor["metadata"]["length_bin"])].append(anchor)
        available_bins = sorted(by_bin)

        def gap(length_bin: int) -> int:
            last_step = int(self.last_bin_check_step[length_bin])
            return step - last_step if last_step >= 0 else step + 1

        overdue_bins = [
            length_bin
            for length_bin in available_bins
            if gap(length_bin) >= self.max_bin_check_gap_steps
        ]
        preference_rank = {
            length_bin: rank
            for rank, length_bin in enumerate(self.prefer_length_bins)
        }
        if overdue_bins:
            selected_bin = max(
                overdue_bins,
                key=lambda length_bin: (
                    gap(length_bin),
                    -int(self.bin_measurement_counts[length_bin]),
                    float(self.bin_drift_ema[length_bin]),
                    -preference_rank.get(length_bin, 99),
                ),
            )
            selection_reason = "forced_stratified_coverage"
        else:
            # Between mandatory coverage checks, spend extra forward budget on
            # the bucket with the largest measured behavioral tail risk.
            selected_bin = max(
                available_bins,
                key=lambda length_bin: (
                    float(self.bin_drift_ema[length_bin])
                    + min(0.02, 0.001 * gap(length_bin)),
                    -int(self.bin_measurement_counts[length_bin]),
                    -preference_rank.get(length_bin, 99),
                ),
            )
            selection_reason = "worst_bin_ema"

        selected = max(
            by_bin[selected_bin],
            key=lambda anchor: self._priority(anchor, step=int(step)),
        )
        selected["last_used_step"] = step
        selected["use_count"] = int(selected.get("use_count", 0)) + 1
        self.last_selected_anchor_id = int(selected["anchor_id"])
        self.last_selected_bin = int(selected_bin)
        self.last_selection_reason = selection_reason
        self.last_bin_check_step[selected_bin] = step
        return selected

    def attach(
        self,
        batch,
        *,
        step: int,
        dp_world_size: int,
        local_mini_batch_size: int,
    ) -> dict[str, Any]:
        """Attach one rank-synchronous anchor to every optimizer mini-batch.

        FSDP requires both data-parallel ranks to enter the additional anchor
        forward at the same point.  Marking the first row of every *local*
        PPO mini-batch guarantees that symmetry and also prevents a later
        mini-batch in the same optimizer step from updating without the guard.
        """

        batch_size = len(batch)
        dp_world_size = int(dp_world_size)
        if batch_size % dp_world_size != 0:
            raise RuntimeError("PAC batch must divide evenly across DP ranks")
        shard_size = batch_size // dp_world_size
        local_mini_batch_size = int(local_mini_batch_size)
        if (
            local_mini_batch_size <= 0
            or shard_size % local_mini_batch_size != 0
        ):
            raise RuntimeError(
                "PAC local shard must divide evenly into PPO mini-batches: "
                f"shard={shard_size}, mini_batch={local_mini_batch_size}"
            )
        selected = self.select_anchor(step=int(step))
        batch_device = batch.batch["input_ids"].device

        if selected is None:
            # Shapes follow current tensors, but all rows are inactive.  This
            # lets a fresh empty memory pass through exactly the same actor API.
            source = {
                name: batch.batch[name][0].detach().to("cpu")
                for name in ("input_ids", "attention_mask", "position_ids", "responses")
            }
            anchor_mask = torch.zeros_like(batch.batch["responses"][0], dtype=torch.bool, device="cpu")
            ref_log_probs = torch.zeros_like(batch.batch["old_log_probs"][0], device="cpu")
            mm_value = None
            anchor_id = -1
        else:
            source = selected["tensors"]
            anchor_mask = selected["anchor_mask"]
            ref_log_probs = selected["ref_log_probs"]
            mm_value = selected["multi_modal_inputs"]
            anchor_id = int(selected["anchor_id"])

        active_rows = (
            {
                rank * shard_size + local_offset
                for rank in range(dp_world_size)
                for local_offset in range(
                    0, shard_size, local_mini_batch_size
                )
            }
            if selected is not None
            else set()
        )
        tensor_sources = {
            "pac_anchor_input_ids": source["input_ids"],
            "pac_anchor_attention_mask": source["attention_mask"],
            "pac_anchor_position_ids": source["position_ids"],
            "pac_anchor_responses": source["responses"],
            "pac_anchor_loss_mask": anchor_mask.to(torch.int64),
            "pac_anchor_ref_log_probs": ref_log_probs,
        }
        for name, tensor in tensor_sources.items():
            rows = []
            for row_index in range(batch_size):
                if row_index in active_rows:
                    rows.append(tensor)
                else:
                    rows.append(torch.zeros_like(tensor))
            batch.batch[name] = torch.stack(rows, dim=0).to(batch_device)

        present = torch.zeros((batch_size, 1), dtype=torch.bool, device=batch_device)
        for row_index in active_rows:
            present[row_index, 0] = True
        batch.batch["pac_anchor_present"] = present
        effective_lambda = self.dual_lambda if int(step) > self.warmup_steps else 0.0
        batch.batch["pac_anchor_lambda"] = torch.full(
            (batch_size, 1), float(effective_lambda), dtype=torch.float32, device=batch_device
        )
        batch.batch["pac_anchor_margin"] = torch.full(
            (batch_size, 1), self.margin_nats, dtype=torch.float32, device=batch_device
        )
        batch.batch["pac_anchor_id"] = torch.full(
            (batch_size, 1), anchor_id, dtype=torch.int64, device=batch_device
        )
        mm_rows = []
        for row_index in range(batch_size):
            # The actor constructs a new device dictionary and never mutates
            # this payload. Reusing the immutable CPU object avoids four deep
            # copies of a potentially long multimodal history in the driver.
            mm_rows.append(mm_value if row_index in active_rows else None)
        batch.non_tensor_batch["pac_anchor_multi_modal_inputs"] = _object_array(mm_rows)
        anchor_context_tokens = int(
            source["attention_mask"].to(torch.int64).sum().item()
        ) if selected is not None else 0
        selected_age_steps = (
            int(step) - int(selected["created_step"])
            if selected is not None
            else -1
        )
        mature_anchor_count = sum(
            int(step) - int(anchor["created_step"])
            >= self.min_anchor_age_steps
            for anchor in self.anchors.values()
        )
        return {
            "selected_anchor_id": anchor_id,
            "selected_bin": (
                -1 if self.last_selected_bin is None else self.last_selected_bin
            ),
            "selected_age_steps": selected_age_steps,
            "selection_reason": self.last_selection_reason,
            "active": selected is not None,
            "effective_lambda": float(effective_lambda),
            "memory_size": len(self.anchors),
            "mature_anchor_count": int(mature_anchor_count),
            "bin_counts": self._bin_counts(),
            "active_rows": len(active_rows),
            "active_rows_per_rank": (
                len(active_rows) // dp_world_size if dp_world_size else 0
            ),
            "anchor_context_tokens": anchor_context_tokens,
            "total_anchor_forward_tokens": (
                anchor_context_tokens * len(active_rows)
            ),
            "max_context_tokens": self.max_context_tokens,
            "rejected_over_budget": self.last_rejected_over_budget,
            "total_rejected_over_budget": self.total_rejected_over_budget,
            "rejected_over_budget_by_bin": list(
                self.last_rejected_over_budget_by_bin
            ),
            "total_rejected_over_budget_by_bin": list(
                self.total_rejected_over_budget_by_bin
            ),
        }

    def observe_actor_metrics(
        self,
        *,
        step: int,
        actor_metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        anchor_id = self.last_selected_anchor_id
        drift = float(actor_metrics.get("actor/pac_anchor_drift", 0.0))
        violation = float(actor_metrics.get("actor/pac_anchor_violation", 0.0))
        effective_lambda = float(
            actor_metrics.get("actor/pac_anchor_lambda", 0.0)
        )
        anchor_loss = float(actor_metrics.get("actor/pac_anchor_loss", 0.0))
        if anchor_id is not None and anchor_id in self.anchors:
            anchor = self.anchors[anchor_id]
            anchor["last_drift"] = drift
            anchor["last_violation"] = violation
            length_bin = int(anchor["metadata"]["length_bin"])
            decay = self.bin_drift_ema_decay
            if self.bin_measurement_counts[length_bin] == 0:
                self.bin_drift_ema[length_bin] = drift
            else:
                self.bin_drift_ema[length_bin] = (
                    decay * self.bin_drift_ema[length_bin]
                    + (1.0 - decay) * drift
                )
            self.bin_measurement_counts[length_bin] += 1
            self.total_constraint_forwards += 1
            nonzero_violation = int(violation > 0.0)
            nonzero_loss = int(
                anchor_loss > 0.0 and effective_lambda > 0.0
            )
            self.total_nonzero_violations += nonzero_violation
            self.total_nonzero_anchor_losses += nonzero_loss
            # "updates" now means a nonzero behavioral constraint gradient,
            # not merely that lambda was configured above zero.
            self.total_constraint_updates += nonzero_loss
        old_lambda = self.dual_lambda
        if int(step) > self.warmup_steps and anchor_id is not None:
            self.dual_lambda = min(
                self.dual_max,
                max(
                    0.0,
                    self.dual_lambda
                    + self.dual_lr * (violation - self.target_violation),
                ),
            )
        drifts = [float(anchor.get("last_drift", 0.0)) for anchor in self.anchors.values()]
        drifts_sorted = sorted(drifts)

        def quantile(probability: float) -> float:
            if not drifts_sorted:
                return 0.0
            index = min(len(drifts_sorted) - 1, int(math.ceil(probability * len(drifts_sorted))) - 1)
            return drifts_sorted[max(0, index)]

        report = {
            "step": int(step),
            "selected_anchor_id": -1 if anchor_id is None else int(anchor_id),
            "selected_bin": (
                -1 if self.last_selected_bin is None else self.last_selected_bin
            ),
            "selection_reason": self.last_selection_reason,
            "memory_size": len(self.anchors),
            "drift": drift,
            "violation": violation,
            "drift_p50": quantile(0.50),
            "drift_p80": quantile(0.80),
            "drift_max": max(drifts, default=0.0),
            "dual_lambda_before": old_lambda,
            "dual_lambda_after": self.dual_lambda,
            "total_collected": self.total_collected,
            "total_evicted": self.total_evicted,
            "total_constraint_forwards": self.total_constraint_forwards,
            "total_constraint_updates": self.total_constraint_updates,
            "total_nonzero_violations": self.total_nonzero_violations,
            "total_nonzero_anchor_losses": self.total_nonzero_anchor_losses,
            "total_rejected_over_budget": self.total_rejected_over_budget,
            "bin_counts": self._bin_counts(),
            "bin_drift_ema": list(self.bin_drift_ema),
            "bin_measurement_counts": list(self.bin_measurement_counts),
            "last_bin_check_step": list(self.last_bin_check_step),
        }
        self.outcome_history.append(report)
        self.outcome_history = self.outcome_history[-200:]
        return report

    def evidence_rows(self) -> list[dict[str, Any]]:
        rows = []
        for anchor in self.anchors.values():
            rows.append(
                {
                    "anchor_id": int(anchor["anchor_id"]),
                    "created_step": int(anchor["created_step"]),
                    "last_confirmed_step": int(anchor["last_confirmed_step"]),
                    "confirm_count": int(anchor["confirm_count"]),
                    "last_used_step": int(anchor["last_used_step"]),
                    "use_count": int(anchor["use_count"]),
                    "last_drift": float(anchor["last_drift"]),
                    "last_violation": float(anchor["last_violation"]),
                    **copy.deepcopy(anchor["metadata"]),
                }
            )
        return rows

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PAC_ANCHOR_SCHEMA_VERSION,
            "config": {
                "seed": self.seed,
                "capacity": self.capacity,
                "margin_nats": self.margin_nats,
                "dual_lr": self.dual_lr,
                "dual_max": self.dual_max,
                "target_violation": self.target_violation,
                "warmup_steps": self.warmup_steps,
                "max_per_scene": self.max_per_scene,
                "max_context_tokens": self.max_context_tokens,
                "prefer_length_bins": self.prefer_length_bins,
                "min_anchor_age_steps": self.min_anchor_age_steps,
                "max_bin_check_gap_steps": self.max_bin_check_gap_steps,
                "bin_drift_ema_decay": self.bin_drift_ema_decay,
            },
            "rng_state": self.rng.getstate(),
            "dual_lambda": self.dual_lambda,
            "anchors": list(self.anchors.values()),
            "next_anchor_id": self.next_anchor_id,
            "last_selected_anchor_id": self.last_selected_anchor_id,
            "last_selected_bin": self.last_selected_bin,
            "last_selection_reason": self.last_selection_reason,
            "last_bin_check_step": list(self.last_bin_check_step),
            "bin_drift_ema": list(self.bin_drift_ema),
            "bin_measurement_counts": list(self.bin_measurement_counts),
            "total_collected": self.total_collected,
            "total_evicted": self.total_evicted,
            "total_constraint_forwards": self.total_constraint_forwards,
            "total_constraint_updates": self.total_constraint_updates,
            "total_nonzero_violations": self.total_nonzero_violations,
            "total_nonzero_anchor_losses": self.total_nonzero_anchor_losses,
            "total_rejected_over_budget": self.total_rejected_over_budget,
            "last_rejected_over_budget": self.last_rejected_over_budget,
            "total_rejected_over_budget_by_bin": list(
                self.total_rejected_over_budget_by_bin
            ),
            "last_rejected_over_budget_by_bin": list(
                self.last_rejected_over_budget_by_bin
            ),
            "outcome_history": self.outcome_history,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema_version") != PAC_ANCHOR_SCHEMA_VERSION:
            raise RuntimeError(f"unsupported PAC anchor state: {state.get('schema_version')}")
        expected = self.state_dict()["config"]
        saved = dict(state["config"])
        saved["prefer_length_bins"] = tuple(saved["prefer_length_bins"])
        if saved != expected:
            raise RuntimeError(f"PAC anchor configuration mismatch: saved={saved}, current={expected}")
        self.rng.setstate(state["rng_state"])
        self.dual_lambda = float(state["dual_lambda"])
        self.anchors = OrderedDict(
            (int(anchor["anchor_id"]), anchor) for anchor in state["anchors"]
        )
        self.key_to_id = {
            tuple(anchor["key"]): int(anchor_id)
            for anchor_id, anchor in self.anchors.items()
        }
        self.next_anchor_id = int(state["next_anchor_id"])
        selected = state.get("last_selected_anchor_id")
        self.last_selected_anchor_id = None if selected is None else int(selected)
        selected_bin = state.get("last_selected_bin")
        self.last_selected_bin = (
            None if selected_bin is None else int(selected_bin)
        )
        self.last_selection_reason = str(
            state.get("last_selection_reason", "none")
        )
        self.last_bin_check_step = [
            int(value) for value in state["last_bin_check_step"]
        ]
        self.bin_drift_ema = [
            float(value) for value in state["bin_drift_ema"]
        ]
        self.bin_measurement_counts = [
            int(value) for value in state["bin_measurement_counts"]
        ]
        if not all(
            len(values) == 5
            for values in (
                self.last_bin_check_step,
                self.bin_drift_ema,
                self.bin_measurement_counts,
            )
        ):
            raise RuntimeError("PAC stratified state must contain five bins")
        self.total_collected = int(state.get("total_collected", len(self.anchors)))
        self.total_evicted = int(state.get("total_evicted", 0))
        self.total_constraint_forwards = int(
            state.get("total_constraint_forwards", 0)
        )
        self.total_constraint_updates = int(state.get("total_constraint_updates", 0))
        self.total_nonzero_violations = int(
            state.get("total_nonzero_violations", 0)
        )
        self.total_nonzero_anchor_losses = int(
            state.get("total_nonzero_anchor_losses", 0)
        )
        self.total_rejected_over_budget = int(
            state.get("total_rejected_over_budget", 0)
        )
        self.last_rejected_over_budget = int(
            state.get("last_rejected_over_budget", 0)
        )
        self.total_rejected_over_budget_by_bin = [
            int(value)
            for value in state["total_rejected_over_budget_by_bin"]
        ]
        self.last_rejected_over_budget_by_bin = [
            int(value)
            for value in state["last_rejected_over_budget_by_bin"]
        ]
        if (
            len(self.total_rejected_over_budget_by_bin) != 5
            or len(self.last_rejected_over_budget_by_bin) != 5
        ):
            raise RuntimeError(
                "PAC rejection state must contain five length bins"
            )
        self.outcome_history = list(state.get("outcome_history", []))[-200:]
