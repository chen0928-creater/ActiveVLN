from __future__ import annotations

import copy
import math
import random
from collections import OrderedDict, defaultdict
from typing import Any, Mapping

import numpy as np
import torch


PAC_ANCHOR_SCHEMA_VERSION = "activevln.pac_anchor.cost_bounded_route_cvar_v3"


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

        self.anchors: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self.key_to_id: dict[tuple[Any, ...], int] = {}
        self.next_anchor_id = 0
        self.last_selected_anchor_id: int | None = None
        self.total_collected = 0
        self.total_evicted = 0
        self.total_constraint_updates = 0
        self.total_rejected_over_budget = 0
        self.last_rejected_over_budget = 0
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
        # Previously measured tail drift is the primary control signal.  A
        # small staleness/under-use bonus prevents permanently ignoring new
        # anchors whose drift has not yet been measured.
        last_drift = float(anchor.get("last_drift", 0.0))
        last_used = int(anchor.get("last_used_step", -1))
        age_since_use = max(0, int(step) - last_used) if last_used >= 0 else int(step) + 1
        length_bin = int(anchor["metadata"].get("length_bin", 4))
        return (
            last_drift + min(0.02, 0.0002 * age_since_use),
            -int(anchor.get("use_count", 0)),
            length_bin,
            -int(anchor["metadata"].get("context_tokens", 0)),
            -int(anchor["anchor_id"]),
        )

    def _evict_if_needed(self) -> None:
        while len(self.anchors) > self.capacity:
            scene_counts: dict[str, int] = defaultdict(int)
            for anchor in self.anchors.values():
                scene_counts[str(anchor["metadata"].get("scene_id", ""))] += 1

            # Prefer evicting duplicate-scene, low-drift, frequently used
            # entries.  This retains both behavioral tail risk and coverage.
            victim_id = min(
                self.anchors,
                key=lambda anchor_id: (
                    scene_counts[
                        str(self.anchors[anchor_id]["metadata"].get("scene_id", ""))
                    ]
                    <= self.max_per_scene,
                    float(self.anchors[anchor_id].get("last_drift", 0.0)),
                    -int(self.anchors[anchor_id].get("use_count", 0)),
                    int(self.anchors[anchor_id]["created_step"]),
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
        bin_rank = {length_bin: rank for rank, length_bin in enumerate(self.prefer_length_bins)}
        candidates = []
        rejected_over_budget = 0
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
            if context_tokens > self.max_context_tokens:
                rejected_over_budget += 1
                continue
            length_bin = int(info.get("initial_normal_length_bin", 4))
            masked_ref = batch.batch["old_log_probs"][row_index][
                candidate_mask[row_index]
            ]
            mean_ref_logp = float(masked_ref.float().mean().item())
            candidates.append(
                (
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

        # Keep at most one low-confidence successful branch from each episode.
        # This is more informative and diverse than storing two near-identical
        # branches from the first easy 4/4 group encountered in row order.
        candidates.sort(
            key=lambda row: (
                row[0],
                row[1],
                int(row[3].get("env_local_step", 0)),
                row[2],
            )
        )
        unique_candidates = []
        seen_episodes = set()
        for candidate in candidates:
            episode_id = int(
                candidate[3].get(
                    "initial_normal_episode_id",
                    candidate[3].get("episode_id", -1),
                )
            )
            if episode_id in seen_episodes:
                continue
            seen_episodes.add(episode_id)
            unique_candidates.append(candidate)
            if len(unique_candidates) == 2:
                break

        # At most two new contexts per optimizer step bounds host memory and
        # prevents one easy batch from replacing the whole memory.
        for (
            _,
            mean_ref_logp,
            row_index,
            info,
            token_count,
            context_tokens,
        ) in unique_candidates:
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
                    "length_bin": int(info.get("initial_normal_length_bin", -1)),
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
        if not self.anchors:
            self.last_selected_anchor_id = None
            return None
        # The first few steps are collection/measurement warmup.  Anchors are
        # still attached so their drift is logged, while lambda remains zero
        # in the attachment until the warmup is over.
        selected = max(
            self.anchors.values(),
            key=lambda anchor: self._priority(anchor, step=int(step)),
        )
        selected["last_used_step"] = int(step)
        selected["use_count"] = int(selected.get("use_count", 0)) + 1
        self.last_selected_anchor_id = int(selected["anchor_id"])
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
        return {
            "selected_anchor_id": anchor_id,
            "active": selected is not None,
            "effective_lambda": float(effective_lambda),
            "memory_size": len(self.anchors),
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
        if anchor_id is not None and anchor_id in self.anchors:
            anchor = self.anchors[anchor_id]
            anchor["last_drift"] = drift
            anchor["last_violation"] = violation
            self.total_constraint_updates += int(
                float(actor_metrics.get("actor/pac_anchor_lambda", 0.0)) > 0.0
            )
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
            "total_constraint_updates": self.total_constraint_updates,
            "total_rejected_over_budget": self.total_rejected_over_budget,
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
            },
            "rng_state": self.rng.getstate(),
            "dual_lambda": self.dual_lambda,
            "anchors": list(self.anchors.values()),
            "next_anchor_id": self.next_anchor_id,
            "last_selected_anchor_id": self.last_selected_anchor_id,
            "total_collected": self.total_collected,
            "total_evicted": self.total_evicted,
            "total_constraint_updates": self.total_constraint_updates,
            "total_rejected_over_budget": self.total_rejected_over_budget,
            "last_rejected_over_budget": self.last_rejected_over_budget,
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
        self.total_collected = int(state.get("total_collected", len(self.anchors)))
        self.total_evicted = int(state.get("total_evicted", 0))
        self.total_constraint_updates = int(state.get("total_constraint_updates", 0))
        self.total_rejected_over_budget = int(
            state.get("total_rejected_over_budget", 0)
        )
        self.last_rejected_over_budget = int(
            state.get("last_rejected_over_budget", 0)
        )
        self.outcome_history = list(state.get("outcome_history", []))[-200:]
