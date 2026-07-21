from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from typing import Any, Mapping, Sequence


def _finite(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def recoverable_candidate_from_info(
    info: Mapping[str, Any],
    *,
    source_step: int,
    source_rollout_index: int,
    min_progress_m: float = 1.0,
    min_regression_m: float = 0.5,
    min_steps_after_best: int = 3,
    success_distance: float = 3.0,
    max_best_distance: float = 6.0,
    near_best_tolerance_m: float = 0.0,
    max_prefix_actions: int | None = None,
) -> dict[str, Any] | None:
    """Extract a turn-boundary RBS prefix from one failed rollout.

    A model response may execute up to three atomic actions.  Only completed,
    non-terminal response boundaries are eligible because those are the states
    for which both the simulator and the causal chat history can be replayed
    exactly.
    """

    if bool(info.get("task_success", False)):
        return None
    if str(info.get("sample_state_type", "normal")).lower() != "normal":
        return None
    split = str(info.get("split", "")).strip()
    if not split:
        # Fail closed: an episode ID without its split is ambiguous and cannot
        # be used for exact replay.
        return None
    replay_history = [str(action) for action in info.get("replay_history_actions", [])]
    if replay_history:
        # First-version mining is deliberately from episode starts.  Mining a
        # replayed trajectory would require recursively carrying its original
        # policy response/trace provenance.
        return None

    start_distance = _finite(info.get("rollout_start_distance"))
    final_distance = _finite(info.get("distance_to_goal"))
    replay_trace = list(info.get("replay_trace", []))
    trajectory = list(info.get("gen_traj", []))
    if start_distance is None or final_distance is None or len(replay_trace) != 1:
        return None
    if (
        not trajectory
        or not replay_trace[0].get("state_key")
        or not replay_trace[0].get("model_observation_sha256")
    ):
        return None

    states = [
        {
            "distance": start_distance,
            "action_count": 0,
            "groups": [],
            "responses": [],
            "trace": [replay_trace[0]],
        }
    ]
    actions: list[str] = []
    groups: list[list[str]] = []
    responses: list[str] = []
    trace = [replay_trace[0]]

    for turn in trajectory:
        turn_actions = [str(action) for action in turn.get("extracted_actions", [])]
        if bool(turn.get("done", False)):
            continue
        signature = turn.get("physical_state_signature")
        distance = _finite(turn.get("distance_to_goal"))
        if (
            not turn_actions
            or signature is None
            or distance is None
            or not signature.get("state_key")
            or not signature.get("model_observation_sha256")
        ):
            return None
        if any(action.strip().lower() == "stop" for action in turn_actions):
            return None
        actions.extend(turn_actions)
        groups.append(turn_actions)
        responses.append(str(turn.get("response", "")))
        trace.append(signature)
        states.append(
            {
                "distance": distance,
                "action_count": len(actions),
                "groups": [list(group) for group in groups],
                "responses": list(responses),
                "trace": list(trace),
                "actions": list(actions),
                "best_turn": int(turn.get("env_local_turn", len(groups))),
            }
        )

    if len(states) <= 1:
        return None
    minimum_distance = min(float(state["distance"]) for state in states)
    # Prefer the earliest state that is already near the trajectory's best
    # distance.  This preserves more recovery suffix while avoiding a long
    # replay prefix for a negligible final approach gain.
    near_best_states = [
        state
        for state in states
        if float(state["distance"])
        <= minimum_distance + float(near_best_tolerance_m)
    ]
    best_state = min(
        near_best_states,
        key=lambda state: (int(state["action_count"]), float(state["distance"])),
    )
    best_distance = float(best_state["distance"])
    final_step = int(info.get("env_local_step", 0))
    steps_after_best = final_step - int(best_state["action_count"])
    progress_gain = start_distance - best_distance
    regression = final_distance - best_distance

    eligible = (
        progress_gain >= float(min_progress_m)
        and regression >= float(min_regression_m)
        and best_distance > float(success_distance)
        and best_distance <= float(max_best_distance)
        and steps_after_best >= int(min_steps_after_best)
        and int(best_state["action_count"]) > 0
        and (
            max_prefix_actions is None
            or int(best_state["action_count"]) <= int(max_prefix_actions)
        )
    )
    if not eligible:
        return None

    payload = {
        "schema_version": "activevln.rbs.v1",
        "state_type": "recoverable_best",
        "episode_id": int(info["episode_id"]),
        "data_source": str(info.get("data_source", "r2r")),
        "split": split,
        "instruction": str(info.get("instruction", "")),
        "history_actions": best_state["actions"],
        "history_action_groups": best_state["groups"],
        "history_responses": best_state["responses"],
        "expected_replay_trace": best_state["trace"],
        "start_distance": start_distance,
        "best_distance": best_distance,
        "final_distance": final_distance,
        "progress_gain_m": progress_gain,
        "regression_m": regression,
        "steps_after_best": steps_after_best,
        "best_turn": int(best_state.get("best_turn", 0)),
        "best_action_count": int(best_state["action_count"]),
        "source_training_step": int(source_step),
        "source_rollout_index": int(source_rollout_index),
        "label_source": "policy_failure",
        "expert_actions": [],
    }
    payload["candidate_id"] = hashlib.sha256(
        json.dumps(
            {
                "episode_id": payload["episode_id"],
                "split": payload["split"],
                "history_responses": payload["history_responses"],
                "best_state_key": payload["expected_replay_trace"][-1][
                    "state_key"
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return payload


def candidate_rank(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        -float(candidate["regression_m"]),
        -float(candidate["progress_gain_m"]),
        float(candidate["best_distance"]),
        int(candidate["best_action_count"]),
        str(candidate["candidate_id"]),
    )


def select_online_rbs_group_candidates(
    infos: Sequence[Mapping[str, Any]],
    task_successes: Sequence[bool],
    *,
    rollout_n: int,
    source_step: int,
    min_progress_m: float = 1.0,
    min_regression_m: float = 0.5,
    min_steps_after_best: int = 3,
    success_distance: float = 3.0,
    max_best_distance: float = 6.0,
    near_best_tolerance_m: float = 0.0,
    max_prefix_actions: int | None = None,
    require_all_failed_group: bool = True,
) -> dict[int, dict[str, Any]]:
    """Choose at most one online RBS state from each GRPO group.

    Every returned candidate comes from the group's just-completed normal
    rollouts.  With ``require_all_failed_group=True`` (the backwards-compatible
    default), groups containing a success are skipped.  A replay buffer may set
    it to false and mine failed trajectories from mixed groups as additional
    future supply.  Selecting one state per source group avoids flooding the
    buffer with highly correlated states.
    """

    rollout_n = int(rollout_n)
    if rollout_n <= 0:
        raise ValueError("rollout_n must be positive")
    if len(infos) != len(task_successes):
        raise ValueError(
            "infos/task_successes length mismatch: "
            f"{len(infos)} != {len(task_successes)}"
        )
    if len(infos) % rollout_n != 0:
        raise ValueError(
            f"rollout count {len(infos)} is not divisible by rollout_n={rollout_n}"
        )

    selected: dict[int, dict[str, Any]] = {}
    for group_idx, group_start in enumerate(range(0, len(infos), rollout_n)):
        group_end = group_start + rollout_n
        if require_all_failed_group and any(
            bool(value) for value in task_successes[group_start:group_end]
        ):
            continue

        candidates = []
        for rollout_idx in range(group_start, group_end):
            candidate = recoverable_candidate_from_info(
                infos[rollout_idx],
                source_step=int(source_step),
                source_rollout_index=rollout_idx,
                min_progress_m=float(min_progress_m),
                min_regression_m=float(min_regression_m),
                min_steps_after_best=int(min_steps_after_best),
                success_distance=float(success_distance),
                max_best_distance=float(max_best_distance),
                near_best_tolerance_m=float(near_best_tolerance_m),
                max_prefix_actions=(
                    None
                    if max_prefix_actions is None
                    else int(max_prefix_actions)
                ),
            )
            if candidate is not None:
                candidates.append(candidate)
        if candidates:
            selected[group_idx] = min(candidates, key=candidate_rank)
    return selected


class OnlineRBSReplayBuffer:
    """Small in-process replay reservoir for exact online RBS bundles.

    A bundle contains both the candidate and the source prompt snapshot.  The
    caller is responsible for keeping that snapshot atomic with the candidate
    when installing it into a retry group.  Candidate IDs are single-use for
    the lifetime of the worker, even after capacity or TTL eviction.
    """

    def __init__(
        self,
        *,
        capacity: int,
        ttl_steps: int,
        initial_quota_credit: float = 0.0,
    ) -> None:
        if int(capacity) <= 0:
            raise ValueError("online RBS buffer capacity must be positive")
        if int(ttl_steps) <= 0:
            raise ValueError("online RBS buffer ttl_steps must be positive")
        if not 0.0 <= float(initial_quota_credit) < 1.0:
            raise ValueError("initial quota credit must be in [0, 1)")
        self.capacity = int(capacity)
        self.ttl_steps = int(ttl_steps)
        self._entries: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._seen_ids: set[str] = set()
        self._quota_credit = float(initial_quota_credit)
        self.added = 0
        self.consumed = 0
        self.expired = 0
        self.capacity_evicted = 0

    def __len__(self) -> int:
        return len(self._entries)

    def prune(self, *, current_step: int) -> int:
        current_step = int(current_step)
        expired_ids = [
            candidate_id
            for candidate_id, bundle in self._entries.items()
            if current_step - int(bundle["candidate"]["source_training_step"])
            > self.ttl_steps
        ]
        for candidate_id in expired_ids:
            self._entries.pop(candidate_id)
        self.expired += len(expired_ids)
        return len(expired_ids)

    def add(self, bundle: Mapping[str, Any], *, current_step: int) -> bool:
        candidate = bundle.get("candidate")
        if not isinstance(candidate, Mapping):
            raise ValueError("online RBS bundle is missing candidate metadata")
        candidate_id = str(candidate.get("candidate_id", ""))
        if not candidate_id:
            raise ValueError("online RBS candidate is missing candidate_id")
        if candidate_id in self._seen_ids:
            return False
        self.prune(current_step=int(current_step))
        self._entries[candidate_id] = dict(bundle)
        self._seen_ids.add(candidate_id)
        self.added += 1
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self.capacity_evicted += 1
        return True

    def allocate_quota(self, *, batch_size: int, fraction: float) -> int:
        batch_size = int(batch_size)
        fraction = float(fraction)
        if batch_size <= 0:
            raise ValueError("online RBS quota batch_size must be positive")
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("online RBS target fraction must be in [0, 1]")
        self._quota_credit += batch_size * fraction
        quota = int(math.floor(self._quota_credit + 1.0e-12))
        self._quota_credit -= quota
        return min(quota, batch_size)

    def pop_best(self, *, count: int, current_step: int) -> list[dict[str, Any]]:
        self.prune(current_step=int(current_step))
        count = max(0, min(int(count), len(self._entries)))
        ordered_ids = sorted(
            self._entries,
            key=lambda candidate_id: (
                candidate_rank(self._entries[candidate_id]["candidate"]),
                int(
                    self._entries[candidate_id]["candidate"][
                        "source_training_step"
                    ]
                ),
                candidate_id,
            ),
        )[:count]
        output = [self._entries.pop(candidate_id) for candidate_id in ordered_ids]
        self.consumed += len(output)
        return output

    def stats(self) -> dict[str, int]:
        return {
            "size": len(self),
            "added": self.added,
            "consumed": self.consumed,
            "expired": self.expired,
            "capacity_evicted": self.capacity_evicted,
        }
