from __future__ import annotations

import hashlib
import json
import math
import random
from collections import OrderedDict, deque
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


def counterfactual_candidate_from_info(
    info: Mapping[str, Any],
    *,
    source_step: int,
    source_rollout_index: int,
    min_progress_m: float = 1.0,
    success_distance: float = 3.0,
    near_best_tolerance_m: float = 0.5,
    min_remaining_actions: int = 20,
    min_remaining_turns: int = 8,
) -> dict[str, Any] | None:
    """Extract one budget-preserving counterfactual branch state.

    The state is selected only from completed, non-terminal model turns of a
    failed episode-start rollout.  Its replay history therefore reconstructs
    both the physical simulator state and the exact causal model context.  The
    remaining budgets are derived from the rollout's official per-episode
    action budget and turn budget rather than from a separate RBS budget.
    """

    if bool(info.get("task_success", False)):
        return None
    if str(info.get("sample_state_type", "normal")).lower() != "normal":
        return None
    split = str(info.get("split", "")).strip()
    if not split:
        return None
    if [str(action) for action in info.get("replay_history_actions", [])]:
        return None

    start_distance = _finite(info.get("rollout_start_distance"))
    final_distance = _finite(info.get("distance_to_goal"))
    step_budget = info.get("step_budget")
    turn_budget = info.get("turn_budget")
    replay_trace = list(info.get("replay_trace", []))
    trajectory = list(info.get("gen_traj", []))
    try:
        step_budget = int(step_budget)
        turn_budget = int(turn_budget)
    except (TypeError, ValueError):
        return None
    if (
        start_distance is None
        or final_distance is None
        or step_budget <= 0
        or turn_budget <= 0
        or len(replay_trace) != 1
        or not trajectory
        or not replay_trace[0].get("state_key")
        or not replay_trace[0].get("model_observation_sha256")
    ):
        return None

    states = [
        {
            "distance": start_distance,
            "action_count": 0,
            "turn_count": 0,
            "groups": [],
            "responses": [],
            "trace": [replay_trace[0]],
            "actions": [],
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
            or any(action.strip().lower() == "stop" for action in turn_actions)
        ):
            return None
        actions.extend(turn_actions)
        groups.append(turn_actions)
        responses.append(str(turn.get("response", "")))
        trace.append(signature)
        states.append(
            {
                "distance": distance,
                "action_count": len(actions),
                "turn_count": len(groups),
                "groups": [list(group) for group in groups],
                "responses": list(responses),
                "trace": list(trace),
                "actions": list(actions),
            }
        )

    if len(states) <= 1:
        return None
    minimum_distance = min(float(state["distance"]) for state in states)
    eligible_states = [
        state
        for state in states
        if int(state["action_count"]) > 0
        and float(state["distance"])
        <= minimum_distance + float(near_best_tolerance_m)
        and float(state["distance"]) > float(success_distance)
        and start_distance - float(state["distance"]) >= float(min_progress_m)
        and step_budget - int(state["action_count"])
        >= int(min_remaining_actions)
        and turn_budget - int(state["turn_count"])
        >= int(min_remaining_turns)
    ]
    if not eligible_states:
        return None

    # "Earliest near-best": keep more suffix budget when two points are
    # effectively the same best state.
    best_state = min(
        eligible_states,
        key=lambda state: (
            int(state["action_count"]),
            int(state["turn_count"]),
            float(state["distance"]),
        ),
    )
    best_distance = float(best_state["distance"])
    remaining_actions = step_budget - int(best_state["action_count"])
    remaining_turns = turn_budget - int(best_state["turn_count"])
    payload = {
        "schema_version": "activevln.counterfactual_rbs.v1",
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
        "progress_gain_m": start_distance - best_distance,
        "best_turn": int(best_state["turn_count"]),
        "best_action_count": int(best_state["action_count"]),
        "official_step_budget": step_budget,
        "official_turn_budget": turn_budget,
        "remaining_action_budget": remaining_actions,
        "remaining_turn_budget": remaining_turns,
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


def select_counterfactual_rbs_group_candidates(
    infos: Sequence[Mapping[str, Any]],
    task_successes: Sequence[bool],
    *,
    rollout_n: int,
    source_step: int,
    min_progress_m: float = 1.0,
    success_distance: float = 3.0,
    near_best_tolerance_m: float = 0.5,
    min_remaining_actions: int = 20,
    min_remaining_turns: int = 8,
    distance_tie_tolerance_m: float = 0.5,
) -> dict[int, dict[str, Any]]:
    """Select at most one immediate C-RBS state from each initial 0/4 group."""

    rollout_n = int(rollout_n)
    if rollout_n <= 1:
        raise ValueError("counterfactual RBS requires rollout_n > 1")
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
        if any(bool(value) for value in task_successes[group_start:group_end]):
            continue
        candidates = []
        for rollout_idx in range(group_start, group_end):
            candidate = counterfactual_candidate_from_info(
                infos[rollout_idx],
                source_step=int(source_step),
                source_rollout_index=rollout_idx,
                min_progress_m=float(min_progress_m),
                success_distance=float(success_distance),
                near_best_tolerance_m=float(near_best_tolerance_m),
                min_remaining_actions=int(min_remaining_actions),
                min_remaining_turns=int(min_remaining_turns),
            )
            if candidate is not None:
                candidates.append(candidate)
        if not candidates:
            continue
        minimum_distance = min(
            float(candidate["best_distance"]) for candidate in candidates
        )
        near_tied = [
            candidate
            for candidate in candidates
            if float(candidate["best_distance"])
            <= minimum_distance + float(distance_tie_tolerance_m)
        ]
        selected[group_idx] = min(
            near_tied,
            key=lambda candidate: (
                int(candidate["best_action_count"]),
                int(candidate["best_turn"]),
                float(candidate["best_distance"]),
                str(candidate["candidate_id"]),
            ),
        )
    return selected


def goal_completion_candidate_from_info(
    info: Mapping[str, Any],
    *,
    source_step: int,
    source_rollout_index: int,
    goal_distance: float = 3.0,
    min_remaining_actions: int = 4,
    min_remaining_turns: int = 2,
) -> dict[str, Any] | None:
    """Select the first non-terminal decision state after entering the goal zone.

    Selection uses only the prefix up to the first real ``distance <= 3m``
    state. It never searches later states for an easier suffix, and therefore
    avoids a best-state look-ahead bias. Only failed episode-start normal
    trajectories are eligible.
    """

    if bool(info.get("task_success", False)):
        return None
    if str(info.get("sample_state_type", "normal")).lower() != "normal":
        return None
    split = str(info.get("split", "")).strip()
    if not split:
        return None
    if [str(action) for action in info.get("replay_history_actions", [])]:
        return None

    start_distance = _finite(info.get("rollout_start_distance"))
    final_distance = _finite(info.get("distance_to_goal"))
    replay_trace = list(info.get("replay_trace", []))
    trajectory = list(info.get("gen_traj", []))
    try:
        step_budget = int(info.get("step_budget"))
        turn_budget = int(info.get("turn_budget"))
    except (TypeError, ValueError):
        return None
    if (
        start_distance is None
        or final_distance is None
        or step_budget <= 0
        or turn_budget <= 0
        or len(replay_trace) != 1
        or not trajectory
        or not replay_trace[0].get("state_key")
        or not replay_trace[0].get("model_observation_sha256")
    ):
        return None

    actions: list[str] = []
    groups: list[list[str]] = []
    responses: list[str] = []
    trace = [replay_trace[0]]
    for turn in trajectory:
        turn_actions = [
            str(action) for action in turn.get("extracted_actions", [])
        ]
        # A terminal state has no subsequent policy decision and cannot be a
        # replay branch point.
        if bool(turn.get("done", False)):
            break
        signature = turn.get("physical_state_signature")
        distance = _finite(turn.get("distance_to_goal"))
        if (
            not turn_actions
            or signature is None
            or distance is None
            or not signature.get("state_key")
            or not signature.get("model_observation_sha256")
            or any(action.strip().lower() == "stop" for action in turn_actions)
        ):
            return None
        actions.extend(turn_actions)
        groups.append(turn_actions)
        responses.append(str(turn.get("response", "")))
        trace.append(signature)
        if distance > float(goal_distance):
            continue

        remaining_actions = step_budget - len(actions)
        remaining_turns = turn_budget - len(groups)
        if (
            remaining_actions < int(min_remaining_actions)
            or remaining_turns < int(min_remaining_turns)
        ):
            return None
        payload = {
            "schema_version": "activevln.goal_completion.v1",
            "state_type": "goal_completion",
            "episode_id": int(info["episode_id"]),
            "data_source": str(info.get("data_source", "r2r")),
            "split": split,
            "instruction": str(info.get("instruction", "")),
            "history_actions": list(actions),
            "history_action_groups": [list(group) for group in groups],
            "history_responses": list(responses),
            "expected_replay_trace": list(trace),
            "start_distance": start_distance,
            "best_distance": float(distance),
            "first_goal_entry_distance": float(distance),
            "final_distance": final_distance,
            "completion_exited_goal_region": bool(
                final_distance > float(goal_distance)
            ),
            "best_turn": len(groups),
            "best_action_count": len(actions),
            "official_step_budget": step_budget,
            "official_turn_budget": turn_budget,
            "remaining_action_budget": remaining_actions,
            "remaining_turn_budget": remaining_turns,
            "source_training_step": int(source_step),
            "source_rollout_index": int(source_rollout_index),
            "label_source": "policy_goal_entry_without_successful_stop",
            "expert_actions": [],
        }
        payload["candidate_id"] = hashlib.sha256(
            json.dumps(
                {
                    "state_type": payload["state_type"],
                    "episode_id": payload["episode_id"],
                    "split": payload["split"],
                    "history_responses": payload["history_responses"],
                    "entry_state_key": payload["expected_replay_trace"][-1][
                        "state_key"
                    ],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return payload
    return None


def select_goal_completion_group_candidates(
    infos: Sequence[Mapping[str, Any]],
    task_successes: Sequence[bool],
    *,
    rollout_n: int,
    source_step: int,
    goal_distance: float = 3.0,
    min_remaining_actions: int = 4,
    min_remaining_turns: int = 2,
) -> dict[int, dict[str, Any]]:
    """Mine at most one independent completion state per normal initial group."""

    rollout_n = int(rollout_n)
    if rollout_n <= 1:
        raise ValueError("goal completion maturation requires rollout_n > 1")
    if len(infos) != len(task_successes):
        raise ValueError(
            "infos/task_successes length mismatch: "
            f"{len(infos)} != {len(task_successes)}"
        )
    if len(infos) % rollout_n:
        raise ValueError(
            f"rollout count {len(infos)} is not divisible by rollout_n={rollout_n}"
        )

    selected: dict[int, dict[str, Any]] = {}
    for group_idx, group_start in enumerate(range(0, len(infos), rollout_n)):
        candidates = []
        for rollout_idx in range(group_start, group_start + rollout_n):
            if bool(task_successes[rollout_idx]):
                continue
            candidate = goal_completion_candidate_from_info(
                infos[rollout_idx],
                source_step=int(source_step),
                source_rollout_index=rollout_idx,
                goal_distance=float(goal_distance),
                min_remaining_actions=int(min_remaining_actions),
                min_remaining_turns=int(min_remaining_turns),
            )
            if candidate is not None:
                candidates.append(candidate)
        if candidates:
            # Earliest entry is the only selection target. The rollout index
            # and candidate hash provide deterministic ties without consulting
            # later trajectory quality.
            selected[group_idx] = min(
                candidates,
                key=lambda candidate: (
                    int(candidate["best_action_count"]),
                    int(candidate["best_turn"]),
                    int(candidate["source_rollout_index"]),
                    str(candidate["candidate_id"]),
                ),
            )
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


class AdaptiveMaturationReplayBuffer:
    """Fresh/recycled delayed state frontier with bounded second attempts."""

    schema_version = "activevln.amr_buffer.v1"
    fresh_bins = (
        ("age_1", 1, 1),
        ("age_2_3", 2, 3),
        ("age_4_5", 4, 5),
        ("age_6_8", 6, 8),
        ("age_9_12", 9, 12),
        ("age_13_20", 13, 20),
    )
    recycled_bins = (
        ("gap_3_5", 3, 5),
        ("gap_6_8", 6, 8),
        ("gap_9_12", 9, 12),
    )

    def __init__(
        self,
        *,
        capacity: int,
        seed: int,
        fresh_age_min: int = 2,
        fresh_age_max: int = 20,
        min_retry_cooldown: int = 3,
        recycled_absolute_ttl: int = 24,
        max_attempts: int = 2,
        recycled_fraction_max: float = 0.25,
        posterior_decay: float = 0.85,
        posterior_decay_period: int = 20,
    ) -> None:
        if int(capacity) <= 0:
            raise ValueError("AMR capacity must be positive")
        if not 0 <= int(fresh_age_min) <= int(fresh_age_max):
            raise ValueError("invalid AMR fresh age range")
        if int(max_attempts) != 2:
            raise ValueError("first-version AMR requires max_attempts=2")
        if not 0.0 <= float(recycled_fraction_max) <= 1.0:
            raise ValueError("recycled_fraction_max must be in [0, 1]")
        self.capacity = int(capacity)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.fresh_age_min = int(fresh_age_min)
        self.fresh_age_max = int(fresh_age_max)
        self.min_retry_cooldown = int(min_retry_cooldown)
        self.recycled_absolute_ttl = int(recycled_absolute_ttl)
        self.max_attempts = int(max_attempts)
        self.recycled_fraction_max = float(recycled_fraction_max)
        self.posterior_decay = float(posterior_decay)
        self.posterior_decay_period = int(posterior_decay_period)
        self._fresh: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._recycled: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._seen_ids: set[str] = set()
        self._posterior = {
            "fresh": {
                name: [1.0] * 5 for name, _, _ in self.fresh_bins
            },
            "recycled": {
                name: [1.0] * 5 for name, _, _ in self.recycled_bins
            },
        }
        self._recent_pool_uses: deque[str] = deque(maxlen=20)
        self.last_decay_step = 0
        self.added = 0
        self.used = 0
        self.consumed = 0
        self.recycled = 0
        self.expired = 0
        self.capacity_evicted = 0

    def __len__(self) -> int:
        return len(self._fresh) + len(self._recycled)

    @staticmethod
    def _metrics(alpha: Sequence[float]) -> dict[str, float]:
        total = float(sum(alpha))
        q = [float(value) / total for value in alpha]
        return {
            "B": 0.75 * (q[1] + q[3]) + q[2],
            "R": 0.25 * q[1] + 0.5 * q[2] + 0.75 * q[3] + q[4],
            "A": q[1] - q[3],
            **{f"q{k}": q[k] for k in range(5)},
        }

    @staticmethod
    def _matching_bin(
        value: int, definitions: Sequence[tuple[str, int, int]]
    ) -> str | None:
        for name, low, high in definitions:
            if int(low) <= int(value) <= int(high):
                return name
        return None

    def _candidate_id(self, bundle: Mapping[str, Any]) -> str:
        candidate = bundle.get("candidate")
        if not isinstance(candidate, Mapping):
            raise ValueError("AMR bundle is missing candidate metadata")
        candidate_id = str(candidate.get("candidate_id", ""))
        if not candidate_id:
            raise ValueError("AMR candidate is missing candidate_id")
        return candidate_id

    def prune(self, *, current_step: int) -> int:
        current_step = int(current_step)
        expired_fresh = [
            candidate_id
            for candidate_id, bundle in self._fresh.items()
            if current_step
            - int(bundle["candidate"]["created_optimizer_step"])
            > self.fresh_age_max
        ]
        expired_recycled = [
            candidate_id
            for candidate_id, bundle in self._recycled.items()
            if current_step
            - int(bundle["candidate"]["created_optimizer_step"])
            > self.recycled_absolute_ttl
        ]
        for candidate_id in expired_fresh:
            self._fresh.pop(candidate_id)
        for candidate_id in expired_recycled:
            self._recycled.pop(candidate_id)
        expired = len(expired_fresh) + len(expired_recycled)
        self.expired += expired
        return expired

    def _enforce_capacity(self) -> None:
        while len(self) > self.capacity:
            if self._fresh:
                self._fresh.popitem(last=False)
            elif self._recycled:
                self._recycled.popitem(last=False)
            self.capacity_evicted += 1

    def add_fresh(
        self, bundle: Mapping[str, Any], *, current_step: int
    ) -> bool:
        candidate_id = self._candidate_id(bundle)
        if candidate_id in self._seen_ids:
            return False
        stored = dict(bundle)
        stored["candidate"] = dict(stored["candidate"])
        stored["candidate"].update(
            {
                "created_optimizer_step": int(current_step),
                "last_attempt_step": None,
                "attempt_count": 0,
                "pool_type": "fresh",
            }
        )
        self.prune(current_step=int(current_step))
        self._fresh[candidate_id] = stored
        self._seen_ids.add(candidate_id)
        self.added += 1
        self._enforce_capacity()
        return True

    def _recycled_allowed(self, *, fresh_available: bool) -> bool:
        if not fresh_available:
            # The cap is a preference over actually used groups, not a reason
            # to leave an otherwise useful retry slot empty forever.
            return True
        recent = list(self._recent_pool_uses)
        recycled = sum(pool == "recycled" for pool in recent)
        return (recycled + 1) / float(len(recent) + 1) <= (
            self.recycled_fraction_max + 1.0e-12
        )

    def _eligible_rows(
        self, *, current_step: int
    ) -> list[tuple[str, str, str, dict[str, Any], int]]:
        current_step = int(current_step)
        rows = []
        for candidate_id, bundle in self._fresh.items():
            age = current_step - int(
                bundle["candidate"]["created_optimizer_step"]
            )
            if age < self.fresh_age_min or age > self.fresh_age_max:
                continue
            age_bin = self._matching_bin(age, self.fresh_bins)
            if age_bin is not None:
                rows.append(("fresh", age_bin, candidate_id, bundle, age))
        fresh_available = bool(rows)
        if self._recycled_allowed(fresh_available=fresh_available):
            for candidate_id, bundle in self._recycled.items():
                candidate = bundle["candidate"]
                last_attempt = int(candidate["last_attempt_step"])
                gap = current_step - last_attempt
                absolute_age = current_step - int(
                    candidate["created_optimizer_step"]
                )
                if (
                    gap < self.min_retry_cooldown
                    or absolute_age > self.recycled_absolute_ttl
                ):
                    continue
                age_bin = self._matching_bin(gap, self.recycled_bins)
                if age_bin is not None:
                    rows.append(
                        ("recycled", age_bin, candidate_id, bundle, gap)
                    )
        return rows

    def pop_mature(self, *, current_step: int) -> dict[str, Any] | None:
        self.prune(current_step=int(current_step))
        rows = self._eligible_rows(current_step=int(current_step))
        if not rows:
            return None

        scored = []
        for pool, age_bin, candidate_id, bundle, maturity in rows:
            metrics = self._metrics(self._posterior[pool][age_bin])
            # At an unobserved tie, prefer the old-log-supported fresh age
            # 3--5 range, then fresh over recycled, then uniform RNG.
            cold_start_priority = int(
                pool == "fresh" and 3 <= int(maturity) <= 5
            )
            scored.append(
                (
                    metrics["B"],
                    -abs(metrics["R"] - 0.5),
                    metrics["A"],
                    cold_start_priority,
                    int(pool == "fresh"),
                    self.rng.random(),
                    pool,
                    age_bin,
                    candidate_id,
                    bundle,
                )
            )
        scored.sort(reverse=True, key=lambda row: row[:6])
        _, _, _, _, _, _, pool, age_bin, candidate_id, bundle = scored[0]
        source = self._fresh if pool == "fresh" else self._recycled
        source.pop(candidate_id)
        output = dict(bundle)
        output["candidate"] = dict(output["candidate"])
        output["candidate"]["scheduled_pool"] = pool
        output["candidate"]["scheduled_age_bin"] = age_bin
        output["candidate"]["scheduled_optimizer_step"] = int(current_step)
        self.used += 1
        return output

    def record_result(
        self,
        bundle: Mapping[str, Any],
        *,
        current_step: int,
        success_count: int,
    ) -> None:
        success_count = int(success_count)
        if not 0 <= success_count <= 4:
            raise ValueError("AMR group success count must be in [0, 4]")
        stored = dict(bundle)
        stored["candidate"] = dict(stored["candidate"])
        candidate = stored["candidate"]
        pool = str(candidate.pop("scheduled_pool"))
        age_bin = str(candidate.pop("scheduled_age_bin"))
        candidate.pop("scheduled_optimizer_step", None)
        self._posterior[pool][age_bin][success_count] += 1.0
        self._recent_pool_uses.append(pool)
        candidate["attempt_count"] = int(candidate["attempt_count"]) + 1
        candidate["last_attempt_step"] = int(current_step)
        if success_count > 0:
            self.consumed += 1
            return
        if int(candidate["attempt_count"]) >= self.max_attempts:
            self.consumed += 1
            return
        candidate["pool_type"] = "recycled"
        candidate_id = str(candidate["candidate_id"])
        self._recycled[candidate_id] = stored
        self.recycled += 1
        self._enforce_capacity()

    def maybe_decay(self, *, current_step: int) -> bool:
        current_step = int(current_step)
        if (
            self.posterior_decay_period <= 0
            or current_step <= 0
            or current_step % self.posterior_decay_period
            or current_step == self.last_decay_step
        ):
            return False
        for pools in self._posterior.values():
            for age_bin, alpha in pools.items():
                pools[age_bin] = [
                    1.0 + self.posterior_decay * (value - 1.0)
                    for value in alpha
                ]
        self.last_decay_step = current_step
        return True

    def stats(self, *, current_step: int | None = None) -> dict[str, Any]:
        if current_step is not None:
            self.prune(current_step=int(current_step))
        return {
            "fresh_size": len(self._fresh),
            "recycled_size": len(self._recycled),
            "added": self.added,
            "used": self.used,
            "consumed": self.consumed,
            "recycled": self.recycled,
            "expired": self.expired,
            "capacity_evicted": self.capacity_evicted,
            "recent_pool_uses": list(self._recent_pool_uses),
            "posterior": {
                pool: {
                    age_bin: {
                        **self._metrics(alpha),
                        "alpha": list(alpha),
                    }
                    for age_bin, alpha in bins.items()
                }
                for pool, bins in self._posterior.items()
            },
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "capacity": self.capacity,
            "seed": self.seed,
            "rng_state": self.rng.getstate(),
            "fresh_age_min": self.fresh_age_min,
            "fresh_age_max": self.fresh_age_max,
            "min_retry_cooldown": self.min_retry_cooldown,
            "recycled_absolute_ttl": self.recycled_absolute_ttl,
            "max_attempts": self.max_attempts,
            "recycled_fraction_max": self.recycled_fraction_max,
            "posterior_decay": self.posterior_decay,
            "posterior_decay_period": self.posterior_decay_period,
            "fresh": self._fresh,
            "recycled_entries": self._recycled,
            "seen_ids": self._seen_ids,
            "posterior": self._posterior,
            "recent_pool_uses": list(self._recent_pool_uses),
            "last_decay_step": self.last_decay_step,
            "counters": {
                "added": self.added,
                "used": self.used,
                "consumed": self.consumed,
                "recycled": self.recycled,
                "expired": self.expired,
                "capacity_evicted": self.capacity_evicted,
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema_version") != self.schema_version:
            raise RuntimeError(
                f"unsupported AMR state: {state.get('schema_version')}"
            )
        frozen_fields = (
            "capacity",
            "seed",
            "fresh_age_min",
            "fresh_age_max",
            "min_retry_cooldown",
            "recycled_absolute_ttl",
            "max_attempts",
            "recycled_fraction_max",
            "posterior_decay",
            "posterior_decay_period",
        )
        for field in frozen_fields:
            if state[field] != getattr(self, field):
                raise RuntimeError(
                    f"AMR state/config mismatch for {field}: "
                    f"{state[field]} != {getattr(self, field)}"
                )
        self.rng.setstate(state["rng_state"])
        self._fresh = OrderedDict(state["fresh"])
        self._recycled = OrderedDict(state["recycled_entries"])
        self._seen_ids = set(state["seen_ids"])
        self._posterior = state["posterior"]
        self._recent_pool_uses = deque(
            state["recent_pool_uses"], maxlen=20
        )
        self.last_decay_step = int(state["last_decay_step"])
        for key, value in state["counters"].items():
            setattr(self, key, int(value))
