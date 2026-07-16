from __future__ import annotations

import hashlib
import json
import math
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
    best_state = min(
        states,
        key=lambda state: (float(state["distance"]), int(state["action_count"])),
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
) -> dict[int, dict[str, Any]]:
    """Choose at most one online RBS state for each all-failed GRPO group.

    Every returned candidate comes from the group's just-completed normal
    rollouts.  Groups that already contain a successful trajectory are left
    untouched.  Selecting one state per group is important: all ``rollout_n``
    recovery branches must share the same physical state and causal history so
    that they form a valid GRPO comparison group.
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
        if any(bool(value) for value in task_successes[group_start:group_end]):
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
            )
            if candidate is not None:
                candidates.append(candidate)
        if candidates:
            selected[group_idx] = min(candidates, key=candidate_rank)
    return selected
