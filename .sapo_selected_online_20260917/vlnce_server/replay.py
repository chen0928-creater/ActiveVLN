"""Replay helpers shared by the VLN-CE server and the training client.

RBS prefixes are policy history, not expert demonstrations.  They must recreate
both the simulator trajectory and the exact turn structure seen by the policy.
This module intentionally has no Habitat or VeRL dependency so its validation
logic can be exercised by CPU-only tests.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np


SIGNATURE_FLOAT_FIELDS = (
    "position",
    "rotation",
    "distance_to_goal",
    "path_length",
    "ndtw",
)


def chunk_history_actions(
    history_actions: Sequence[str],
    max_actions_per_step: int,
) -> list[list[str]]:
    if int(max_actions_per_step) <= 0:
        raise ValueError("max_actions_per_step must be positive")
    actions = [str(action) for action in history_actions]
    return [
        actions[start : start + int(max_actions_per_step)]
        for start in range(0, len(actions), int(max_actions_per_step))
    ]


def resolve_replay_turns(
    *,
    history_actions: Sequence[str],
    history_action_groups: Sequence[Sequence[str]] | None,
    history_responses: Sequence[str] | None,
    max_actions_per_step: int,
    action_sep: str,
) -> tuple[list[list[str]], list[str]]:
    """Return exact replay action groups and assistant responses.

    Legacy/expert prefixes only provide a flat action list and are grouped in
    the same way as the original ActiveVLN implementation.  RBS prefixes must
    provide both fields so policy turn boundaries and response text are not
    silently reconstructed differently.
    """

    flat_actions = [str(action) for action in history_actions]
    if history_action_groups:
        groups = [[str(action) for action in group] for group in history_action_groups]
        if any(not group for group in groups):
            raise ValueError("history_action_groups must not contain empty groups")
        if any(len(group) > int(max_actions_per_step) for group in groups):
            raise ValueError(
                "history_action_groups contains a turn larger than "
                f"max_actions_per_step={max_actions_per_step}"
            )
        flattened = [action for group in groups for action in group]
        if flattened != flat_actions:
            raise ValueError(
                "history_action_groups must flatten exactly to history_actions"
            )
    else:
        groups = chunk_history_actions(flat_actions, max_actions_per_step)

    if history_responses:
        responses = [str(response) for response in history_responses]
        if len(responses) != len(groups):
            raise ValueError(
                "history_responses and history_action_groups must have the same "
                f"number of turns: {len(responses)} != {len(groups)}"
            )
    else:
        responses = [str(action_sep).join(group) for group in groups]
    return groups, responses


def image_sha256(image: Any) -> str:
    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"expected an HWC image, got shape={array.shape}")
    if array.shape[-1] == 4:
        array = array[:, :, :3]
    array = np.ascontiguousarray(array.astype(np.uint8, copy=False))
    header = json.dumps(
        {"dtype": str(array.dtype), "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(header + b"\0" + array.tobytes()).hexdigest()


def model_observation_sha256(observation: Mapping[str, Any]) -> str:
    """Hash the exact user-side text and image presented at one VLN turn."""

    images = observation.get("multi_modal_data", {}).get("<image>", [])
    if len(images) != 1:
        raise ValueError(
            "a replay observation must contain exactly one <image>; "
            f"got {len(images)}"
        )
    payload = {
        "obs_str": str(observation.get("obs_str", "")),
        "image_sha256": image_sha256(images[0]),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def attach_model_observation(
    signature: Mapping[str, Any], observation: Mapping[str, Any]
) -> dict[str, Any]:
    output = dict(signature)
    output["model_observation_sha256"] = model_observation_sha256(observation)
    return output


def _finite_float(value: Any, field: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite replay signature field {field}: {value}")
    return value


def make_physical_state_signature(
    *,
    position: Sequence[float],
    rotation: Sequence[float],
    metrics: Mapping[str, Any],
    rgb: Any,
) -> dict[str, Any]:
    signature = {
        "position": [_finite_float(value, "position") for value in position],
        "rotation": [_finite_float(value, "rotation") for value in rotation],
        "distance_to_goal": _finite_float(
            metrics["distance_to_goal"], "distance_to_goal"
        ),
        "path_length": _finite_float(metrics["path_length"], "path_length"),
        "ndtw": _finite_float(metrics["ndtw"], "ndtw"),
        "rgb_sha256": image_sha256(rgb),
    }
    canonical = {
        key: (
            [round(float(value), 6) for value in signature[key]]
            if isinstance(signature[key], list)
            else round(float(signature[key]), 6)
        )
        for key in SIGNATURE_FLOAT_FIELDS
    }
    canonical["rgb_sha256"] = signature["rgb_sha256"]
    signature["state_key"] = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return signature


def assert_physical_signatures_match(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    atol: float = 1.0e-4,
    label: str = "replay state",
) -> None:
    if not expected:
        raise ValueError(f"{label}: expected signature is empty")
    if not actual:
        raise ValueError(f"{label}: actual signature is empty")
    for field in SIGNATURE_FLOAT_FIELDS:
        if field not in expected or field not in actual:
            raise ValueError(f"{label}: missing signature field {field!r}")
        lhs = np.asarray(expected[field], dtype=np.float64)
        rhs = np.asarray(actual[field], dtype=np.float64)
        if lhs.shape != rhs.shape or not np.allclose(lhs, rhs, atol=atol, rtol=0.0):
            raise RuntimeError(
                f"{label}: physical mismatch for {field}: expected={lhs.tolist()} "
                f"actual={rhs.tolist()} atol={atol}"
            )
    if str(expected.get("rgb_sha256", "")) != str(actual.get("rgb_sha256", "")):
        raise RuntimeError(
            f"{label}: rendered RGB mismatch: expected={expected.get('rgb_sha256')} "
            f"actual={actual.get('rgb_sha256')}"
        )
    expected_key = str(expected.get("state_key", ""))
    actual_key = str(actual.get("state_key", ""))
    if not expected_key or not actual_key:
        raise ValueError(f"{label}: missing canonical state_key")
    if expected_key != actual_key:
        raise RuntimeError(
            f"{label}: canonical state mismatch: "
            f"expected={expected_key} actual={actual_key}"
        )


def assert_replay_traces_match(
    expected_trace: Sequence[Mapping[str, Any]],
    actual_trace: Sequence[Mapping[str, Any]],
    *,
    atol: float = 1.0e-4,
) -> None:
    if len(expected_trace) != len(actual_trace):
        raise RuntimeError(
            "replay trace length mismatch: "
            f"expected={len(expected_trace)} actual={len(actual_trace)}"
        )
    for index, (expected, actual) in enumerate(zip(expected_trace, actual_trace)):
        assert_physical_signatures_match(
            expected,
            actual,
            atol=atol,
            label=f"replay trace[{index}]",
        )
        expected_context = str(expected.get("model_observation_sha256", ""))
        actual_context = str(actual.get("model_observation_sha256", ""))
        if not expected_context or not actual_context:
            raise ValueError(
                f"replay trace[{index}] is missing model_observation_sha256"
            )
        if expected_context != actual_context:
            raise RuntimeError(
                f"replay trace[{index}] model context mismatch: "
                f"expected={expected_context} actual={actual_context}"
            )


def validate_replay_model_context(
    *,
    observations: Sequence[Mapping[str, Any]],
    history_actions: Sequence[str],
    history_action_groups: Sequence[Sequence[str]] | None,
    history_responses: Sequence[str] | None,
    replay_trace: Sequence[Mapping[str, Any]],
    max_actions_per_step: int,
    action_sep: str,
) -> None:
    """Verify that the serialized model history is the validated replay trace."""

    groups, responses = resolve_replay_turns(
        history_actions=history_actions,
        history_action_groups=history_action_groups,
        history_responses=history_responses,
        max_actions_per_step=max_actions_per_step,
        action_sep=action_sep,
    )
    if len(observations) != len(groups) + 1:
        raise RuntimeError(
            "replay observation count mismatch: "
            f"observations={len(observations)} turns={len(groups)}"
        )
    if len(replay_trace) != len(observations):
        raise RuntimeError(
            "replay trace must contain the initial state and every post-turn state: "
            f"trace={len(replay_trace)} observations={len(observations)}"
        )
    for turn, (observation, expected_response) in enumerate(
        zip(observations[1:], responses), start=1
    ):
        actual_response = str(observation.get("response", ""))
        if actual_response != expected_response:
            raise RuntimeError(
                f"replay assistant response mismatch at turn {turn}: "
                f"expected={expected_response!r} actual={actual_response!r}"
            )
    for index, (observation, signature) in enumerate(zip(observations, replay_trace)):
        images = observation.get("multi_modal_data", {}).get("<image>", [])
        if len(images) != 1:
            raise RuntimeError(
                f"replay observation {index} must contain exactly one image; got {len(images)}"
            )
        actual_hash = image_sha256(images[0])
        expected_hash = str(signature.get("rgb_sha256", ""))
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"replay context image mismatch at observation {index}: "
                f"expected={expected_hash} actual={actual_hash}"
            )
        actual_context_hash = model_observation_sha256(observation)
        expected_context_hash = str(
            signature.get("model_observation_sha256", "")
        )
        if not expected_context_hash:
            raise RuntimeError(
                f"replay trace {index} is missing model_observation_sha256"
            )
        if actual_context_hash != expected_context_hash:
            raise RuntimeError(
                f"replay observation context mismatch at {index}: "
                f"expected={expected_context_hash} actual={actual_context_hash}"
            )
