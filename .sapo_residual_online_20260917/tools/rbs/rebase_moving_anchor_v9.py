from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any, Mapping

import torch


V14_SIGNAL = (
    "task_success_positive_task_advantage_energy_per_simulator_action_and_"
    "sampled_token"
)
V9_SIGNAL = (
    "successful_positive_advantage_squared_per_simulator_action_and_"
    "sampled_token"
)


def _v9_config(saved: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact Moving-Anchor configuration fingerprint used by V9."""

    required_equal = {
        "history_steps": 50,
        "min_groups": 8,
        "min_mixed_groups": 2,
        "bootstrap_samples": 1000,
        "ci_lower": 0.10,
        "ci_upper": 0.90,
        "promotion_windows": 2,
        "rollback_windows": 3,
        "cooldown_steps": 10,
        "hard_slot_r_high": 0.50,
        "hard_slot_r_low": 0.45,
        "hard_slot_tail_margin": 0.03,
        "hard_slot_windows": 2,
        "group_weights": [0.0, 1.0, 1.0, 0.5, 0.0],
        "layout": "7_uniform+1_persistent_main_or_6_uniform+main+probe",
        "initial_frontier_bin": 1,
        "main_never_disabled": True,
        "adjacent_moves_only": True,
        "transition_rows": "reference_only",
        "probe_ratio": 0.75,
        "probe_probability": 0.70,
        "min_frontier_slots": 1,
        "max_frontier_slots": 2,
    }
    for key, expected in required_equal.items():
        actual = saved.get(key)
        if actual != expected:
            raise RuntimeError(
                "V14-to-V9 fork source changed outside the intended algorithm "
                f"switch: progressive_config[{key!r}]={actual!r}, "
                f"expected {expected!r}"
            )
    if saved.get("signal") != V14_SIGNAL:
        raise RuntimeError(
            f"expected V14 task-primary signal {V14_SIGNAL!r}, got "
            f"{saved.get('signal')!r}"
        )
    if saved.get("moving_task_primary_signal") is not True:
        raise RuntimeError("source is not a task-primary V14 frontier state")

    target = dict(required_equal)
    target.update(
        {
            "signal": V9_SIGNAL,
            "transition_rule": "current_mature_and_next_learnable",
        }
    )
    ordered_keys = (
        "history_steps",
        "min_groups",
        "min_mixed_groups",
        "bootstrap_samples",
        "ci_lower",
        "ci_upper",
        "promotion_windows",
        "rollback_windows",
        "cooldown_steps",
        "hard_slot_r_high",
        "hard_slot_r_low",
        "hard_slot_tail_margin",
        "hard_slot_windows",
        "group_weights",
        "signal",
        "layout",
        "initial_frontier_bin",
        "main_never_disabled",
        "adjacent_moves_only",
        "transition_rows",
        "transition_rule",
        "probe_ratio",
        "probe_probability",
        "min_frontier_slots",
        "max_frontier_slots",
    )
    return {key: target[key] for key in ordered_keys}


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rebase(source: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    state = torch.load(source, map_location="cpu", weights_only=False)
    if state.get("schema_version") != "activevln.length_frontier.moving_anchor_v6_1":
        raise RuntimeError(
            f"unexpected source schema: {state.get('schema_version')!r}"
        )
    if state.get("sampling_mode") != "moving_anchor_v6":
        raise RuntimeError(
            f"unexpected source sampling mode: {state.get('sampling_mode')!r}"
        )
    if int(state.get("last_control_step", -1)) != 200:
        raise RuntimeError(
            "this explicit fork is only defined for the protected step200 "
            f"state, got last_control_step={state.get('last_control_step')!r}"
        )
    history = state.get("progressive_history")
    if not isinstance(history, list) or len(history) != 400:
        raise RuntimeError(
            "step200 must contain the complete 50-step/8-group frontier "
            f"window, got {type(history).__name__} len={len(history or [])}"
        )
    required_history = {
        "step",
        "episode_id",
        "frontier_role",
        "length_bin",
        "success_count",
        "e_expand_numerator",
        "sampled_tokens",
        "simulator_actions",
    }
    for index, observation in enumerate(history):
        missing = required_history - set(observation)
        if missing:
            raise RuntimeError(
                f"frontier history row {index} cannot drive V9: "
                f"missing={sorted(missing)}"
            )

    output = copy.deepcopy(state)
    output["progressive_config"] = _v9_config(state["progressive_config"])

    # A V14 report was computed with task-primary energy and must never be
    # interpreted as a V9 decision.  ``frontier_level=None`` is the existing,
    # guarded load-state contract that asks Moving Anchor to recompute its
    # B1-based Main/Probe decision from the preserved 50-step history.
    output["frontier_level"] = None
    output["progressive_last_report"] = None
    output["promotion_counter"] = 0
    output["promotion_probe_bin"] = None
    output["rollback_counter"] = 0
    output["hard_slot_promotion_counter"] = 0
    output["hard_slot_rollback_counter"] = 0
    output["cooldown_until"] = -1

    # These are post-V9 control states. They were inactive in the protected
    # source, but reset them explicitly so a future launcher cannot inherit a
    # V14 decision merely by toggling a flag after this fork.
    output["pending_retention_request"] = None
    output["consolidation_signal_state"] = {
        "learned_regression_probability": 0.0,
        "comparable_checks": 0,
        "effective_window": 0,
        "recent_regression_mass": 0.0,
    }
    output["adaptive_structural_phase_state"] = {
        "phase": "acquire",
        "readiness_streak": 0,
        "rollback_streak": 0,
        "last_evaluated_observation_step": 0,
        "last_transition_step": 0,
        "cooldown_until": -1,
        "last_report": None,
        "history": [],
    }
    output["adaptive_structural_energy_state"] = {
        "phase": "acquire",
        "decline_streak": 0,
        "recovery_streak": 0,
        "last_evaluated_observation_step": 0,
        "last_transition_step": 0,
        "cooldown_until": -1,
        "task_efficiency_anchor": None,
        "last_report": None,
        "history": [],
    }

    manifest = {
        "schema": "activevln.explicit_algorithm_fork.v1",
        "source": str(source.resolve()),
        "source_sha256": _sha256(source),
        "source_last_control_step": 200,
        "preserved": [
            "dataset fingerprint",
            "episode queues and cursors",
            "queue/reference/probe/frontier/AMR/progressive RNG states",
            "50-step progressive observation history",
            "posterior and visit counts",
        ],
        "rebased": [
            "task-primary V14 frontier fingerprint -> exact V9 fingerprint",
            "V9 Main/Probe report recomputed at load from preserved history",
            "post-V9 inactive lifecycle/retention controller state reset",
        ],
        "target_progressive_config": output["progressive_config"],
    }
    output["explicit_fork_migration"] = manifest
    return output, manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create an auditable Moving-Anchor V9 controller-state fork from "
            "the protected V14 step200 checkpoint without editing the source."
        )
    )
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--manifest", required=True, type=pathlib.Path)
    args = parser.parse_args()

    source = args.source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    allowed = pathlib.Path("/userdata/chenkq").resolve()
    for path in (source, args.output.resolve(), args.manifest.resolve()):
        if allowed != path and allowed not in path.parents:
            raise RuntimeError(f"unsafe fork path outside {allowed}: {path}")

    state, manifest = rebase(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=args.output.parent,
        prefix=f".{args.output.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        state_tmp = pathlib.Path(handle.name)
    try:
        torch.save(state, state_tmp)
        os.replace(state_tmp, args.output)
    finally:
        state_tmp.unlink(missing_ok=True)

    manifest_tmp = args.manifest.with_name(f".{args.manifest.name}.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(manifest_tmp, args.manifest)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
