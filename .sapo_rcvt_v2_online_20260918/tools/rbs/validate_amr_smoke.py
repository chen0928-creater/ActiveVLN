#!/usr/bin/env python3
"""Validate that an AMR smoke run exercised a real four-branch attempt.

An unsuccessful AMR group is intentionally replaced by the ordinary retry
path before actor loss is computed.  In that case the final rollout rows keep
``amr_attempt`` evidence, but no longer carry the AMR ``recovery_sampling``
strategy.  Treating the latter as mandatory makes the smoke gate depend on a
random AMR success.  This validator handles both legitimate outcomes while
still requiring one coherent four-branch attempt.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def validate_amr_attempts(
    rows: list[dict[str, Any]], *, queue: str, rollout_n: int
) -> dict[str, Any]:
    attempts: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        step = int(row.get("step", -1))
        for info in row.get("info", []):
            attempt = info.get("amr_attempt")
            if not isinstance(attempt, dict):
                continue
            if attempt.get("maturation_queue") != queue:
                continue
            candidate_id = str(attempt.get("candidate_id", ""))
            if not candidate_id:
                raise RuntimeError("AMR attempt is missing candidate_id")
            attempts[(step, candidate_id)].append(info)

    if not attempts:
        raise RuntimeError(f"rollout contains no {queue!r} AMR attempt")

    validated = []
    for (step, candidate_id), infos in sorted(attempts.items()):
        if len(infos) != rollout_n:
            raise RuntimeError(
                f"AMR candidate {candidate_id} at step {step} has "
                f"{len(infos)} rows, expected {rollout_n}"
            )
        records = [info["amr_attempt"] for info in infos]
        invariant_keys = (
            "maturation_queue",
            "candidate_id",
            "source_episode_id",
            "scheduled_pool",
            "scheduled_age_bin",
            "attempt_count_before",
            "success_count",
            "prefix_replay_actions",
            "prefix_replay_turns",
            "remaining_action_budget",
            "remaining_turn_budget",
            "recycled_after_attempt",
        )
        reference = {key: records[0].get(key) for key in invariant_keys}
        for record in records[1:]:
            current = {key: record.get(key) for key in invariant_keys}
            if current != reference:
                raise RuntimeError(
                    f"AMR candidate {candidate_id} has inconsistent branch metadata"
                )

        success_count = int(reference["success_count"])
        if not 0 <= success_count <= rollout_n:
            raise RuntimeError(
                f"AMR candidate {candidate_id} has invalid K={success_count}/{rollout_n}"
            )
        if int(reference["prefix_replay_actions"]) <= 0:
            raise RuntimeError(f"AMR candidate {candidate_id} has an empty replay prefix")
        if int(reference["prefix_replay_turns"]) <= 0:
            raise RuntimeError(f"AMR candidate {candidate_id} has no replay turns")
        if int(reference["remaining_action_budget"]) <= 0:
            raise RuntimeError(f"AMR candidate {candidate_id} has no suffix action budget")
        if int(reference["remaining_turn_budget"]) <= 0:
            raise RuntimeError(f"AMR candidate {candidate_id} has no suffix turn budget")

        retained = [
            info
            for info in infos
            if (info.get("recovery_sampling") or {}).get("strategy")
            == "adaptive_maturation_4new"
        ]
        if success_count > 0:
            if len(retained) != rollout_n:
                raise RuntimeError(
                    f"successful AMR candidate {candidate_id} was not retained as "
                    "one complete actor group"
                )
            for info in retained:
                if not bool(info.get("rbs_is_sample")):
                    raise RuntimeError(
                        f"retained AMR candidate {candidate_id} lacks rbs_is_sample"
                    )
                prefix_tokens = int(info.get("replay_prefix_tokens", 0))
                policy_tokens = int(info.get("policy_loss_tokens", 0))
                if prefix_tokens <= 0 or policy_tokens <= 0:
                    raise RuntimeError(
                        f"retained AMR candidate {candidate_id} has invalid token masks"
                    )
        elif retained:
            raise RuntimeError(
                f"0/{rollout_n} AMR candidate {candidate_id} unexpectedly remained "
                "in the actor group"
            )

        validated.append(
            {
                "step": step,
                "candidate_id": candidate_id,
                "success_count": success_count,
                "retained_for_actor": bool(retained),
                "recycled_after_attempt": bool(reference["recycled_after_attempt"]),
            }
        )

    return {"queue": queue, "attempts": validated}


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise RuntimeError(f"rollout evidence is missing: {path}")
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"invalid rollout JSON at {path}:{line_number}: {exc}"
            ) from exc
    if not rows:
        raise RuntimeError(f"rollout evidence is empty: {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--queue", choices=("navigation", "completion"), required=True)
    parser.add_argument("--rollout-n", type=int, default=4)
    args = parser.parse_args()
    if args.rollout_n <= 0:
        raise ValueError("--rollout-n must be positive")
    result = validate_amr_attempts(
        _load_rows(args.rollout), queue=args.queue, rollout_n=args.rollout_n
    )
    print("AMR smoke evidence validated:", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
