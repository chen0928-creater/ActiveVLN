from __future__ import annotations

import argparse
import json
import os
import pathlib
import uuid
from collections import OrderedDict

import torch


LEGACY_SCHEMA = "activevln.length_frontier.v1"
LOCAL_SCHEMA = "activevln.length_frontier.v2"


def _initial_groups(row: dict) -> list[tuple[int, int, str]]:
    infos = list(row.get("info", []))
    if len(infos) != 32:
        raise RuntimeError(
            f"step {row.get('step')} must contain 32 rollout infos, got {len(infos)}"
        )
    grouped: OrderedDict[int, list[dict]] = OrderedDict()
    for info in infos:
        episode_id = int(info["initial_normal_episode_id"])
        grouped.setdefault(episode_id, []).append(info)
    if len(grouped) != 8 or any(len(values) != 4 for values in grouped.values()):
        raise RuntimeError(
            "initial groups must contain eight unique episodes with four "
            f"branches each at step={row.get('step')}: "
            f"{[(episode_id, len(values)) for episode_id, values in grouped.items()]}"
        )

    groups: list[tuple[int, int, str]] = []
    for episode_id, branch_rows in grouped.items():
        values = {
            (
                int(info["initial_normal_length_bin"]),
                int(info["initial_normal_group_success_count"]),
                str(info["initial_normal_frontier_role"]),
            )
            for info in branch_rows
        }
        if len(values) != 1:
            raise RuntimeError(
                "initial normal metadata differs across branches at "
                f"step={row.get('step')}, episode={episode_id}: {values}"
            )
        length_bin, success_count, role = values.pop()
        if not 0 <= length_bin <= 4 or not 0 <= success_count <= 4:
            raise RuntimeError(
                f"invalid initial outcome: bin={length_bin}, K={success_count}"
            )
        groups.append((length_bin, success_count, role))
    return groups


def migrate(
    *,
    source_state: pathlib.Path,
    rollout_jsonl: pathlib.Path,
    output_state: pathlib.Path,
    history_start: int,
    history_end: int,
    window_start: int,
) -> dict:
    state = torch.load(source_state, map_location="cpu", weights_only=False)
    if state.get("schema_version") != LEGACY_SCHEMA:
        raise RuntimeError(
            f"expected {LEGACY_SCHEMA}, got {state.get('schema_version')}"
        )

    rows: dict[int, list[tuple[int, int, str]]] = {}
    with rollout_jsonl.open() as handle:
        for line in handle:
            row = json.loads(line)
            step = int(row.get("step", -1))
            if history_start <= step <= history_end:
                if step in rows:
                    raise RuntimeError(f"duplicate rollout row for step {step}")
                rows[step] = _initial_groups(row)
    expected_steps = set(range(history_start, history_end + 1))
    if set(rows) != expected_steps:
        missing = sorted(expected_steps - set(rows))
        extra = sorted(set(rows) - expected_steps)
        raise RuntimeError(
            f"incomplete migration history: missing={missing}, extra={extra}"
        )

    alpha = [[1.0] * 5 for _ in range(5)]
    frontier_visits = [0] * 5
    for step in sorted(rows):
        for length_bin, success_count, role in rows[step]:
            alpha[length_bin][success_count] += 1.0
            if role == "frontier":
                frontier_visits[length_bin] += 1

    state["schema_version"] = LOCAL_SCHEMA
    state["sampling_mode"] = "local_v2"
    state["alpha"] = alpha
    state["frontier_slots"] = 2
    state["frontier_visit_counts"] = frontier_visits
    state["window_steps"] = [
        {
            "step": step,
            "groups": [
                [length_bin, success_count]
                for length_bin, success_count, _ in rows[step]
            ],
        }
        for step in range(window_start, history_end + 1)
    ]
    state["a_ref"] = None
    state["drift_windows"] = 0
    state["healthy_windows"] = 0
    state["last_control_step"] = history_end
    state["migration"] = {
        "source_schema": LEGACY_SCHEMA,
        "history_start": history_start,
        "history_end": history_end,
        "window_start": window_start,
        "rollout_jsonl": str(rollout_jsonl),
        "preserved_fields": [
            "rng_state",
            "bin_visit_counts",
            "bin_cycles",
            "bin_queues",
            "last_sample",
            "control_history",
        ],
    }

    output_state.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_state.with_name(
        f".{output_state.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )
    torch.save(state, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, output_state)
    return {
        "output": str(output_state),
        "alpha": alpha,
        "frontier_visit_counts": frontier_visits,
        "window_steps": len(state["window_steps"]),
        "queue_lengths": [len(queue) for queue in state["bin_queues"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate a protected global-v1 Length Frontier state to local-v2."
    )
    parser.add_argument("--source-state", required=True, type=pathlib.Path)
    parser.add_argument("--rollout-jsonl", required=True, type=pathlib.Path)
    parser.add_argument("--output-state", required=True, type=pathlib.Path)
    parser.add_argument("--history-start", type=int, default=201)
    parser.add_argument("--history-end", type=int, default=250)
    parser.add_argument("--window-start", type=int, default=231)
    args = parser.parse_args()
    if not (
        0 < args.history_start <= args.window_start <= args.history_end
        and args.history_end - args.window_start + 1 == 20
    ):
        raise ValueError("migration requires a valid 50-step history and 20-step window")
    print(
        json.dumps(
            migrate(
                source_state=args.source_state.resolve(),
                rollout_jsonl=args.rollout_jsonl.resolve(),
                output_state=args.output_state.resolve(),
                history_start=args.history_start,
                history_end=args.history_end,
                window_start=args.window_start,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
