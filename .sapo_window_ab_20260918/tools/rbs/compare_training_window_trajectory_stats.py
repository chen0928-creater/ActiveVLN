#!/usr/bin/env python3
"""CPU-only trajectory statistics for two training-step windows."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from tools.rbs.compare_step300_350_trajectory_stats import (
    branch_stats,
    load_effective_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", required=True, type=pathlib.Path)
    parser.add_argument(
        "--windows",
        nargs=4,
        type=int,
        default=[251, 300, 301, 350],
        metavar=("START1", "END1", "START2", "END2"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = load_effective_rows(args.rollout)
    start1, end1, start2, end2 = args.windows
    windows = [(start1, end1), (start2, end2)]
    summaries: dict[str, dict] = {}
    episode_sets: list[set] = []
    for start, end in windows:
        missing = [step for step in range(start, end + 1) if step not in rows]
        if missing:
            raise ValueError(f"missing logical steps in {start}-{end}: {missing[:5]}")
        infos = [
            info
            for step in range(start, end + 1)
            for info in rows[step]["info"]
        ]
        summaries[f"{start}-{end}"] = branch_stats(infos)
        episode_sets.append({info.get("episode_id") for info in infos})
    first_ids, second_ids = episode_sets
    result = {
        "rollout": str(args.rollout.resolve()),
        "windows": summaries,
        "episode_id_overlap": {
            "first_unique": len(first_ids),
            "second_unique": len(second_ids),
            "intersection": len(first_ids & second_ids),
        },
        "caveat": (
            "These are training rollout branches, not the same 500-episode "
            "validation set; window-level means are non-paired."
        ),
    }
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
