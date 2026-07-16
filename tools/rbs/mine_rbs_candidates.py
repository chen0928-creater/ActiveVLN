#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.rbs.common import recoverable_candidate_from_info


def _input_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            files.extend(sorted(path.glob("**/rollout.jsonl")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return sorted(set(files))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mine turn-aligned RBS prefixes from ActiveVLN rollout logs."
    )
    parser.add_argument("--rollouts", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-progress-m", type=float, default=1.0)
    parser.add_argument("--min-regression-m", type=float, default=0.5)
    parser.add_argument("--min-steps-after-best", type=int, default=3)
    parser.add_argument("--success-distance", type=float, default=3.0)
    parser.add_argument("--max-best-distance", type=float, default=6.0)
    parser.add_argument(
        "--max-source-step",
        type=int,
        default=None,
        help="Ignore rollout records after this optimizer step.",
    )
    args = parser.parse_args()

    if args.max_source_step is not None and args.max_source_step <= 0:
        raise ValueError("max-source-step must be positive")

    candidates: dict[str, dict] = {}
    rollouts_seen = 0
    failures_seen = 0
    for path in _input_files(args.rollouts):
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                source_step = int(record.get("step", 0))
                if (
                    args.max_source_step is not None
                    and source_step > args.max_source_step
                ):
                    continue
                for rollout_index, info in enumerate(record.get("info", [])):
                    rollouts_seen += 1
                    failures_seen += int(not bool(info.get("task_success", False)))
                    candidate = recoverable_candidate_from_info(
                        info,
                        source_step=source_step,
                        source_rollout_index=rollout_index,
                        min_progress_m=args.min_progress_m,
                        min_regression_m=args.min_regression_m,
                        min_steps_after_best=args.min_steps_after_best,
                        success_distance=args.success_distance,
                        max_best_distance=args.max_best_distance,
                    )
                    if candidate is not None:
                        candidates[candidate["candidate_id"]] = candidate

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        candidates.values(),
        key=lambda row: (
            row["split"],
            row["episode_id"],
            row["source_training_step"],
            row["candidate_id"],
        ),
    )
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in ordered)
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "rollouts_seen": rollouts_seen,
                "failures_seen": failures_seen,
                "candidates": len(ordered),
                "max_source_step": args.max_source_step,
                "recoverable_failure_yield": (
                    len(ordered) / failures_seen if failures_seen else 0.0
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
