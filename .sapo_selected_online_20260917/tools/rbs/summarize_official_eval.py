from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _finite(value, *, field: str, path: Path) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{path}: non-finite {field}={value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-path", required=True)
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--episode-ids-file")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    result_path = Path(args.result_path)
    paths = sorted((result_path / "log").glob("stats_*_0.json"))
    if len(paths) != int(args.expected_episodes):
        raise RuntimeError(
            f"expected {args.expected_episodes} result files, got {len(paths)}"
        )

    rows = []
    episode_ids = set()
    for path in paths:
        row = json.loads(path.read_text())
        episode_id = str(row["id"])
        if episode_id in episode_ids:
            raise RuntimeError(f"duplicate episode ID: {episode_id}")
        episode_ids.add(episode_id)
        rows.append(
            {
                "success": int(bool(row["success"])),
                "oracle_success": int(bool(row["oracle_success"])),
                "spl": _finite(row["spl"], field="spl", path=path),
                "distance_to_goal": _finite(
                    row["distance_to_goal"],
                    field="distance_to_goal",
                    path=path,
                ),
                "path_length": _finite(
                    row["path_length"], field="path_length", path=path
                ),
            }
        )

    if args.episode_ids_file:
        expected_ids = {
            str(value)
            for value in json.loads(Path(args.episode_ids_file).read_text())
        }
        if len(expected_ids) != int(args.expected_episodes):
            raise RuntimeError(
                f"expected ID file must contain {args.expected_episodes} "
                f"unique IDs, got {len(expected_ids)}"
            )
        if episode_ids != expected_ids:
            missing = sorted(expected_ids - episode_ids)
            unexpected = sorted(episode_ids - expected_ids)
            raise RuntimeError(
                "result episode IDs differ from fixed subset: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}"
            )

    count = len(rows)
    metrics = {
        "episodes": count,
        "sr": sum(row["success"] for row in rows) / count,
        "spl": sum(row["spl"] for row in rows) / count,
        "osr": sum(row["oracle_success"] for row in rows) / count,
        "distance_to_goal": sum(
            row["distance_to_goal"] for row in rows
        )
        / count,
        "path_length": sum(row["path_length"] for row in rows) / count,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
