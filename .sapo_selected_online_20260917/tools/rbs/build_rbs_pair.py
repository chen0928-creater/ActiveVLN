#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.rbs.common import candidate_rank


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_candidates(paths: list[str]) -> list[dict]:
    output = []
    for raw_path in paths:
        with Path(raw_path).open() as handle:
            output.extend(json.loads(line) for line in handle if line.strip())
    return output


def _base_extra_info(extra_info: dict, pair_id: str) -> dict:
    output = dict(extra_info or {})
    output.update(
        {
            "rbs_pair_id": pair_id,
            "rbs_state_type": "normal",
            "rbs_history_actions": [],
            "rbs_history_action_groups_json": "[]",
            "rbs_history_responses": [],
            "rbs_expected_replay_trace_json": "[]",
            "rbs_candidate_id": "",
        }
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build paired ActiveVLN baseline/RBS parquet files."
    )
    parser.add_argument("--base-parquet", required=True)
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rbs-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fixed-step-budget", type=int, default=60)
    parser.add_argument("--fixed-turn-budget", type=int, default=20)
    parser.add_argument("--train-steps", type=int, default=350)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--rollout-n", type=int, default=4)
    parser.add_argument("--dynamic-sampling-attempts", type=int, default=1)
    parser.add_argument(
        "--schedule-rows",
        type=int,
        default=None,
        help=(
            "Build an exact training-horizon schedule instead of rewriting "
            "the full base parquet. Must equal train-steps * train-batch-size."
        ),
    )
    parser.add_argument(
        "--candidate-unit",
        choices=("episode", "state"),
        default="episode",
        help=(
            "Select at most one candidate per episode or distinct candidate "
            "states. State mode permits different prefixes from one episode."
        ),
    )
    args = parser.parse_args()

    if not 0.0 < args.rbs_fraction < 1.0:
        raise ValueError("rbs-fraction must be between zero and one")
    if args.fixed_step_budget <= 0 or args.fixed_turn_budget <= 0:
        raise ValueError("fixed budgets must be positive")
    if (
        args.train_steps <= 0
        or args.train_batch_size <= 0
        or args.rollout_n <= 0
        or args.dynamic_sampling_attempts <= 0
    ):
        raise ValueError("paired training and sampling counts must be positive")
    if args.schedule_rows is not None:
        expected_schedule_rows = args.train_steps * args.train_batch_size
        if args.schedule_rows != expected_schedule_rows:
            raise ValueError(
                "schedule-rows must equal train-steps * train-batch-size: "
                f"{args.schedule_rows} != {expected_schedule_rows}"
            )

    base_path = Path(args.base_parquet).resolve()
    rows = pq.read_table(base_path).to_pylist()
    if not rows:
        raise ValueError("base parquet is empty")
    episode_to_rows: dict[tuple[str, str, int], list[int]] = {}
    for index, row in enumerate(rows):
        extra_info = row.get("extra_info") or {}
        if not all(
            key in extra_info for key in ("episode_id", "gt_actions", "split")
        ):
            raise ValueError(
                "base parquet rows must contain extra_info.episode_id, "
                "extra_info.split, and gt_actions"
            )
        source_episode = (
            str(row.get("data_source", "r2r")),
            str(extra_info["split"]),
            int(extra_info["episode_id"]),
        )
        episode_to_rows.setdefault(source_episode, []).append(index)

    best_by_episode: dict[tuple[str, str, int], dict] = {}
    candidates_by_id: dict[str, dict] = {}
    for candidate in _load_candidates(args.candidates):
        if candidate.get("schema_version") != "activevln.rbs.v1":
            raise ValueError("unsupported RBS candidate schema")
        source_episode = (
            str(candidate.get("data_source", "r2r")),
            str(candidate.get("split", "")),
            int(candidate["episode_id"]),
        )
        if source_episode not in episode_to_rows:
            continue
        candidate_id = str(candidate.get("candidate_id", ""))
        if not candidate_id:
            raise ValueError("RBS candidate is missing candidate_id")
        candidates_by_id[candidate_id] = candidate
        old = best_by_episode.get(source_episode)
        if old is None or candidate_rank(candidate) < candidate_rank(old):
            best_by_episode[source_episode] = candidate

    output_row_count = args.schedule_rows or len(rows)
    if output_row_count > len(rows) and args.candidate_unit == "episode":
        raise RuntimeError(
            "episode candidate mode cannot build a schedule longer than the "
            "base parquet without repeating normal rows"
        )
    target_count = int(round(output_row_count * args.rbs_fraction))
    candidate_pool = (
        list(candidates_by_id.values())
        if args.candidate_unit == "state"
        else list(best_by_episode.values())
    )
    if len(candidate_pool) < target_count:
        raise RuntimeError(
            f"need {target_count} unique recoverable {args.candidate_unit}s for "
            f"rbs_fraction={args.rbs_fraction}, found {len(candidate_pool)}"
        )
    candidate_pool.sort(
        key=lambda candidate: (
            str(candidate.get("data_source", "r2r")),
            str(candidate.get("split", "")),
            int(candidate["episode_id"]),
            str(candidate["candidate_id"]),
        )
    )
    random.Random(args.seed).shuffle(candidate_pool)
    selected_candidates = candidate_pool[:target_count]

    rbs_per_full_batch_float = args.train_batch_size * args.rbs_fraction
    rbs_per_full_batch = int(round(rbs_per_full_batch_float))
    if abs(rbs_per_full_batch_float - rbs_per_full_batch) > 1.0e-9:
        raise ValueError(
            "rbs-fraction * train-batch-size must be an integer so every "
            "complete batch has the same RBS composition"
        )
    recovery_specs = []
    for candidate in selected_candidates:
        source_episode = (
            str(candidate.get("data_source", "r2r")),
            str(candidate["split"]),
            int(candidate["episode_id"]),
        )
        recovery_specs.append((episode_to_rows[source_episode][0], candidate))

    selected_original_indices = {index for index, _ in recovery_specs}
    normal_indices = [
        index
        for index in range(len(rows))
        if index not in selected_original_indices
    ]
    normal_needed = output_row_count - target_count
    if len(normal_indices) < normal_needed:
        raise RuntimeError(
            f"need {normal_needed} distinct normal rows, found {len(normal_indices)}"
        )
    normal_indices = normal_indices[:normal_needed]
    batch_sizes = [
        min(args.train_batch_size, output_row_count - start)
        for start in range(0, output_row_count, args.train_batch_size)
    ]
    batch_rbs_counts = []
    remaining_rbs = target_count
    for batch_size in batch_sizes:
        batch_rbs = (
            rbs_per_full_batch
            if batch_size == args.train_batch_size
            else remaining_rbs
        )
        if not 0 <= batch_rbs <= batch_size:
            raise RuntimeError(
                f"cannot place {remaining_rbs} remaining RBS rows in a "
                f"partial batch of size {batch_size}"
            )
        batch_rbs_counts.append(batch_rbs)
        remaining_rbs -= batch_rbs
    if remaining_rbs != 0 or sum(batch_rbs_counts) != target_count:
        raise RuntimeError("failed to allocate the requested RBS fraction by batch")

    row_specs: list[tuple[int, dict | None]] = []
    selected_cursor = 0
    normal_cursor = 0
    for batch_size, batch_rbs in zip(batch_sizes, batch_rbs_counts):
        row_specs.extend(
            recovery_specs[selected_cursor:selected_cursor + batch_rbs]
        )
        selected_cursor += batch_rbs
        normal_count = batch_size - batch_rbs
        row_specs.extend(
            (index, None)
            for index in normal_indices[normal_cursor:normal_cursor + normal_count]
        )
        normal_cursor += normal_count
    if len(row_specs) != output_row_count:
        raise RuntimeError("paired batch construction produced the wrong row count")
    if args.schedule_rows is None:
        ordered_original_indices = [index for index, _ in row_specs]
        if sorted(ordered_original_indices) != list(range(len(rows))):
            raise RuntimeError(
                "paired batch construction did not preserve every base row"
            )
    source_rows = rows
    # Copy each scheduled occurrence independently.  ``deepcopy(rows)`` below
    # preserves aliasing, so copying only after this list is built would let
    # two states from the same episode overwrite one another's RBS metadata.
    rows = [deepcopy(source_rows[index]) for index, _ in row_specs]

    baseline_rows = deepcopy(rows)
    rbs_rows = deepcopy(rows)
    selected_rows: dict[str, dict] = {}
    for index, (baseline_row, rbs_row) in enumerate(
        zip(baseline_rows, rbs_rows)
    ):
        pair_id = f"row-{index:08d}"
        baseline_info = _base_extra_info(baseline_row.get("extra_info"), pair_id)
        rbs_info = _base_extra_info(rbs_row.get("extra_info"), pair_id)
        original_row_index, candidate = row_specs[index]
        if candidate is not None:
            rbs_info.update(
                {
                    "rbs_state_type": "recoverable_best",
                    "rbs_history_actions": candidate["history_actions"],
                    "rbs_history_action_groups_json": json.dumps(
                        candidate["history_action_groups"], separators=(",", ":")
                    ),
                    "rbs_history_responses": candidate["history_responses"],
                    "rbs_expected_replay_trace_json": json.dumps(
                        candidate["expected_replay_trace"], separators=(",", ":")
                    ),
                    "rbs_candidate_id": candidate["candidate_id"],
                }
            )
            selected_rows[pair_id] = {
                "row_index": index,
                "original_row_index": original_row_index,
                "pair_id": pair_id,
                "candidate_id": candidate["candidate_id"],
                "episode_id": int(candidate["episode_id"]),
            }
        baseline_row["extra_info"] = baseline_info
        rbs_row["extra_info"] = rbs_info

    if len(selected_rows) != target_count:
        raise RuntimeError(
            f"selected {len(selected_rows)} RBS rows but expected {target_count}"
        )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = out_dir / "baseline_paired.parquet"
    rbs_path = out_dir / "rbs_paired.parquet"
    pq.write_table(pa.Table.from_pylist(baseline_rows), baseline_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(rbs_rows), rbs_path, compression="zstd")

    manifest = {
        "schema_version": "activevln.rbs_pair.v1",
        "base_parquet": str(base_path),
        "base_sha256": _sha256(base_path),
        "baseline_parquet": str(baseline_path),
        "baseline_sha256": _sha256(baseline_path),
        "rbs_parquet": str(rbs_path),
        "rbs_sha256": _sha256(rbs_path),
        "rows": len(rows),
        "base_rows": len(source_rows),
        "schedule_rows": args.schedule_rows,
        "rbs_rows": target_count,
        "rbs_fraction": target_count / len(rows),
        "train_batch_size": args.train_batch_size,
        "rbs_per_full_batch": rbs_per_full_batch,
        "candidate_unit": args.candidate_unit,
        "seed": args.seed,
        "paired_budget": {
            "train_steps": args.train_steps,
            "train_batch_size": args.train_batch_size,
            "rollout_n": args.rollout_n,
            "fixed_step_budget": args.fixed_step_budget,
            "fixed_turn_budget": args.fixed_turn_budget,
            "dynamic_sampling_attempts": args.dynamic_sampling_attempts,
            "reward_type": "weighted_success_ndtw",
            "success_reward_base": 15.0,
            "ndtw_reward_base": 0.0,
        },
        "selected": selected_rows,
    }
    manifest_path = out_dir / "pair_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
