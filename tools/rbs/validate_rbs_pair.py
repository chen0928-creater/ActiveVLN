#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


RBS_ONLY_FIELDS = {
    "rbs_state_type",
    "rbs_history_actions",
    "rbs_history_action_groups_json",
    "rbs_history_responses",
    "rbs_expected_replay_trace_json",
    "rbs_candidate_id",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mode", choices=("baseline", "rbs"), required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--train-batch-size", type=int, required=True)
    parser.add_argument("--train-steps", type=int, required=True)
    parser.add_argument("--rollout-n", type=int, required=True)
    parser.add_argument("--fixed-step-budget", type=int, required=True)
    parser.add_argument("--fixed-turn-budget", type=int, required=True)
    parser.add_argument("--dynamic-sampling-attempts", type=int, required=True)
    parser.add_argument(
        "--allow-partial-horizon",
        action="store_true",
        help="Allow stopping at a checkpoint before the manifest horizon.",
    )
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    if manifest.get("schema_version") != "activevln.rbs_pair.v1":
        raise ValueError("unsupported pair manifest")
    key = "baseline_parquet" if args.mode == "baseline" else "rbs_parquet"
    sha_key = "baseline_sha256" if args.mode == "baseline" else "rbs_sha256"
    train_path = Path(args.train_file).resolve()
    if train_path != Path(manifest[key]).resolve():
        raise RuntimeError(
            f"train file does not match pair manifest: {train_path} != {manifest[key]}"
        )
    if _sha256(train_path) != manifest[sha_key]:
        raise RuntimeError(f"train file checksum mismatch: {train_path}")

    expected = manifest["paired_budget"]
    actual = {
        "train_steps": args.train_steps,
        "train_batch_size": args.train_batch_size,
        "rollout_n": args.rollout_n,
        "fixed_step_budget": args.fixed_step_budget,
        "fixed_turn_budget": args.fixed_turn_budget,
        "dynamic_sampling_attempts": args.dynamic_sampling_attempts,
    }
    for name, value in actual.items():
        expected_value = int(expected[name])
        if name == "train_steps" and args.allow_partial_horizon:
            matches = 0 < value <= expected_value
        else:
            matches = value == expected_value
        if not matches:
            raise RuntimeError(
                f"unfair paired override for {name}: actual={value} "
                f"manifest={expected_value}"
            )
    table = pq.read_table(train_path)
    if table.num_rows != int(manifest["rows"]):
        raise RuntimeError("paired train file row count changed")
    rows = table.to_pylist()
    required_rows = args.train_steps * args.train_batch_size
    if len(rows) < required_rows:
        raise RuntimeError(
            f"paired train file has {len(rows)} rows but {required_rows} are "
            "required for this partial horizon"
        )
    counterpart_key = "rbs_parquet" if args.mode == "baseline" else "baseline_parquet"
    counterpart_sha_key = "rbs_sha256" if args.mode == "baseline" else "baseline_sha256"
    counterpart_path = Path(manifest[counterpart_key]).resolve()
    if _sha256(counterpart_path) != manifest[counterpart_sha_key]:
        raise RuntimeError("paired counterpart checksum mismatch")
    counterpart_rows = pq.read_table(counterpart_path).to_pylist()
    if len(counterpart_rows) != len(rows):
        raise RuntimeError("paired files have different row counts")
    for index, (row, counterpart) in enumerate(zip(rows, counterpart_rows)):
        row_base = dict(row)
        counterpart_base = dict(counterpart)
        row_info = dict(row_base.pop("extra_info") or {})
        counterpart_info = dict(counterpart_base.pop("extra_info") or {})
        for field in RBS_ONLY_FIELDS:
            row_info.pop(field, None)
            counterpart_info.pop(field, None)
        if row_base != counterpart_base or row_info != counterpart_info:
            raise RuntimeError(
                f"paired row {index} differs outside RBS-only metadata"
            )
    state_types = [
        str((row.get("extra_info") or {}).get("rbs_state_type", ""))
        for row in rows
    ]
    if args.mode == "baseline":
        if any(state_type != "normal" for state_type in state_types):
            raise RuntimeError("paired baseline contains a non-normal row")
    else:
        if sum(state_type == "recoverable_best" for state_type in state_types) != int(
            manifest["rbs_rows"]
        ):
            raise RuntimeError("paired RBS row count changed")
        batch_size = int(manifest["train_batch_size"])
        expected_per_full_batch = int(manifest["rbs_per_full_batch"])
        for start in range(0, len(state_types), batch_size):
            chunk = state_types[start:start + batch_size]
            if len(chunk) == batch_size and sum(
                state_type == "recoverable_best" for state_type in chunk
            ) != expected_per_full_batch:
                raise RuntimeError(
                    f"RBS batch at row {start} does not contain exactly "
                    f"{expected_per_full_batch} recoverable rows"
                )
    print(json.dumps({"status": "ok", "mode": args.mode, **actual}, indent=2))


if __name__ == "__main__":
    main()
