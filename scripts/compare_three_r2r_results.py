#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np


METRICS = ("success", "spl", "distance_to_goal", "path_length", "oracle_success")
PERCENT_METRICS = {"success", "spl", "oracle_success"}


def load_results(result_path: Path) -> dict[str, dict]:
    log_dir = result_path / "log"
    if not log_dir.is_dir():
        raise FileNotFoundError(f"Missing result log directory: {log_dir}")
    results = {}
    for path in sorted(log_dir.glob("stats_*.json")):
        with path.open() as f:
            item = json.load(f)
        episode_id = str(item["id"])
        if episode_id in results:
            raise ValueError(
                f"Duplicate episode ID {episode_id} in {log_dir}; "
                "paired comparison requires num-generations=1."
            )
        results[episode_id] = item
    if not results:
        raise ValueError(f"No result JSON files found in {log_dir}")
    return results


def paired_bootstrap_ci(values: np.ndarray, *, samples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def parse_result(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--result must be NAME=PATH")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Empty result name")
    return name, Path(path)


def metric_scale(metric: str) -> tuple[float, str]:
    return (100.0, " pp") if metric in PERCENT_METRICS else (1.0, "")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Three-way paired comparison for fixed-subset R2R evaluations."
    )
    parser.add_argument(
        "--result",
        action="append",
        type=parse_result,
        required=True,
        help="Model result as NAME=RESULT_DIR. Pass three or more times.",
    )
    parser.add_argument("--episode-ids-file", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    names = [name for name, _ in args.result]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate result names: {names}")

    all_results = {name: load_results(path) for name, path in args.result}
    id_sets = {name: set(results) for name, results in all_results.items()}
    first_name = names[0]
    expected_ids = id_sets[first_name]
    for name in names[1:]:
        if id_sets[name] != expected_ids:
            raise ValueError(
                f"Episode IDs differ between {first_name} and {name}; "
                f"only {first_name}: {sorted(expected_ids - id_sets[name])[:5]}, "
                f"only {name}: {sorted(id_sets[name] - expected_ids)[:5]}"
            )

    episode_ids = sorted(expected_ids)
    if args.episode_ids_file is not None:
        with args.episode_ids_file.open() as f:
            persisted_ids = [str(value) for value in json.load(f)]
        if set(persisted_ids) != expected_ids:
            raise ValueError(
                f"Persisted subset IDs do not match result IDs: {args.episode_ids_file}"
            )
        episode_ids = persisted_ids

    summaries: dict[str, dict[str, float]] = {}
    for name in names:
        summaries[name] = {}
        for metric in METRICS:
            values = np.asarray(
                [float(all_results[name][episode_id][metric]) for episode_id in episode_ids],
                dtype=np.float64,
            )
            summaries[name][metric] = float(values.mean())

    rows = []
    for episode_id in episode_ids:
        row = {"episode_id": episode_id}
        for name in names:
            item = all_results[name][episode_id]
            for metric in METRICS:
                row[f"{name}_{metric}"] = item[metric]
        rows.append(row)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = []
    lines.append("# R2R fixed-400 paired comparison")
    lines.append("")
    lines.append(f"- Paired episodes: {len(episode_ids)}")
    if args.episode_ids_file is not None:
        lines.append(f"- Episode IDs: `{args.episode_ids_file}`")
    lines.append(f"- Episode-level CSV: `{args.output_csv}`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| model | SR % | SPL % | Oracle SR % | DTG m | Path len |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name in names:
        item = summaries[name]
        lines.append(
            f"| {name} | {item['success'] * 100:.2f} | {item['spl'] * 100:.2f} | "
            f"{item['oracle_success'] * 100:.2f} | {item['distance_to_goal']:.4f} | "
            f"{item['path_length']:.4f} |"
        )

    lines.append("")
    lines.append("## Pairwise deltas")
    lines.append("")
    for base_idx, base_name in enumerate(names):
        for cand_name in names[base_idx + 1 :]:
            lines.append(f"### {cand_name} - {base_name}")
            lines.append("")
            lines.append("| metric | delta |")
            lines.append("|---|---:|")
            for metric in METRICS:
                base = np.asarray(
                    [
                        float(all_results[base_name][episode_id][metric])
                        for episode_id in episode_ids
                    ],
                    dtype=np.float64,
                )
                cand = np.asarray(
                    [
                        float(all_results[cand_name][episode_id][metric])
                        for episode_id in episode_ids
                    ],
                    dtype=np.float64,
                )
                scale, unit = metric_scale(metric)
                lines.append(f"| {metric} | {(cand - base).mean() * scale:+.4f}{unit} |")

            base_success = np.asarray(
                [float(all_results[base_name][episode_id]["success"]) for episode_id in episode_ids],
                dtype=np.float64,
            )
            cand_success = np.asarray(
                [float(all_results[cand_name][episode_id]["success"]) for episode_id in episode_ids],
                dtype=np.float64,
            )
            diff = cand_success - base_success
            low, high = paired_bootstrap_ci(
                diff,
                samples=args.bootstrap_samples,
                seed=args.seed,
            )
            lines.append("")
            lines.append(
                f"- SR paired 95% bootstrap CI: [{low * 100:+.3f}, {high * 100:+.3f}] pp"
            )
            lines.append(
                f"- Discordant episodes: {cand_name} wins={int((diff > 0).sum())}, "
                f"{base_name} wins={int((diff < 0).sum())}"
            )
            lines.append("")

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
