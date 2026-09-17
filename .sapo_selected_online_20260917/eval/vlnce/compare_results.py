import argparse
import json
from pathlib import Path

import numpy as np


METRICS = (
    "success",
    "spl",
    "distance_to_goal",
    "path_length",
    "oracle_success",
)


def load_results(result_path):
    log_dir = Path(result_path) / "log"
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
                "paired comparison requires num-generations=1"
            )
        results[episode_id] = item
    if not results:
        raise ValueError(f"No result JSON files found in {log_dir}")
    return results


def paired_bootstrap_ci(differences, *, samples=10000, seed=2026):
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(values),
        size=(samples, len(values)),
    )
    bootstrap_means = values[indices].mean(axis=1)
    return np.quantile(bootstrap_means, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(
        description="Paired comparison for two ActiveVLN result directories."
    )
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    baseline = load_results(args.baseline)
    candidate = load_results(args.candidate)
    baseline_ids = set(baseline)
    candidate_ids = set(candidate)
    if baseline_ids != candidate_ids:
        only_baseline = sorted(baseline_ids - candidate_ids)
        only_candidate = sorted(candidate_ids - baseline_ids)
        raise ValueError(
            "Result episode IDs differ. "
            f"Only baseline: {only_baseline[:5]}; "
            f"only candidate: {only_candidate[:5]}"
        )

    episode_ids = sorted(baseline_ids)
    print(f"Paired episodes: {len(episode_ids)}")
    for metric in METRICS:
        baseline_values = np.asarray(
            [float(baseline[key][metric]) for key in episode_ids]
        )
        candidate_values = np.asarray(
            [float(candidate[key][metric]) for key in episode_ids]
        )
        delta = candidate_values - baseline_values
        scale = 100.0 if metric in {"success", "spl", "oracle_success"} else 1.0
        unit = " pp" if scale == 100.0 else ""
        print(
            f"{metric}: {args.baseline_name}={baseline_values.mean() * scale:.4f}, "
            f"{args.candidate_name}={candidate_values.mean() * scale:.4f}, "
            f"delta={delta.mean() * scale:+.4f}{unit}"
        )

    success_delta = np.asarray(
        [
            float(candidate[key]["success"])
            - float(baseline[key]["success"])
            for key in episode_ids
        ]
    )
    ci_low, ci_high = paired_bootstrap_ci(
        success_delta,
        samples=args.bootstrap_samples,
        seed=args.seed,
    )
    candidate_wins = int((success_delta > 0).sum())
    baseline_wins = int((success_delta < 0).sum())
    print(
        "SR paired 95% bootstrap CI: "
        f"[{ci_low * 100:+.3f}, {ci_high * 100:+.3f}] pp"
    )
    print(
        f"Discordant episodes: {args.candidate_name} wins={candidate_wins}, "
        f"{args.baseline_name} wins={baseline_wins}"
    )


if __name__ == "__main__":
    main()
