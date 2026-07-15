#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def load_state(run_dir: str) -> dict:
    path = Path(run_dir) / "checkpoints" / "best_checkpoint.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Compare best-only ActiveVLN validation checkpoints."
    )
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--candidate-run", required=True)
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--candidate-name", default="SGCA-GRPO")
    args = parser.parse_args()

    baseline = load_state(args.baseline_run)
    candidate = load_state(args.candidate_run)
    primary_key = baseline["primary_key"]
    tie_key = baseline.get("tie_break_key")
    if candidate["primary_key"] != primary_key:
        raise ValueError("Runs use different primary validation metrics")
    if candidate.get("tie_break_key") != tie_key:
        raise ValueError("Runs use different tie-break validation metrics")

    baseline_primary = float(baseline["primary_value"])
    candidate_primary = float(candidate["primary_value"])
    print("| run | best step | val SR | val distance-to-goal |")
    print("|---|---:|---:|---:|")
    for name, state in (
        (args.baseline_name, baseline),
        (args.candidate_name, candidate),
    ):
        tie_value = state.get("tie_break_value")
        tie_text = f"{float(tie_value):.4f}" if tie_value is not None else "n/a"
        print(
            f"| {name} | {int(state['step'])} | "
            f"{100.0 * float(state['primary_value']):.2f}% | {tie_text} m |"
        )

    print()
    print(
        f"SR delta ({args.candidate_name} - {args.baseline_name}): "
        f"{100.0 * (candidate_primary - baseline_primary):+.2f} pp"
    )
    if tie_key:
        baseline_tie = float(baseline["tie_break_value"])
        candidate_tie = float(candidate["tie_break_value"])
        print(
            f"Distance delta ({args.candidate_name} - {args.baseline_name}): "
            f"{candidate_tie - baseline_tie:+.4f} m"
        )


if __name__ == "__main__":
    main()
