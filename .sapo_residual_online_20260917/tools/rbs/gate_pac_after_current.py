#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.rbs.decide_pac_controls import (
    load_episode_results,
    metrics,
    paired_bootstrap,
    select_best_trained,
    summarize_pac,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--pac-log", type=Path, required=True)
    parser.add_argument("--episode-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-sr-gain", type=float, default=0.01)
    parser.add_argument("--min-win-probability", type=float, default=0.80)
    args = parser.parse_args()

    ids = [str(value) for value in json.loads(args.episode_ids.read_text())]
    step0 = load_episode_results(args.eval_root / "step0")
    step100 = load_episode_results(args.eval_root / "step100")
    selected_step, selected = select_best_trained(args.eval_root)
    for name, rows in (("step0", step0), ("step100", step100), ("selected", selected)):
        if set(rows) != set(ids):
            raise RuntimeError(f"{name} episode IDs differ from the frozen set")

    selected_vs_start = paired_bootstrap(
        selected,
        step0,
        ids,
        samples=args.bootstrap_samples,
        seed=args.seed,
    )
    terminal_vs_start = paired_bootstrap(
        step100,
        step0,
        ids,
        samples=args.bootstrap_samples,
        seed=args.seed + 1,
    )
    mechanism = summarize_pac(args.pac_log)
    active = (
        int(mechanism.get("constraint_updates", 0)) > 0
        and float(mechanism.get("violation_positive_fraction", 0.0)) > 0.0
        and float(mechanism.get("lambda_max", 0.0)) > 0.0
    )
    promising = (
        float(selected_vs_start["delta_sr"]) >= args.min_sr_gain
        and float(selected_vs_start["probability_positive"])
        >= args.min_win_probability
    )
    if promising and active:
        decision = "promising_full_pac_requires_equal_forward_sham"
    elif active:
        decision = "non_improving_active_constraint_requires_sham_harm_test"
    else:
        decision = "constraint_inactive_or_weak_requires_sham_and_no_scaleup"

    report = {
        "schema_version": "activevln.pac_after_current_gate.v1",
        "decision": decision,
        "next_experiment": "pac_sham_equal_forward_100step",
        "selected_step": selected_step,
        "step0": metrics(step0, ids),
        "selected": metrics(selected, ids),
        "step100": metrics(step100, ids),
        "selected_vs_step0": selected_vs_start,
        "step100_vs_step0": terminal_vs_start,
        "mechanism": mechanism,
        "scaleup_allowed": False,
        "scaleup_block_reason": (
            "PAC-Sham and vanilla causal controls have not completed"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
