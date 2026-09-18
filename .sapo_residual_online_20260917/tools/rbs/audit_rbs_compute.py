#!/usr/bin/env python3
"""Compare realized rollout compute diagnostics for a paired experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _summarize(path: Path) -> dict[str, float | int | list[int]]:
    records = 0
    steps: set[int] = set()
    sampled_tokens = 0
    total_sampled_tokens = 0
    loss_tokens = 0
    prefix_tokens = 0
    simulator_actions = 0
    rbs_samples = 0
    accepted_rbs = 0
    dynamic_resample_rounds = 0
    discarded_simulator_actions = 0
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            steps.add(int(row.get("step", 0)))
            for info in row.get("info", []):
                records += 1
                sampled_tokens += int(info.get("sampled_policy_tokens", 0))
                total_sampled_tokens += int(
                    info.get(
                        "total_sampled_policy_tokens",
                        info.get("sampled_policy_tokens", 0),
                    )
                )
                loss_tokens += int(info.get("policy_loss_tokens", 0))
                prefix_tokens += int(info.get("replay_prefix_tokens", 0))
                simulator_actions += int(info.get("env_local_step", 0))
                dynamic_resample_rounds += int(
                    info.get("dynamic_resample_rounds", 0)
                )
                discarded_simulator_actions += int(
                    info.get("discarded_simulator_actions", 0)
                )
                is_rbs = bool(info.get("rbs_is_sample", False))
                rbs_samples += int(is_rbs)
                accepted_rbs += int(
                    is_rbs and bool(info.get("rbs_group_accepted", False))
                )
    return {
        "training_steps_logged": len(steps),
        "step_ids": sorted(steps),
        "rollouts": records,
        "sampled_policy_tokens": sampled_tokens,
        "total_sampled_policy_tokens": total_sampled_tokens,
        "policy_loss_tokens": loss_tokens,
        "replay_prefix_tokens": prefix_tokens,
        "simulator_suffix_actions": simulator_actions,
        "discarded_simulator_actions": discarded_simulator_actions,
        "dynamic_resample_rounds": dynamic_resample_rounds,
        "rbs_rollouts": rbs_samples,
        "rbs_accept_rate": accepted_rbs / rbs_samples if rbs_samples else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-log", required=True)
    parser.add_argument("--rbs-log", required=True)
    args = parser.parse_args()
    baseline = _summarize(Path(args.baseline_log))
    rbs = _summarize(Path(args.rbs_log))
    if baseline["step_ids"] != rbs["step_ids"]:
        raise RuntimeError("baseline/RBS rollout logs cover different training steps")
    if baseline["rollouts"] != rbs["rollouts"]:
        raise RuntimeError("baseline/RBS rollout logs contain different rollout counts")
    print(json.dumps({"status": "ok", "baseline": baseline, "rbs": rbs}, indent=2))


if __name__ == "__main__":
    main()
