#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def load_episode_results(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for item_path in sorted((path / "log").glob("stats_*_0.json")):
        item = json.loads(item_path.read_text())
        episode_id = str(item["id"])
        if episode_id in rows:
            raise RuntimeError(f"duplicate episode {episode_id} under {path}")
        rows[episode_id] = item
    if not rows:
        raise RuntimeError(f"no atomic episode results under {path}")
    return rows


def metrics(rows: dict[str, dict[str, Any]], ids: list[str]) -> dict[str, float]:
    def mean(key: str) -> float:
        return float(np.mean([float(rows[episode_id][key]) for episode_id in ids]))

    return {
        "episodes": len(ids),
        "sr": mean("success"),
        "spl": mean("spl"),
        "osr": mean("oracle_success"),
        "distance_to_goal": mean("distance_to_goal"),
        "path_length": mean("path_length"),
    }


def paired_bootstrap(
    candidate: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    ids: list[str],
    *,
    samples: int,
    seed: int,
) -> dict[str, float | int]:
    diff = np.asarray(
        [
            float(candidate[episode_id]["success"])
            - float(baseline[episode_id]["success"])
            for episode_id in ids
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    chunk = 1000
    for start in range(0, samples, chunk):
        stop = min(samples, start + chunk)
        indices = rng.integers(0, len(diff), size=(stop - start, len(diff)))
        means[start:stop] = diff[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "delta_sr": float(diff.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "probability_positive": float(np.mean(means > 0.0)),
        "wins": int(np.sum(diff > 0.0)),
        "losses": int(np.sum(diff < 0.0)),
        "ties": int(np.sum(diff == 0.0)),
    }


def select_best_trained(eval_root: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    candidates = []
    for step in (50, 100):
        rows = load_episode_results(eval_root / f"step{step}")
        sr = float(np.mean([float(row["success"]) for row in rows.values()]))
        spl = float(np.mean([float(row["spl"]) for row in rows.values()]))
        candidates.append((sr, spl, -step, step, rows))
    _, _, _, step, rows = max(candidates, key=lambda row: row[:3])
    return step, rows


def summarize_pac(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    reports = [row.get("anchor_report", {}) for row in rows]
    attachments = [row.get("attachment", {}) for row in rows]
    drift = [float(row.get("drift", 0.0)) for row in reports]
    violation = [float(row.get("violation", 0.0)) for row in reports]
    lambdas = [float(row.get("dual_lambda_after", 0.0)) for row in reports]
    return {
        "available": True,
        "steps": len(rows),
        "drift_mean": float(np.mean(drift)) if drift else 0.0,
        "drift_max": max(drift, default=0.0),
        "violation_mean": float(np.mean(violation)) if violation else 0.0,
        "violation_positive_fraction": (
            float(np.mean(np.asarray(violation) > 0.0)) if violation else 0.0
        ),
        "lambda_max": max(lambdas, default=0.0),
        "constraint_updates": max(
            (int(row.get("total_constraint_updates", 0)) for row in reports),
            default=0,
        ),
        "anchor_forward_tokens": int(
            sum(int(row.get("total_anchor_forward_tokens", 0)) for row in attachments)
        ),
        "max_memory_size": max(
            (int(row.get("memory_size", 0)) for row in reports), default=0
        ),
    }


def percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("full", "sham", "vanilla"):
        parser.add_argument(f"--{name}-eval", type=Path, required=True)
    parser.add_argument("--full-pac-log", type=Path, required=True)
    parser.add_argument("--sham-pac-log", type=Path, required=True)
    parser.add_argument("--episode-ids", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-sr-gain", type=float, default=0.01)
    parser.add_argument("--min-win-probability", type=float, default=0.80)
    args = parser.parse_args()

    ids = [str(value) for value in json.loads(args.episode_ids.read_text())]
    if len(ids) != len(set(ids)):
        raise RuntimeError("fixed episode IDs contain duplicates")

    eval_roots = {
        "full": args.full_eval,
        "sham": args.sham_eval,
        "vanilla": args.vanilla_eval,
    }
    selected: dict[str, dict[str, Any]] = {}
    terminal: dict[str, dict[str, Any]] = {}
    selected_rows = {}
    terminal_rows = {}
    for name, root in eval_roots.items():
        selected_step, best_rows = select_best_trained(root)
        end_rows = load_episode_results(root / "step100")
        for label, rows in (("selected", best_rows), ("terminal", end_rows)):
            if set(rows) != set(ids):
                raise RuntimeError(f"{name} {label} episode IDs do not match fixed set")
        selected[name] = {"step": selected_step, **metrics(best_rows, ids)}
        terminal[name] = {"step": 100, **metrics(end_rows, ids)}
        selected_rows[name] = best_rows
        terminal_rows[name] = end_rows

    selected_pairs = {
        "full_minus_sham": paired_bootstrap(
            selected_rows["full"], selected_rows["sham"], ids,
            samples=args.bootstrap_samples, seed=args.seed,
        ),
        "full_minus_vanilla": paired_bootstrap(
            selected_rows["full"], selected_rows["vanilla"], ids,
            samples=args.bootstrap_samples, seed=args.seed + 1,
        ),
        "sham_minus_vanilla": paired_bootstrap(
            selected_rows["sham"], selected_rows["vanilla"], ids,
            samples=args.bootstrap_samples, seed=args.seed + 2,
        ),
    }
    terminal_pairs = {
        "full_minus_sham": paired_bootstrap(
            terminal_rows["full"], terminal_rows["sham"], ids,
            samples=args.bootstrap_samples, seed=args.seed + 3,
        ),
        "full_minus_vanilla": paired_bootstrap(
            terminal_rows["full"], terminal_rows["vanilla"], ids,
            samples=args.bootstrap_samples, seed=args.seed + 4,
        ),
        "sham_minus_vanilla": paired_bootstrap(
            terminal_rows["sham"], terminal_rows["vanilla"], ids,
            samples=args.bootstrap_samples, seed=args.seed + 5,
        ),
    }

    gain = float(args.min_sr_gain)
    probability = float(args.min_win_probability)
    fs = selected_pairs["full_minus_sham"]
    fv = selected_pairs["full_minus_vanilla"]
    sv = selected_pairs["sham_minus_vanilla"]
    if (
        float(fs["delta_sr"]) >= gain
        and float(fv["delta_sr"]) >= gain
        and float(fs["probability_positive"]) >= probability
        and float(fv["probability_positive"]) >= probability
    ):
        decision = "full_pac_eligible_for_full1839_confirmation"
        reason = "Full PAC beats both equal-forward sham and vanilla at the frozen dev gate."
    elif (
        float(fs["delta_sr"]) <= -gain
        and 1.0 - float(fs["probability_positive"]) >= probability
    ):
        decision = "anchor_constraint_harm_detected"
        reason = "Equal-forward PAC-Sham beats Full PAC; do not scale the current anchor constraint."
    elif (
        float(sv["delta_sr"]) <= -gain
        and 1.0 - float(sv["probability_positive"]) >= probability
    ):
        decision = "sampler_or_amr_harm_detected"
        reason = "Vanilla beats PAC-Sham; the data/state layer is harmful before anchor gradients."
    elif (
        float(fs["delta_sr"]) > 0.0
        and float(fv["delta_sr"]) < 0.0
    ):
        decision = "anchor_helps_but_full_stack_below_vanilla"
        reason = "Anchor improves over sham, but the full stack remains below vanilla."
    else:
        decision = "inconclusive_stop_for_paired_diagnosis"
        reason = "The frozen 613 proxy does not justify another expensive automatic training run."

    report = {
        "schema_version": "activevln.pac_control_decision.v1",
        "decision": decision,
        "reason": reason,
        "gate": {
            "min_sr_gain": gain,
            "min_win_probability": probability,
            "bootstrap_samples": int(args.bootstrap_samples),
        },
        "selected_best_trained": selected,
        "terminal_step100": terminal,
        "selected_pairwise": selected_pairs,
        "terminal_pairwise": terminal_pairs,
        "mechanism": {
            "full": summarize_pac(args.full_pac_log),
            "sham": summarize_pac(args.sham_pac_log),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    lines = ["# PAC key-control decision", "", f"Decision: `{decision}`", "", reason, ""]
    lines += [
        "## Best trained checkpoint on frozen 613",
        "",
        "| branch | step | SR | SPL | OSR |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("full", "sham", "vanilla"):
        row = selected[name]
        lines.append(
            f"| {name} | {row['step']} | {percent(row['sr'])} | "
            f"{percent(row['spl'])} | {percent(row['osr'])} |"
        )
    lines += ["", "## Paired selected-checkpoint SR deltas", ""]
    for name, row in selected_pairs.items():
        lines.append(
            f"- {name}: {100 * float(row['delta_sr']):+.2f} pp, "
            f"95% CI [{100 * float(row['ci95_low']):+.2f}, "
            f"{100 * float(row['ci95_high']):+.2f}] pp, "
            f"P(delta>0)={float(row['probability_positive']):.3f}"
        )
    lines += ["", "## Mechanism", "", "```json", json.dumps(report["mechanism"], indent=2, sort_keys=True), "```", ""]
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
