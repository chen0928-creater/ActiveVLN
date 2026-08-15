from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(row)
        if not isinstance(row, dict):
            raise TypeError(f"{path}:{line_number} is not a JSON object")
    return rows


def _mean(values) -> float:
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _window(step: int, width: int) -> str:
    start = ((int(step) - 1) // int(width)) * int(width) + 1
    return f"{start}-{start + int(width) - 1}"


def analyze(run_dir: Path, window_steps: int) -> dict[str, Any]:
    checkpoint_dir = run_dir / "checkpoints"
    evidence = _read_jsonl(
        checkpoint_dir / "frontier_gradient_evidence.jsonl"
    )
    frontier = _read_jsonl(checkpoint_dir / "length_frontier.jsonl")
    frontier_by_step = {int(row["step"]): row for row in frontier}
    windows: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "steps": [],
            "groups": [],
            "metrics": [],
            "roles": Counter(),
            "selected_bins": Counter(),
            "intervention_fallback_reasons": Counter(),
        }
    )
    for row in evidence:
        step = int(row["step"])
        key = _window(step, window_steps)
        windows[key]["steps"].append(step)
        windows[key]["groups"].extend(row.get("initial_groups", []))
        windows[key]["metrics"].append(row.get("metrics", {}))
        sample = frontier_by_step.get(step, {}).get("sample", {})
        windows[key]["roles"].update(sample.get("roles", []))
        constrained = sample.get("constrained", {})
        windows[key]["selected_bins"].update(
            int(value)
            for value in constrained.get("actual_intervention_bins", [])
        )
        windows[key]["intervention_fallback_reasons"].update(
            str(attempt.get("fallback_reason", "missing"))
            for attempt in constrained.get("intervention_attempts", [])
        )

    reports = []
    for window_name in sorted(
        windows,
        key=lambda value: int(value.split("-", 1)[0]),
    ):
        payload = windows[window_name]
        groups = payload["groups"]
        metrics = payload["metrics"]
        by_bin = []
        for length_bin in range(5):
            selected = [
                group
                for group in groups
                if int(group["length_bin"]) == length_bin
            ]
            counts = Counter(
                int(group["success_count"]) for group in selected
            )
            numerator = sum(
                float(group.get("e_expand_numerator", 0.0))
                for group in selected
            )
            actions = sum(
                float(group.get("simulator_actions", 0.0))
                for group in selected
            )
            tokens = sum(
                float(group.get("sampled_tokens", 0.0))
                for group in selected
            )
            by_bin.append(
                {
                    "bin": length_bin,
                    "groups": len(selected),
                    "k_counts": [counts[k] for k in range(5)],
                    "mixed_rate": (
                        sum(counts[k] for k in (1, 2, 3))
                        / max(1, len(selected))
                    ),
                    "e_per_sim_action": numerator / max(1.0, actions),
                    "e_per_sampled_token": numerator / max(1.0, tokens),
                }
            )

        def metric_values(name: str):
            return [row[name] for row in metrics if name in row]

        report = {
            "window": window_name,
            "observed_steps": len(set(payload["steps"])),
            "bins": by_bin,
            "roles": dict(payload["roles"]),
            "selected_intervention_bins": {
                f"B{key}": value
                for key, value in sorted(payload["selected_bins"].items())
            },
            "intervention_fallback_reasons": dict(
                payload["intervention_fallback_reasons"]
            ),
            "mean_rho": _mean(metric_values("frontier_guard/rho")),
            "mean_active_reference_bins": _mean(
                metric_values("frontier_guard/active_reference_bins")
            ),
            "source_disagreement_rate": _mean(
                metric_values("actor/frontier_guard_grad_conflict")
            ),
            "actual_harm_rate": _mean(
                metric_values("actor/frontier_guard_grad_actual_harm")
            ),
            "projection_rate": _mean(
                metric_values(
                    "actor/frontier_guard_grad_projection_applied"
                )
            ),
            "reference_fallback_rate": _mean(
                metric_values(
                    "actor/frontier_guard_grad_reference_fallback"
                )
            ),
            "mean_gradient_cosine": _mean(
                metric_values("actor/frontier_guard_grad_cosine")
            ),
            "mean_capability_margin": _mean(
                metric_values(
                    "actor/frontier_guard_grad_capability_margin"
                )
            ),
            "mean_correction_ratio": _mean(
                metric_values(
                    "actor/frontier_guard_grad_correction_ratio"
                )
            ),
        }
        for key, value in report.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise RuntimeError(f"non-finite summary {window_name}/{key}")
        reports.append(report)
    return {
        "schema_version": "activevln.constrained_v4.analysis.v1",
        "run_dir": str(run_dir.resolve()),
        "window_steps": int(window_steps),
        "windows": reports,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Capability-Constrained v4 evidence summary",
        "",
        f"Run: `{report['run_dir']}`",
        "",
    ]
    for window in report["windows"]:
        lines.extend(
            [
                f"## Steps {window['window']}",
                "",
                (
                    "Gradient: disagreement "
                    f"{window['source_disagreement_rate']:.1%}, actual harm "
                    f"{window['actual_harm_rate']:.1%}, projection "
                    f"{window['projection_rate']:.1%}, reference fallback "
                    f"{window['reference_fallback_rate']:.1%}."
                ),
                "",
                (
                    f"Mean rho={window['mean_rho']:.4f}, active reference "
                    f"bins={window['mean_active_reference_bins']:.2f}, "
                    f"gradient cosine={window['mean_gradient_cosine']:.5f}."
                ),
                "",
                "| Bin | groups | K=0/1/2/3/4 | mixed | E/sim action | E/token |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in window["bins"]:
            lines.append(
                f"| B{row['bin']} | {row['groups']} | "
                f"{'/'.join(str(value) for value in row['k_counts'])} | "
                f"{row['mixed_rate']:.1%} | "
                f"{row['e_per_sim_action']:.6g} | "
                f"{row['e_per_sampled_token']:.6g} |"
            )
        lines.extend(
            [
                "",
                "Selected direct intervention bins: "
                + json.dumps(
                    window["selected_intervention_bins"], sort_keys=True
                ),
                "",
                "Intervention fallback reasons: "
                + json.dumps(
                    window["intervention_fallback_reasons"], sort_keys=True
                ),
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--window-steps", type=int, default=50)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args()
    if args.window_steps <= 0:
        raise ValueError("--window-steps must be positive")
    report = analyze(args.run_dir, args.window_steps)
    output_json = args.output_json or args.run_dir / "constrained_v4_analysis.json"
    output_md = args.output_md or args.run_dir / "constrained_v4_analysis.md"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    output_md.write_text(_markdown(report))
    print(json.dumps({"json": str(output_json), "md": str(output_md)}))


if __name__ == "__main__":
    main()
