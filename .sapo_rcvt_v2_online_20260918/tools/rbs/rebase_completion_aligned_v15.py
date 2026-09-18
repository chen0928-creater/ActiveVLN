#!/usr/bin/env python3
"""Explicitly fork a Moving-Anchor V9 state into V15 marginal control."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


SCHEMA = "activevln.length_frontier.completion_aligned_v15"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    manifest = Path(args.manifest).resolve()
    allowed = Path("/userdata/chenkq").resolve()
    for path in (source, output, manifest):
        if allowed not in path.parents:
            raise RuntimeError(f"unsafe V15 state path: {path}")
    state = torch.load(source, map_location="cpu", weights_only=False)
    if state.get("schema_version") != "activevln.length_frontier.moving_anchor_v6_1":
        raise RuntimeError(f"unexpected source schema: {state.get('schema_version')}")
    if int(state.get("last_control_step", -1)) != 300:
        raise RuntimeError("V15 experiment requires the exact step300 controller state")
    if int(state.get("frontier_level", -1)) != 3:
        raise RuntimeError("expected the audited V9 step300 B3 frontier")

    config = dict(state["progressive_config"])
    config.update(
        {
            "layout": "8_uniform_or_0_to_2_same_bin_uplift_gated_interventions",
            "main_never_disabled": False,
            "min_frontier_slots": 0,
            "max_frontier_slots": 2,
            "moving_marginal_gate": True,
            "marginal_reference": "same_length_bin_uniform",
            "marginal_costs": ["simulator_actions", "sampled_tokens"],
            "marginal_rule": (
                "immediate_and_delayed_reference_sim_lcb_gt_0_"
                "and_token_lcb_ge_0"
            ),
            "evidence_collection": "balanced_randomized_trial",
            "missing_evidence_is_safe": False,
        }
    )
    state["schema_version"] = SCHEMA
    state["frontier_slots"] = 0
    state["progressive_config"] = config
    state["progressive_last_report"] = {
        "step": 300,
        "marginal_gate": True,
        "frontier_level": 3,
        "frontier_name": "B3",
        "probe_bin": 4,
        "probe_name": "B4",
        "probe_enabled": False,
        "challenger_probability": 0.0,
        "challenger_efficiency_ratio": 0.0,
        "probe_realized_probability": 0.0,
        "probe_realized_efficiency_ratio": 0.0,
        "probe_realized_safe": False,
        "intervention_bins": [],
        "trial_bins": [3],
        "under_evidenced_bins": [3, 4],
        "frontier_slots": 0,
        "missing_evidence_is_safe": False,
        "decision": "uniform_with_randomized_evidence_trial",
        "controller_move": "none",
        "bins": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("." + output.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, output)
    payload = {
        "schema": SCHEMA,
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "output": str(output),
        "step": 300,
        "frontier_level": 3,
        "frontier_slots": 0,
        "preserved_progressive_rows": len(state.get("progressive_history", [])),
        "changes": [
            "forced Main/Probe deployment disabled",
            "same-bin randomized marginal-uplift evidence enabled",
            "missing evidence is fail-closed",
        ],
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest.with_name("." + manifest.name + ".tmp")
    temporary_manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary_manifest, manifest)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
