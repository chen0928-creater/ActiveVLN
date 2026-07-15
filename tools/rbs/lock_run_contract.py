#!/usr/bin/env python3
"""Lock mode-independent settings shared by a paired baseline/RBS run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", required=True)
    parser.add_argument("--mode", choices=("baseline", "rbs"), required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--val-parquet", required=True)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-steps", type=int, required=True)
    parser.add_argument("--train-batch-size", type=int, required=True)
    parser.add_argument("--rollout-n", type=int, required=True)
    parser.add_argument("--fixed-step-budget", type=int, required=True)
    parser.add_argument("--fixed-turn-budget", type=int, required=True)
    parser.add_argument("--dynamic-sampling-attempts", type=int, required=True)
    parser.add_argument("--n-gpus", type=int, required=True)
    args = parser.parse_args()

    manifest = Path(args.manifest).resolve()
    model_path = Path(args.model_path).resolve()
    val_parquet = Path(args.val_parquet).resolve()
    contract = {
        "schema_version": "activevln.rbs_run_contract.v1",
        "pair_manifest": str(manifest),
        "pair_manifest_sha256": _sha256(manifest),
        "model_path": str(model_path),
        "model_config_sha256": _sha256(model_path / "config.json"),
        "val_parquet": str(val_parquet),
        "val_parquet_sha256": _sha256(val_parquet),
        "server_url": args.server_url,
        "seed": args.seed,
        "train_steps": args.train_steps,
        "train_batch_size": args.train_batch_size,
        "rollout_n": args.rollout_n,
        "fixed_step_budget": args.fixed_step_budget,
        "fixed_turn_budget": args.fixed_turn_budget,
        "dynamic_sampling_attempts": args.dynamic_sampling_attempts,
        "n_gpus": args.n_gpus,
        "reward_type": "weighted_success_ndtw",
        "success_reward_base": 15.0,
        "ndtw_reward_base": 0.0,
        "expert_fallback": False,
        "recovery_sampling": False,
    }

    contract_path = Path(args.contract).resolve()
    if contract_path.exists():
        expected = json.loads(contract_path.read_text())
        if expected != contract:
            changed = {
                key: {"locked": expected.get(key), "actual": contract.get(key)}
                for key in sorted(set(expected) | set(contract))
                if expected.get(key) != contract.get(key)
            }
            raise RuntimeError(
                "paired run contract mismatch:\n"
                + json.dumps(changed, indent=2, sort_keys=True)
            )
        status = "validated"
    elif args.mode == "baseline":
        contract_path.parent.mkdir(parents=True, exist_ok=True)
        contract_path.write_text(
            json.dumps(contract, indent=2, sort_keys=True) + "\n"
        )
        status = "created"
    else:
        raise FileNotFoundError(
            "run the paired baseline first to create the run contract: "
            f"{contract_path}"
        )
    print(json.dumps({"status": status, "contract": str(contract_path)}, indent=2))


if __name__ == "__main__":
    main()
