#!/usr/bin/env python3
"""Build and audit an atomic, resumable ActiveVLN fork checkpoint bundle.

The model checkpoint itself is copied with same-filesystem hard links.  This
keeps a checkpoint alive when the controller prunes its original directory
without duplicating the large model and optimizer files at bundle creation.
All derived metadata is CPU-only.
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import torch

from tools.rbs.analyze_online_rbs_diagnostics import group_identity
from tools.rbs.length_frontier import outcome_metrics


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
RAY_PREFIX_RE = re.compile(r"^\([^)]* pid=\d+\)\s*")
STEP_METRIC_RE = re.compile(r"\bstep:(\d+)\s+-")
ACTOR_LOSS_RE = re.compile(r"\bactor/pg_loss:([-+0-9.eE]+)")
ENTROPY_RE = re.compile(r"\bactor/entropy:([-+0-9.eE]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=pathlib.Path)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--repo-root", required=True, type=pathlib.Path)
    parser.add_argument("--train-parquet", required=True, type=pathlib.Path)
    parser.add_argument("--val-parquet", required=True, type=pathlib.Path)
    parser.add_argument("--train-gt", required=True, type=pathlib.Path)
    parser.add_argument("--train-episodes", required=True, type=pathlib.Path)
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Wait this long for the complete stage checkpoint and AMR states.",
    )
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument(
        "--eval-root",
        type=pathlib.Path,
        help="Optional official-500 result root used to select step 250 or 300.",
    )
    parser.add_argument(
        "--reference-step",
        type=int,
        help="Reference checkpoint step for official metric selection.",
    )
    parser.add_argument(
        "--selection-wait-seconds",
        type=int,
        default=0,
        help="Wait for both official metrics and atomically mark selected_fork.",
    )
    return parser.parse_args()


def require_personal_path(path: pathlib.Path) -> pathlib.Path:
    resolved = path.resolve()
    personal = pathlib.Path("/userdata/chenkq").resolve()
    if resolved != personal and personal not in resolved.parents:
        raise RuntimeError(f"refusing path outside /userdata/chenkq: {resolved}")
    return resolved


def atomic_write_bytes(path: pathlib.Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_text(path: pathlib.Path, payload: str) -> None:
    atomic_write_bytes(path, payload.encode("utf-8"))


def atomic_write_json(path: pathlib.Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def required_checkpoint_files(
    checkpoint: pathlib.Path, world_size: int
) -> list[pathlib.Path]:
    required = [
        checkpoint / "data.pt",
        checkpoint / "length_frontier.pt",
        checkpoint / "actor" / "huggingface" / "config.json",
    ]
    for rank in range(world_size):
        required.extend(
            [
                checkpoint
                / "actor"
                / f"model_world_size_{world_size}_rank_{rank}.pt",
                checkpoint
                / "actor"
                / f"optim_world_size_{world_size}_rank_{rank}.pt",
                checkpoint
                / "actor"
                / f"extra_state_world_size_{world_size}_rank_{rank}.pt",
                checkpoint / "method_state" / f"amr_rank{rank}.pt",
            ]
        )
    return required


def checkpoint_ready(
    checkpoint: pathlib.Path, step: int, world_size: int
) -> tuple[bool, str]:
    missing = [
        str(path)
        for path in required_checkpoint_files(checkpoint, world_size)
        if not path.is_file() or path.stat().st_size <= 0
    ]
    if missing:
        return False, f"missing/non-positive files: {missing}"
    for rank in range(world_size):
        path = checkpoint / "method_state" / f"amr_rank{rank}.pt"
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:  # a file still being replaced is not ready
            return False, f"cannot load {path}: {exc}"
        persisted = int(state.get("persisted_optimizer_step", -1))
        if persisted != step:
            return False, f"{path} persisted_optimizer_step={persisted}, expected {step}"
    return True, "complete"


def wait_for_checkpoint(
    checkpoint: pathlib.Path,
    *,
    step: int,
    world_size: int,
    wait_seconds: int,
    poll_seconds: int,
) -> None:
    deadline = time.monotonic() + max(wait_seconds, 0)
    while True:
        ready, reason = checkpoint_ready(checkpoint, step, world_size)
        if ready:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"checkpoint is not ready: {reason}")
        print(f"[fork archive] waiting for step {step}: {reason}", flush=True)
        time.sleep(max(poll_seconds, 1))


def hardlink_checkpoint(source: pathlib.Path, bundle: pathlib.Path) -> None:
    if bundle.exists():
        linked = bundle / "checkpoint"
        if not linked.is_dir():
            raise RuntimeError(f"existing bundle lacks checkpoint/: {bundle}")
        return

    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.parent / f".{bundle.name}.tmp.{os.getpid()}"
    if temporary.exists():
        raise RuntimeError(f"refusing pre-existing temporary path: {temporary}")
    temporary.mkdir()
    try:
        shutil.copytree(
            source,
            temporary / "checkpoint",
            copy_function=os.link,
            symlinks=True,
        )
        os.replace(temporary, bundle)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def atomic_torch_save(value: Any, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(value, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def expose_state_sidecars(
    bundle: pathlib.Path, *, step: int, world_size: int
) -> dict[str, Any]:
    checkpoint = bundle / "checkpoint"
    rank_report: dict[str, Any] = {}
    for rank in range(world_size):
        extra_path = (
            checkpoint
            / "actor"
            / f"extra_state_world_size_{world_size}_rank_{rank}.pt"
        )
        extra = torch.load(extra_path, map_location="cpu", weights_only=False)
        rng = extra.get("rng")
        if not isinstance(rng, dict):
            raise RuntimeError(f"rank {rank} checkpoint lacks RNG dictionary")
        expected_rng = {"random", "numpy", "cpu", "cuda"}
        missing_rng = expected_rng - set(rng)
        if missing_rng:
            raise RuntimeError(f"rank {rank} RNG state lacks {sorted(missing_rng)}")
        atomic_torch_save(rng, bundle / f"rng_state_rank_{rank}.pt")

        amr_path = checkpoint / "method_state" / f"amr_rank{rank}.pt"
        amr = torch.load(amr_path, map_location="cpu", weights_only=False)
        target = bundle / f"amr_state_rank_{rank}.pt"
        if not target.exists():
            os.link(amr_path, target)
        scheduler = extra.get("lr_scheduler")
        rank_report[str(rank)] = {
            "rng_keys": sorted(rng),
            "lr_scheduler_present": scheduler is not None,
            "lr_scheduler_last_epoch": (
                scheduler.get("last_epoch") if isinstance(scheduler, dict) else None
            ),
            "amr_schema_version": amr.get("schema_version"),
            "amr_persisted_optimizer_step": int(
                amr.get("persisted_optimizer_step", -1)
            ),
            "amr_fresh_size": len(amr.get("fresh", {})),
            "amr_recycled_size": len(amr.get("recycled_entries", {})),
            "amr_rng_present": "rng_state" in amr,
        }
        if rank_report[str(rank)]["amr_persisted_optimizer_step"] != step:
            raise RuntimeError(f"rank {rank} AMR state does not match step {step}")

    aliases = {
        "sampler_state_driver.pt": checkpoint / "data.pt",
        "frontier_state_driver.pt": checkpoint / "length_frontier.pt",
    }
    for name, source in aliases.items():
        target = bundle / name
        if not target.exists():
            os.link(source, target)
    model_alias = bundle / "model_optimizer"
    if not model_alias.exists():
        model_alias.symlink_to("checkpoint/actor", target_is_directory=True)
    return rank_report


def strip_log_prefix(line: str) -> str:
    cleaned = ANSI_RE.sub("", line.rstrip("\n"))
    return RAY_PREFIX_RE.sub("", cleaned)


def extract_config_from_log(path: pathlib.Path) -> dict[str, Any] | None:
    """Extract the first pretty-printed TaskRunner configuration dictionary."""
    if not path.is_file():
        return None
    collecting = False
    lines: list[str] = []
    balance = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = strip_log_prefix(raw)
            if not collecting:
                if not line.lstrip().startswith("{'actor_rollout_ref':"):
                    continue
                collecting = True
            lines.append(line)
            balance += line.count("{") - line.count("}")
            if collecting and balance == 0:
                break
    if not lines or balance != 0:
        return None
    try:
        value = ast.literal_eval("\n".join(lines))
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def find_stage_log(run_dir: pathlib.Path, step: int) -> pathlib.Path | None:
    candidates = sorted(
        run_dir.glob(f"train*to{step}.log"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    return candidates[-1] if candidates else None


def training_metrics_from_logs(run_dir: pathlib.Path) -> dict[int, dict[str, float]]:
    metrics: dict[int, dict[str, float]] = {}
    for path in sorted(run_dir.glob("train*.log"), key=lambda p: p.stat().st_mtime_ns):
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                line = strip_log_prefix(raw)
                match = STEP_METRIC_RE.search(line)
                if not match:
                    continue
                step = int(match.group(1))
                row: dict[str, float] = {}
                actor_loss = ACTOR_LOSS_RE.search(line)
                entropy = ENTROPY_RE.search(line)
                if actor_loss:
                    row["aggregate_actor_pg_loss"] = float(actor_loss.group(1))
                if entropy:
                    row["aggregate_actor_entropy"] = float(entropy.group(1))
                if row:
                    metrics[step] = row
    return metrics


def load_rollout_rows(
    path: pathlib.Path, *, first_step: int, last_step: int
) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            step = int(row["step"])
            if first_step <= step <= last_step:
                rows[step] = row
    missing = sorted(set(range(first_step, last_step + 1)) - set(rows))
    if missing:
        raise RuntimeError(f"rollout JSONL lacks effective steps: {missing}")
    return rows


def classify_group(infos: list[dict[str, Any]]) -> str:
    if bool(infos[0].get("rbs_is_sample", False)):
        return "amr"
    rounds = max(int(info.get("dynamic_resample_rounds", 0) or 0) for info in infos)
    if rounds <= 0:
        return "initial_accepted"
    if rounds == 1:
        return "first_retry"
    return "second_retry"


def group_rows(
    rollout_rows: dict[int, dict[str, Any]],
    *,
    training_metrics: dict[int, dict[str, float]],
    group_size: int = 4,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for step, row in sorted(rollout_rows.items()):
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
        for info in row["info"]:
            grouped[group_identity(info)].append(info)
        if len(grouped) != 8 or any(len(infos) != group_size for infos in grouped.values()):
            raise RuntimeError(
                f"step {step}: invalid final actor groups "
                f"{sorted(len(infos) for infos in grouped.values())}"
            )
        for group_index, (identity, infos) in enumerate(
            sorted(grouped.items(), key=lambda item: repr(item[0]))
        ):
            rewards = [float(info.get("total_reward", 0.0)) for info in infos]
            reward_mean = statistics.fmean(rewards)
            reward_std = statistics.stdev(rewards)
            advantages = [
                (reward - reward_mean) / (reward_std + 1.0e-6)
                for reward in rewards
            ]
            tokens = [int(info.get("policy_loss_tokens", 0) or 0) for info in infos]
            successes = [bool(info.get("task_success", False)) for info in infos]
            k = sum(successes)
            amr = infos[0].get("amr_attempt") or {}
            row_out: dict[str, Any] = {
                "step": step,
                "group_index": group_index,
                "group_identity": repr(identity),
                "group_type": classify_group(infos),
                "K": k,
                "balance_B": 4.0 * (k / 4.0) * (1.0 - k / 4.0),
                "actor_effective_tokens": sum(tokens),
                "reward_mean": reward_mean,
                "reward_std": reward_std,
                "sum_abs_advantage": sum(abs(value) for value in advantages),
                "sum_advantage_squared": sum(value * value for value in advantages),
                "advantage_abs_token_mass": sum(
                    abs(value) * token for value, token in zip(advantages, tokens)
                ),
                "advantage_squared_token_mass": sum(
                    value * value * token for value, token in zip(advantages, tokens)
                ),
                "actor_loss_per_group": None,
                "actor_loss_note": (
                    "not recoverable: rollout JSONL does not contain per-token "
                    "old/new log-probabilities; aggregate step pg_loss is retained"
                ),
                "aggregate_actor_pg_loss": training_metrics.get(step, {}).get(
                    "aggregate_actor_pg_loss"
                ),
                "aggregate_actor_entropy": training_metrics.get(step, {}).get(
                    "aggregate_actor_entropy"
                ),
                "source_length_bin": int(
                    infos[0].get("initial_normal_length_bin", -1)
                ),
                "source_frontier_role": str(
                    infos[0].get("initial_normal_frontier_role", "")
                ),
                "source_episode_id": int(
                    amr.get(
                        "source_episode_id",
                        infos[0].get(
                            "initial_normal_episode_id", infos[0].get("episode_id")
                        ),
                    )
                ),
                "candidate_id": (
                    str(amr.get("candidate_id", "")) if amr else ""
                ),
                "amr_attempt_count_before": (
                    int(amr.get("attempt_count_before", -1)) if amr else -1
                ),
                "branch_successes_json": json.dumps(successes),
                "branch_rewards_json": json.dumps(rewards),
                "branch_policy_tokens_json": json.dumps(tokens),
                "branch_advantages_json": json.dumps(advantages),
            }
            output.append(row_out)
    return output


def summarize_actor_window(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = [0] * 5
    by_type: dict[str, list[int]] = collections.defaultdict(lambda: [0] * 5)
    for row in rows:
        k = int(row["K"])
        counts[k] += 1
        by_type[str(row["group_type"])][k] += 1
    total_tokens = sum(int(row["actor_effective_tokens"]) for row in rows)
    total_adv_abs = sum(float(row["advantage_abs_token_mass"]) for row in rows)
    total_adv_sq = sum(float(row["advantage_squared_token_mass"]) for row in rows)
    return {
        "final_actor_groups": len(rows),
        "counts": counts,
        "B_actor_R_actor_D_actor_A_actor": outcome_metrics(counts),
        "actor_effective_tokens": total_tokens,
        "advantage_abs_token_mass": total_adv_abs,
        "advantage_squared_token_mass": total_adv_sq,
        "by_group_type": {
            group_type: {
                "counts": type_counts,
                **outcome_metrics(type_counts),
            }
            for group_type, type_counts in sorted(by_type.items())
        },
        "exactness": {
            "K_actor_tokens_reward_std": "exact from final rollout groups",
            "advantages": (
                "exact reconstruction of configured GRPO outcome advantage "
                "(group normalization with unbiased std and epsilon=1e-6)"
            ),
            "per_group_actor_loss": (
                "unavailable for completed steps because old/new per-token "
                "log-probabilities were not written to rollout.jsonl"
            ),
        },
    }


def write_metrics_parquet(
    bundle: pathlib.Path,
    *,
    run_dir: pathlib.Path,
    step: int,
    window_size: int,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    first_step = step - window_size + 1
    rollout_path = run_dir / "checkpoints" / "rollout.jsonl"
    rows = group_rows(
        load_rollout_rows(
            rollout_path, first_step=first_step, last_step=step
        ),
        training_metrics=training_metrics_from_logs(run_dir),
    )
    table = pa.Table.from_pylist(rows)
    target = bundle / f"metrics_{first_step}_{step}.parquet"
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    pq.write_table(table, temporary, compression="zstd")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    summary = summarize_actor_window(rows)
    atomic_write_json(bundle / f"metrics_{first_step}_{step}_summary.json", summary)
    return summary


def git_output(repo_root: pathlib.Path, *args: str) -> str:
    process = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return process.stdout


def file_inventory(checkpoint: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(checkpoint.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        rows.append(
            {
                "path": str(path.relative_to(checkpoint)),
                "size_bytes": stat.st_size,
                "inode": stat.st_ino,
                "hardlink_count": stat.st_nlink,
            }
        )
    return rows


def environment_report() -> dict[str, Any]:
    packages = {}
    for name in (
        "torch",
        "transformers",
        "vllm",
        "verl",
        "ray",
        "numpy",
        "pyarrow",
        "hydra-core",
        "omegaconf",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "world_size": 2,
        "rank_mapping": {
            "actor_rank_0": "CUDA_VISIBLE_DEVICES local GPU 0 = physical GPU 2",
            "actor_rank_1": "CUDA_VISIBLE_DEVICES local GPU 1 = physical GPU 3",
            "training_habitat": "physical GPUs 0,1; separate deterministic service",
        },
    }


def metric_rank(metrics: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(metrics["sr"]),
        float(metrics["spl"]),
        -float(metrics["distance_to_goal"]),
    )


def wait_and_mark_selection(
    *,
    fork_root: pathlib.Path,
    eval_root: pathlib.Path,
    current_step: int,
    reference_step: int,
    wait_seconds: int,
    poll_seconds: int,
) -> None:
    deadline = time.monotonic() + max(wait_seconds, 0)
    current_path = eval_root / f"step{current_step}" / "metrics.json"
    reference_path = eval_root / f"step{reference_step}" / "metrics.json"
    while not (current_path.is_file() and reference_path.is_file()):
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "official selection metrics did not appear: "
                f"{current_path}, {reference_path}"
            )
        print(
            "[fork archive] checkpoint protected; waiting for official-500 "
            f"selection metrics at step {current_step}",
            flush=True,
        )
        time.sleep(max(poll_seconds, 1))

    current = json.loads(current_path.read_text())
    reference = json.loads(reference_path.read_text())
    selected_step = (
        current_step
        if metric_rank(current) > metric_rank(reference)
        else reference_step
    )
    selected_bundle = fork_root / f"global_step_{selected_step}_fork"
    if not (selected_bundle / "ARCHIVE_COMPLETE.json").is_file():
        raise RuntimeError(
            f"selected fork bundle is not complete: {selected_bundle}"
        )
    record = {
        "selection_protocol": (
            "official ActiveVLN fixed 500 unseen; lexicographic "
            "(SR, SPL, -distance_to_goal)"
        ),
        "reference_step": reference_step,
        "reference_metrics": reference,
        "current_step": current_step,
        "current_metrics": current,
        "selected_step": selected_step,
        "selected_bundle": str(selected_bundle),
        "selected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(fork_root / "selection.json", record)
    temporary_link = fork_root / f".selected_fork.tmp.{os.getpid()}"
    try:
        temporary_link.unlink()
    except FileNotFoundError:
        pass
    temporary_link.symlink_to(selected_bundle.name, target_is_directory=True)
    os.replace(temporary_link, fork_root / "selected_fork")
    print(json.dumps(record, sort_keys=True), flush=True)


def write_reproducibility(
    bundle: pathlib.Path,
    *,
    args: argparse.Namespace,
    checkpoint: pathlib.Path,
    rank_report: dict[str, Any],
    actor_summary: dict[str, Any],
) -> None:
    repo_root = args.repo_root.resolve()
    stage_log = find_stage_log(args.run_dir, args.step)
    resolved_config = extract_config_from_log(stage_log) if stage_log else None
    config_record = {
        "checkpoint_step": args.step,
        "resolved_hydra_config": resolved_config,
        "resolved_config_extraction_source": str(stage_log) if stage_log else None,
        "base_config": str(
            repo_root / "examples/vlnce/train_vlnce_official_2gpu_h800.yaml"
        ),
        "controller": str(
            repo_root / "scripts/run_activevln_counterfactual_rbs350_controller.sh"
        ),
        "stage_launcher": str(
            repo_root / "scripts/run_activevln_counterfactual_rbs_grpo.sh"
        ),
        "run_manifest": str(args.run_dir / "run_manifest.txt"),
    }
    try:
        import yaml

        config_payload = yaml.safe_dump(
            config_record, sort_keys=False, allow_unicode=True
        )
    except Exception:
        config_payload = json.dumps(config_record, indent=2, sort_keys=True) + "\n"
    atomic_write_text(bundle / "config.yaml", config_payload)

    commit = git_output(repo_root, "rev-parse", "HEAD").strip()
    atomic_write_text(bundle / "git_commit.txt", commit + "\n")
    atomic_write_text(bundle / "git_status.txt", git_output(repo_root, "status", "--short"))
    atomic_write_text(bundle / "git_diff.patch", git_output(repo_root, "diff", "--binary"))

    fixed_code_files = [
        repo_root / "scripts/run_activevln_length_dual_frontier350_controller.sh",
        repo_root / "scripts/run_activevln_counterfactual_rbs350_controller.sh",
        repo_root / "scripts/run_activevln_counterfactual_rbs_grpo.sh",
        repo_root / "examples/vlnce/train_vlnce_official_2gpu_h800.yaml",
        repo_root / "examples/vlnce/start_server_h800.sh",
        repo_root / "eval/vlnce/eval_vlnce.py",
        repo_root / "verl/trainer/ppo/ray_trainer.py",
        repo_root / "verl/trainer/ppo/metric_utils.py",
        repo_root / "verl/workers/actor/dp_actor.py",
        repo_root / "verl/workers/agent/parallel_env_vlnce.py",
        repo_root / "verl/workers/agent/rbs_mask.py",
        repo_root
        / "verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py",
        repo_root / "vlnce_server/client.py",
        repo_root / "vlnce_server/env.py",
        repo_root / "vlnce_server/env_config.py",
        repo_root / "vlnce_server/replay.py",
        repo_root / "vlnce_server/server.py",
        repo_root / "vlnce_server/service.py",
        repo_root / "vlnce_server/config/server_h800.yaml",
        repo_root
        / "vlnce_server/VLN_CE/vlnce_baselines/config/r2r_baselines/activevln_r2r_test.yaml",
    ]
    code_files = sorted(
        {
            *fixed_code_files,
            *repo_root.glob("tools/rbs/*.py"),
        }
    )
    data_files = [
        args.train_parquet,
        args.val_parquet,
        args.train_gt,
        args.train_episodes,
    ]
    source_files = [*code_files, *data_files]
    checksum_rows = []
    for path in source_files:
        if not path.is_file():
            raise RuntimeError(f"reproducibility input is missing: {path}")
        checksum_rows.append(f"{file_sha256(path)}  {path}")
    atomic_write_text(bundle / "checksums.sha256", "\n".join(checksum_rows) + "\n")
    source_snapshot = bundle / "source_snapshot"
    for path in code_files:
        relative = path.resolve().relative_to(repo_root)
        atomic_write_bytes(source_snapshot / relative, path.read_bytes())
    run_manifest = args.run_dir / "run_manifest.txt"
    if run_manifest.is_file():
        atomic_write_bytes(bundle / "run_manifest.txt", run_manifest.read_bytes())
    atomic_write_json(bundle / "environment.json", environment_report())
    atomic_write_json(
        bundle / "checkpoint_inventory.json", file_inventory(checkpoint)
    )

    frontier = torch.load(
        checkpoint / "length_frontier.pt",
        map_location="cpu",
        weights_only=False,
    )
    dataloader = torch.load(
        checkpoint / "data.pt", map_location="cpu", weights_only=False
    )
    coverage = {
        "checkpoint_step": args.step,
        "checkpoint_boundary": (
            "saved after the completed optimizer update and before the next "
            "batch; no partial gradient-accumulation state exists"
        ),
        "model_optimizer": {
            "actor_model_shards": args.world_size,
            "optimizer_shards": args.world_size,
            "optimizer_kind": "Adam/AdamW state as configured in optimizer shards",
            "lr_scheduler": "embedded per rank in actor extra_state",
            "amp_grad_scaler": (
                "not applicable: this run uses BF16 FSDP and no GradScaler "
                "object exists in the actor implementation"
            ),
            "global_optimizer_step": args.step,
            "ppo_runtime": (
                "checkpoint is between GRPO batches; old log-probs, responses, "
                "advantages and gradients are batch-local and no batch is pending"
            ),
        },
        "rank_state": rank_report,
        "dataloader_sampler": {
            "driver_state_keys": sorted(map(str, dataloader.keys()))
            if isinstance(dataloader, dict)
            else [type(dataloader).__name__],
            "state_file": "sampler_state_driver.pt",
            "note": "StatefulDataLoader is driver-owned, not independently rank-owned.",
        },
        "length_frontier": {
            "schema_version": frontier.get("schema_version"),
            "state_keys": sorted(frontier),
            "frontier_slots": frontier.get("frontier_slots"),
            "bin_queue_lengths": [
                len(queue) for queue in frontier.get("bin_queues", [])
            ],
            "bin_cycles": frontier.get("bin_cycles"),
            "bin_visit_counts": frontier.get("bin_visit_counts"),
            "rolling_window_steps": len(frontier.get("window_steps", [])),
            "rng_present": "rng_state" in frontier,
            "state_file": "frontier_state_driver.pt",
        },
        "habitat_environment_rng": {
            "separate_rng_state_file": None,
            "reason": (
                "checkpoint is at an episode/batch boundary; no live Habitat "
                "episode is resumed. VLNCEEnv.reset reloads the recorded initial "
                "simulator state, and ParallelVlnceEnv passes fixed seed=42 to "
                "reused actors. The current reset implementation does not consume "
                "that seed for an additional stochastic transition."
            ),
        },
        "rollout_sampler_rng": {
            "policy_rank_rng": "rng_state_rank_*.pt",
            "vllm_engine": (
                "the rollout engine is recreated at each 50-step stage with "
                "actor_rollout_ref.rollout.seed=2026; no live engine continues "
                "across this fork boundary"
            ),
        },
        "actor_exposure": actor_summary,
        "known_limit": (
            "per-group PPO actor loss cannot be recovered retroactively because "
            "rollout.jsonl does not store old/new token log-probabilities; exact "
            "step-level pg_loss and reconstructed GRPO advantages are retained"
        ),
    }
    atomic_write_json(bundle / "state_coverage.json", coverage)
    readme = f"""# ActiveVLN step {args.step} fork bundle

This bundle is a resume-grade checkpoint captured at a completed optimizer
boundary. `checkpoint/` contains the original full checkpoint as hard links;
`model_optimizer` points to its actor/model/optimizer tree.

- `rng_state_rank_*.pt`: Python, NumPy, torch CPU and rank-local CUDA RNG.
- `sampler_state_driver.pt`: StatefulDataLoader state.
- `frontier_state_driver.pt`: full Length-Frontier queues/posterior/window/RNG.
- `amr_state_rank_*.pt`: complete rank-local AMR buffers/posterior/RNG.
- `metrics_{args.step - args.window_size + 1}_{args.step}.parquet`: final actor
  group exposure for the preceding {args.window_size} optimizer steps.
- `state_coverage.json`: exact coverage and explicitly documented limitations.
- `config.yaml`, Git state, environment metadata and input hashes: reproduction
  record.

Do not resume from `actor/huggingface` alone. Resume from `checkpoint/`.
"""
    atomic_write_text(bundle / "README.md", readme)


def main() -> None:
    args = parse_args()
    if args.step <= 0 or args.window_size <= 0 or args.step < args.window_size:
        raise ValueError("step/window-size are invalid")
    args.run_dir = require_personal_path(args.run_dir)
    args.output = require_personal_path(args.output)
    args.repo_root = require_personal_path(args.repo_root)
    for name in ("train_parquet", "val_parquet", "train_gt", "train_episodes"):
        setattr(args, name, require_personal_path(getattr(args, name)))
    if args.eval_root is not None:
        args.eval_root = require_personal_path(args.eval_root)
        if args.reference_step is None:
            raise ValueError("--eval-root requires --reference-step")
    elif args.reference_step is not None or args.selection_wait_seconds:
        raise ValueError(
            "--reference-step/--selection-wait-seconds require --eval-root"
        )

    checkpoint = args.run_dir / "checkpoints" / f"global_step_{args.step}"
    wait_for_checkpoint(
        checkpoint,
        step=args.step,
        world_size=args.world_size,
        wait_seconds=args.wait_seconds,
        poll_seconds=args.poll_seconds,
    )
    hardlink_checkpoint(checkpoint, args.output)
    bundle_checkpoint = args.output / "checkpoint"
    ready, reason = checkpoint_ready(
        bundle_checkpoint, args.step, args.world_size
    )
    if not ready:
        raise RuntimeError(f"protected checkpoint failed validation: {reason}")
    rank_report = expose_state_sidecars(
        args.output, step=args.step, world_size=args.world_size
    )
    actor_summary = write_metrics_parquet(
        args.output,
        run_dir=args.run_dir,
        step=args.step,
        window_size=args.window_size,
    )
    write_reproducibility(
        args.output,
        args=args,
        checkpoint=bundle_checkpoint,
        rank_report=rank_report,
        actor_summary=actor_summary,
    )
    atomic_write_json(
        args.output / "ARCHIVE_COMPLETE.json",
        {
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "step": args.step,
            "source_checkpoint": str(checkpoint),
            "bundle": str(args.output),
            "validated": True,
        },
    )
    print(json.dumps({"bundle": str(args.output), "step": args.step, "status": "complete"}))
    if args.eval_root is not None:
        wait_and_mark_selection(
            fork_root=args.output.parent,
            eval_root=args.eval_root,
            current_step=args.step,
            reference_step=args.reference_step,
            wait_seconds=args.selection_wait_seconds,
            poll_seconds=args.poll_seconds,
        )


if __name__ == "__main__":
    main()
