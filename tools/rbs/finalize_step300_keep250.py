#!/usr/bin/env python3
"""Stop an ActiveVLN controller after step-300 eval and retain only step 250.

This is an experiment-specific safety guard.  It waits for a complete official
500-episode step-300 metric file, terminates the exact validated controller,
restores the protected step-250 checkpoint path if controller pruning removed
it, and deletes only the explicitly named step-300 checkpoint/fork trees.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import time
from typing import Any


PERSONAL_ROOT = pathlib.Path("/userdata/chenkq").resolve()
CONTROLLER_BASENAME = "run_activevln_counterfactual_rbs350_controller.sh"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=pathlib.Path)
    parser.add_argument("--eval-root", required=True, type=pathlib.Path)
    parser.add_argument("--controller-pid", required=True, type=int)
    parser.add_argument("--wait-seconds", type=int, default=86400)
    parser.add_argument("--poll-seconds", type=float, default=0.2)
    parser.add_argument("--controller-exit-seconds", type=int, default=300)
    return parser.parse_args()


def personal_path(path: pathlib.Path) -> pathlib.Path:
    resolved = path.resolve()
    if resolved != PERSONAL_ROOT and PERSONAL_ROOT not in resolved.parents:
        raise RuntimeError(f"refusing path outside {PERSONAL_ROOT}: {resolved}")
    return resolved


def atomic_write_bytes(path: pathlib.Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: pathlib.Path, value: Any) -> None:
    atomic_write_bytes(
        path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    )


def wait_for_official_metrics(
    path: pathlib.Path, *, wait_seconds: int, poll_seconds: float
) -> dict[str, Any]:
    deadline = time.monotonic() + wait_seconds
    last_error = "file absent"
    while time.monotonic() < deadline:
        try:
            metrics = json.loads(path.read_text())
            if int(metrics.get("episodes", -1)) != 500:
                last_error = f"episodes={metrics.get('episodes')}"
            elif not all(
                key in metrics
                for key in ("sr", "spl", "osr", "distance_to_goal")
            ):
                last_error = "required metric key absent"
            else:
                return metrics
        except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
            last_error = str(exc)
        time.sleep(max(poll_seconds, 0.05))
    raise RuntimeError(
        f"step-300 official metrics did not become complete: {path}: {last_error}"
    )


def proc_state(pid: int) -> str | None:
    status = pathlib.Path(f"/proc/{pid}/status")
    try:
        for line in status.read_text().splitlines():
            if line.startswith("State:"):
                return line.split()[1]
    except FileNotFoundError:
        return None
    return "?"


def validated_controller_cmdline(pid: int) -> str:
    proc = pathlib.Path(f"/proc/{pid}")
    stat = proc.stat()
    if stat.st_uid != os.getuid():
        raise RuntimeError(f"controller PID {pid} is not owned by current user")
    cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
    if CONTROLLER_BASENAME not in cmdline:
        raise RuntimeError(
            f"PID {pid} is not the expected ActiveVLN controller: {cmdline}"
        )
    return cmdline


def stop_controller(pid: int, *, wait_seconds: int) -> str:
    state = proc_state(pid)
    if state is None or state == "Z":
        return "already_exited"
    cmdline = validated_controller_cmdline(pid)
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        state = proc_state(pid)
        if state is None or state == "Z":
            return f"terminated_exact_pid:{pid}:{cmdline}"
        time.sleep(1)
    # A second graceful signal is safe for the same validated PID; never use
    # SIGKILL here because controller cleanup owns simulator/vLLM teardown.
    validated_controller_cmdline(pid)
    os.kill(pid, signal.SIGTERM)
    time.sleep(5)
    state = proc_state(pid)
    if state is not None and state != "Z":
        raise RuntimeError(
            f"controller PID {pid} did not exit after two SIGTERM signals"
        )
    return f"terminated_exact_pid_after_second_term:{pid}"


def tree_size(path: pathlib.Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file() and not item.is_symlink():
            total += item.stat().st_size
    return total


def validate_step250(path: pathlib.Path) -> None:
    required = [
        path / "data.pt",
        path / "length_frontier.pt",
        path / "actor/model_world_size_2_rank_0.pt",
        path / "actor/model_world_size_2_rank_1.pt",
        path / "actor/optim_world_size_2_rank_0.pt",
        path / "actor/optim_world_size_2_rank_1.pt",
        path / "actor/extra_state_world_size_2_rank_0.pt",
        path / "actor/extra_state_world_size_2_rank_1.pt",
        path / "actor/huggingface/config.json",
        path / "method_state/amr_rank0.pt",
        path / "method_state/amr_rank1.pt",
    ]
    missing = [
        str(item)
        for item in required
        if not item.is_file() or item.stat().st_size <= 0
    ]
    if missing:
        raise RuntimeError(f"step250 checkpoint is incomplete: {missing}")


def restore_step250_if_needed(run_dir: pathlib.Path) -> str:
    checkpoint_root = run_dir / "checkpoints"
    target = checkpoint_root / "global_step_250"
    if target.is_dir():
        validate_step250(target)
        return "original_step250_present"
    source = run_dir / "fork_snapshots/global_step_250_fork/checkpoint"
    validate_step250(source)
    temporary = checkpoint_root / f".global_step_250.restore.tmp.{os.getpid()}"
    if temporary.exists():
        raise RuntimeError(f"refusing pre-existing restore temp: {temporary}")
    shutil.copytree(source, temporary, copy_function=os.link, symlinks=True)
    validate_step250(temporary)
    os.replace(temporary, target)
    return "restored_step250_from_protected_hardlinks"


def delete_exact_step300_paths(run_dir: pathlib.Path) -> list[dict[str, Any]]:
    allowed = [
        run_dir / "checkpoints/global_step_300",
        run_dir / "fork_snapshots/global_step_300_fork",
    ]
    deleted = []
    for path in allowed:
        if not path.exists():
            deleted.append(
                {"path": str(path), "existed": False, "size_bytes": 0}
            )
            continue
        resolved = path.resolve()
        if run_dir not in resolved.parents or path.name not in {
            "global_step_300",
            "global_step_300_fork",
        }:
            raise RuntimeError(f"refusing unsafe deletion target: {resolved}")
        size = tree_size(path)
        shutil.rmtree(path)
        deleted.append(
            {"path": str(path), "existed": True, "size_bytes": size}
        )
    return deleted


def reset_best_to_step250(
    run_dir: pathlib.Path, eval_root: pathlib.Path
) -> dict[str, Any]:
    checkpoint_root = run_dir / "checkpoints"
    metrics = json.loads((eval_root / "step250/metrics.json").read_text())
    if int(metrics.get("episodes", -1)) != 500:
        raise RuntimeError("step250 reference metrics are not the official 500")
    best = {
        "step": 250,
        "protocol": "official ActiveVLN eval_vlnce.py",
        "episode_ids": str(
            eval_root / "r2r_val_unseen_seed2026_500_episode_ids.json"
        ),
        "metrics": metrics,
        "retention_policy": (
            "step250 fixed fork reference; step300 retained as metrics only"
        ),
    }
    atomic_write_json(checkpoint_root / "best_official500.json", best)
    temporary_link = checkpoint_root / f".best_checkpoint.tmp.{os.getpid()}"
    try:
        temporary_link.unlink()
    except FileNotFoundError:
        pass
    temporary_link.symlink_to("global_step_250", target_is_directory=True)
    os.replace(temporary_link, checkpoint_root / "best_checkpoint")
    atomic_write_bytes(
        checkpoint_root / "latest_checkpointed_iteration.txt", b"250"
    )
    return best


def main() -> None:
    args = parse_args()
    run_dir = personal_path(args.run_dir)
    eval_root = personal_path(args.eval_root)
    metrics_path = eval_root / "step300/metrics.json"
    metrics300 = wait_for_official_metrics(
        metrics_path,
        wait_seconds=args.wait_seconds,
        poll_seconds=args.poll_seconds,
    )

    fork_root = run_dir / "fork_snapshots"
    atomic_write_json(
        fork_root / "step300_official500_metrics.json", metrics300
    )
    stop_result = stop_controller(
        args.controller_pid, wait_seconds=args.controller_exit_seconds
    )
    restore_result = restore_step250_if_needed(run_dir)
    deletion = delete_exact_step300_paths(run_dir)
    best = reset_best_to_step250(run_dir, eval_root)
    record = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "retain full step250; retain step300 official500 metrics only",
        "step300_metrics": metrics300,
        "step300_metrics_source": str(metrics_path),
        "controller_stop": stop_result,
        "step250_restore": restore_result,
        "deleted": deletion,
        "best_state": best,
    }
    atomic_write_json(fork_root / "KEEP_STEP250_FINALIZED.json", record)
    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
