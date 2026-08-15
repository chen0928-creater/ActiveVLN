"""Causal randomized action-branch credit for ActiveVLN.

The helpers in this module deliberately contain no simulator or vLLM code.
Branch decisions are made before rollout, and hierarchical credit is computed
from three independent roots plus one same-state sibling.  An official-style
all-zero retry is represented as four independent roots.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random
from typing import Iterable, Mapping

import numpy as np
import torch

from verl import DataProto


@dataclass(frozen=True)
class BranchPlan:
    tree_id: int
    stratum: int
    target_turn: int
    propensity: float


def _stable_seed(*parts: object) -> int:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7FFFFFFF


def make_branch_plan(
    *,
    base_seed: int,
    global_step: int,
    prompt_index: int,
    tree_id: int,
    max_turns: int,
    reachable_turns: int | None = None,
) -> BranchPlan:
    """Precommit one length-calibrated, uniformly stratified branch turn.

    ``reachable_turns`` must be computed from information available before the
    rollout (for VLN we use a conservative fraction of GT action length).  No
    realized trajectory length, reward, sampled action, or future observation
    is used.  When fewer than three turns are eligible, the number of strata is
    reduced explicitly and the recorded propensity remains exact.
    """

    if int(max_turns) < 3:
        raise ValueError("Causal-RACT requires max_turns >= 3")
    if int(tree_id) < 0:
        raise ValueError("tree_id must be non-negative")
    eligible_turns = int(max_turns)
    if reachable_turns is not None:
        eligible_turns = min(eligible_turns, max(1, int(reachable_turns)))
    turns = list(range(eligible_turns))
    num_strata = min(3, len(turns))
    strata = [list(chunk) for chunk in np.array_split(turns, num_strata)]
    rng = random.Random(
        _stable_seed("ract-plan", base_seed, global_step, prompt_index, tree_id)
    )
    stratum = rng.randrange(num_strata)
    target_turn = strata[stratum][rng.randrange(len(strata[stratum]))]
    propensity = (1.0 / num_strata) * (1.0 / len(strata[stratum]))
    return BranchPlan(
        tree_id=int(tree_id),
        stratum=int(stratum),
        target_turn=int(target_turn),
        propensity=float(propensity),
    )


def make_rollout_seed(
    *,
    base_seed: int,
    global_step: int,
    prompt_index: int,
    tree_id: int,
    child_id: int,
    turn: int,
) -> int:
    """Return a deterministic, distinct seed for one generated action chunk."""

    if int(tree_id) < 0 or int(child_id) not in (0, 1):
        raise ValueError("invalid Causal-RACT tree/child identity")
    return _stable_seed(
        "ract-decode",
        base_seed,
        global_step,
        prompt_index,
        tree_id,
        child_id,
        turn,
    )


class FrozenRewardScale:
    """Previous-window global raw-return scale.

    Observations from the active window never change ``scale``.  At an exact
    window boundary they are used to freeze the scale for the *next* window.
    This prevents current tree outcomes from rescaling their own advantages.
    """

    def __init__(
        self,
        *,
        window_steps: int = 20,
        min_scale: float = 1.0,
        initial_scale: float = 7.5,
    ) -> None:
        if int(window_steps) <= 0:
            raise ValueError("window_steps must be positive")
        if not math.isfinite(float(min_scale)) or float(min_scale) <= 0:
            raise ValueError("min_scale must be finite and positive")
        if not math.isfinite(float(initial_scale)) or float(initial_scale) <= 0:
            raise ValueError("initial_scale must be finite and positive")
        self.window_steps = int(window_steps)
        self.min_scale = float(min_scale)
        self.scale = max(float(initial_scale), self.min_scale)
        self._window_start_step: int | None = None
        self._observations: list[float] = []

    def observe(self, values: Iterable[float], *, step: int) -> bool:
        step = int(step)
        finite_values = [float(value) for value in values if math.isfinite(float(value))]
        if self._window_start_step is None:
            self._window_start_step = step
        if step < self._window_start_step:
            raise ValueError("reward-scale steps must be monotonic")
        self._observations.extend(finite_values)
        completed = (step - self._window_start_step + 1) >= self.window_steps
        if completed:
            if len(self._observations) >= 2:
                std = float(np.std(self._observations, ddof=1))
                if math.isfinite(std):
                    self.scale = max(std, self.min_scale)
            self._observations = []
            self._window_start_step = step + 1
        return completed

    def state_dict(self) -> dict:
        return {
            "window_steps": self.window_steps,
            "min_scale": self.min_scale,
            "scale": self.scale,
            "window_start_step": self._window_start_step,
            "observations": list(self._observations),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if int(state["window_steps"]) != self.window_steps:
            raise RuntimeError("Causal-RACT reward-scale window changed on resume")
        if float(state["min_scale"]) != self.min_scale:
            raise RuntimeError("Causal-RACT min reward scale changed on resume")
        scale = float(state["scale"])
        if not math.isfinite(scale) or scale < self.min_scale:
            raise RuntimeError("invalid Causal-RACT reward scale in checkpoint")
        observations = [float(value) for value in state.get("observations", [])]
        if not all(math.isfinite(value) for value in observations):
            raise RuntimeError("non-finite Causal-RACT reward-scale history")
        self.scale = scale
        raw_start = state.get("window_start_step")
        self._window_start_step = None if raw_start is None else int(raw_start)
        self._observations = observations


def compute_causal_ract_advantage(
    data: DataProto,
    *,
    reward_scale: float,
    epsilon: float = 1.0e-6,
) -> tuple[DataProto, dict[str, float], list[float]]:
    """Fill disjoint prefix and same-state sibling LOO token advantages."""

    required = {
        "token_level_rewards",
        "ract_prefix_mask",
        "ract_cf_mask",
        "ract_tree_id",
        "ract_child_id",
        "ract_valid",
        "ract_branch_reached",
    }
    missing = required - set(data.batch.keys())
    if missing:
        raise KeyError(f"Causal-RACT rollout is missing tensors: {sorted(missing)}")
    if not math.isfinite(float(reward_scale)) or float(reward_scale) <= 0:
        raise ValueError("reward_scale must be finite and positive")

    rewards = data.batch["token_level_rewards"]
    response_length = rewards.shape[-1]
    prefix_mask = data.batch["ract_prefix_mask"][:, -response_length:].bool()
    cf_mask = data.batch["ract_cf_mask"][:, -response_length:].bool()
    if torch.any(prefix_mask & cf_mask):
        raise RuntimeError("Causal-RACT prefix and counterfactual masks overlap")
    action_mask = data.batch.get("loss_mask", data.batch.get("action_mask"))
    if action_mask is None:
        raise KeyError("Causal-RACT requires loss_mask or action_mask")
    action_mask = action_mask[:, -response_length:].bool()
    if torch.any((prefix_mask | cf_mask) & ~action_mask):
        raise RuntimeError("Causal-RACT credit mask includes non-actor tokens")

    tree_ids = data.batch["ract_tree_id"].reshape(-1).to(torch.int64)
    child_ids = data.batch["ract_child_id"].reshape(-1).to(torch.int64)
    valid = data.batch["ract_valid"].reshape(-1).bool()
    reached = data.batch["ract_branch_reached"].reshape(-1).bool()
    scores = rewards.sum(dim=-1)
    advantages = torch.zeros_like(rewards)
    uids = np.asarray(data.non_tensor_batch["uid"], dtype=object)
    uid_to_indices: dict[object, list[int]] = {}
    for row, uid in enumerate(uids.tolist()):
        uid_to_indices.setdefault(uid, []).append(row)

    prefix_values: list[float] = []
    cf_values: list[float] = []
    valid_scores: list[float] = []
    reached_trees = 0
    early_terminal_trees = 0
    sibling_mixed_trees = 0
    sibling_reward_gaps: list[float] = []
    valid_successes = 0
    valid_outcomes = 0
    task_success = (
        data.batch["task_success"] if "task_success" in data.batch else None
    )
    if task_success is not None:
        task_success = task_success.reshape(-1).bool()
    scale = float(reward_scale) + float(epsilon)

    with torch.no_grad():
        for uid, indices in uid_to_indices.items():
            if len(indices) != 4:
                raise RuntimeError(
                    f"Causal-RACT requires four rows per prompt, uid={uid!r} has {len(indices)}"
                )
            rows_by_tree: dict[int, dict[int, int]] = {}
            for row in indices:
                tree = int(tree_ids[row].item())
                child = int(child_ids[row].item())
                if tree < 0 or child not in (0, 1):
                    raise RuntimeError("invalid Causal-RACT tree/child identity")
                rows_by_tree.setdefault(tree, {})
                if child in rows_by_tree[tree]:
                    raise RuntimeError("duplicate Causal-RACT tree/child identity")
                rows_by_tree[tree][child] = row
            if len(rows_by_tree) not in (3, 4):
                raise RuntimeError(
                    "Causal-RACT requires 3 roots + 1 sibling or 4 retry roots"
                )
            branched_trees = [
                tree for tree, children in rows_by_tree.items()
                if set(children) == {0, 1}
            ]
            ordinary_trees = [
                tree for tree, children in rows_by_tree.items()
                if set(children) == {0}
            ]
            is_ract_group = len(rows_by_tree) == 3
            is_retry_group = len(rows_by_tree) == 4
            if is_ract_group and (
                len(branched_trees) != 1 or len(ordinary_trees) != 2
            ):
                raise RuntimeError("invalid Causal-RACT 3+1 group")
            if is_retry_group and (
                branched_trees or len(ordinary_trees) != 4
            ):
                raise RuntimeError("invalid Causal-RACT four-root retry group")

            tree_returns: dict[int, torch.Tensor] = {}
            for tree, children in rows_by_tree.items():
                owner = children[0]
                if set(children) == {0}:
                    if bool(reached[owner].item()) or not bool(valid[owner].item()):
                        raise RuntimeError("ordinary root has invalid RACT flags")
                    if torch.any(cf_mask[owner]):
                        raise RuntimeError("ordinary root contains CF credit")
                    tree_returns[tree] = scores[owner]
                    valid_scores.append(float(scores[owner].item()))
                    if task_success is not None:
                        valid_successes += int(task_success[owner].item())
                        valid_outcomes += 1
                    continue

                shadow = children[1]
                tree_reached = bool(reached[owner].item())
                if bool(reached[shadow].item()) != tree_reached:
                    raise RuntimeError("siblings disagree on branch_reached")
                expected_valid = {owner, shadow} if tree_reached else {owner}
                actual_valid = {
                    row for row in children.values() if bool(valid[row].item())
                }
                if actual_valid != expected_valid:
                    raise RuntimeError("Causal-RACT valid-row contract was violated")
                if tree_reached:
                    reached_trees += 1
                    tree_returns[tree] = (scores[owner] + scores[shadow]) / 2.0
                    owner_cf = (scores[owner] - scores[shadow]) / scale
                    shadow_cf = -owner_cf
                    advantages[owner] += owner_cf * cf_mask[owner]
                    advantages[shadow] += shadow_cf * cf_mask[shadow]
                    cf_values.extend([float(owner_cf.item()), float(shadow_cf.item())])
                    valid_scores.extend([float(scores[owner].item()), float(scores[shadow].item())])
                    sibling_reward_gaps.append(
                        abs(float(scores[owner].item() - scores[shadow].item()))
                    )
                    if task_success is not None:
                        owner_success = bool(task_success[owner].item())
                        shadow_success = bool(task_success[shadow].item())
                        sibling_mixed_trees += int(owner_success != shadow_success)
                        valid_successes += int(owner_success) + int(shadow_success)
                        valid_outcomes += 2
                else:
                    early_terminal_trees += 1
                    if torch.any(cf_mask[owner]) or torch.any(prefix_mask[shadow]) or torch.any(cf_mask[shadow]):
                        raise RuntimeError("unbranched tree contains counterfactual/shadow credit")
                    tree_returns[tree] = scores[owner]
                    valid_scores.append(float(scores[owner].item()))
                    if task_success is not None:
                        valid_successes += int(task_success[owner].item())
                        valid_outcomes += 1

            if len(tree_returns) < 2:
                raise RuntimeError("Causal-RACT prefix LOO needs at least two roots")
            for tree, tree_return in tree_returns.items():
                peer_returns = [
                    value for peer_tree, value in tree_returns.items()
                    if peer_tree != tree
                ]
                pre = (tree_return - torch.stack(peer_returns).mean()) / scale
                owner = rows_by_tree[tree][0]
                advantages[owner] += pre * prefix_mask[owner]
                prefix_values.append(float(pre.item()))

    data.batch["advantages"] = advantages
    data.batch["returns"] = advantages.clone()
    data.batch["response_mask"] = action_mask.to(rewards.dtype)
    metrics = {
        "ract/reward_scale": float(reward_scale),
        "ract/branch_reached_rate": reached_trees / max(1, reached_trees + early_terminal_trees),
        "ract/prefix_adv_abs_mean": float(np.mean(np.abs(prefix_values))) if prefix_values else 0.0,
        "ract/cf_adv_abs_mean": float(np.mean(np.abs(cf_values))) if cf_values else 0.0,
        "ract/prefix_actor_tokens": float(prefix_mask.sum().item()),
        "ract/cf_actor_tokens": float(cf_mask.sum().item()),
        "ract/valid_returns": float(len(valid_scores)),
        "ract/sibling_mixed_rate": sibling_mixed_trees / max(1, reached_trees),
        "ract/sibling_reward_abs_gap_mean": float(np.mean(sibling_reward_gaps)) if sibling_reward_gaps else 0.0,
        "ract/valid_task_success_rate": valid_successes / max(1, valid_outcomes),
        "ract/valid_outcomes_per_group": len(valid_scores) / max(1, len(uid_to_indices)),
    }
    return data, metrics, valid_scores


def causal_ract_evidence_rows(data: DataProto, *, step: int) -> list[dict]:
    """Build compact, JSON-serializable rows for later mechanism analysis."""

    response_length = data.batch["token_level_rewards"].shape[-1]
    prefix = data.batch["ract_prefix_mask"][:, -response_length:].bool()
    cf = data.batch["ract_cf_mask"][:, -response_length:].bool()
    rewards = data.batch["token_level_rewards"].sum(dim=-1)
    advantages = data.batch["advantages"]
    old_log_probs = data.batch.get("old_log_probs")
    successes = data.batch["task_success"] if "task_success" in data.batch else None
    infos = data.non_tensor_batch.get("info")
    uids = data.non_tensor_batch.get("uid")

    def scalar(name: str, row: int, default=0.0):
        tensor = data.batch.get(name)
        if tensor is None:
            return default
        return tensor[row].reshape(-1)[0].detach().cpu().item()

    def masked_mean(tensor: torch.Tensor | None, mask: torch.Tensor) -> float:
        if tensor is None or not torch.any(mask):
            return 0.0
        return float(tensor[mask].mean().detach().cpu().item())

    rows = []
    for row in range(rewards.shape[0]):
        info = dict(infos[row]) if infos is not None else {}
        trajectory = []
        for turn, record in enumerate(info.get("gen_traj", [])):
            distance_to_goal = float(record.get("distance_to_goal", math.nan))
            trajectory.append(
                {
                    "turn": int(turn),
                    "response": str(record.get("response", "")),
                    "actions": [
                        str(action)
                        for action in record.get("extracted_actions", [])
                    ],
                    "reward": float(record.get("reward", 0.0)),
                    "done": bool(record.get("done", False)),
                    "task_success": bool(record.get("task_success", False)),
                    "distance_to_goal": (
                        distance_to_goal
                        if math.isfinite(distance_to_goal)
                        else None
                    ),
                }
            )
        rows.append(
            {
                "step": int(step),
                "uid": str(uids[row]) if uids is not None else "",
                "episode_id": (
                    int(info["initial_normal_episode_id"])
                    if info.get("initial_normal_episode_id") is not None
                    else None
                ),
                "split": str(info.get("split", info.get("data_source", ""))),
                "tree_id": int(scalar("ract_tree_id", row, -1)),
                "child_id": int(scalar("ract_child_id", row, -1)),
                "branch_stratum": int(
                    scalar("ract_branch_stratum", row, -1)
                ),
                "branch_target_turn": int(
                    scalar("ract_branch_target_turn", row, -1)
                ),
                "branch_propensity": float(
                    scalar("ract_branch_propensity", row, 0.0)
                ),
                "branch_reached": bool(
                    scalar("ract_branch_reached", row, False)
                ),
                "valid": bool(scalar("ract_valid", row, False)),
                "task_success": bool(
                    successes[row].reshape(-1)[0].item()
                    if successes is not None
                    else False
                ),
                "raw_return": float(rewards[row].detach().cpu().item()),
                "prefix_tokens": int(prefix[row].sum().item()),
                "cf_tokens": int(cf[row].sum().item()),
                "prefix_advantage": masked_mean(
                    advantages[row], prefix[row]
                ),
                "cf_advantage": masked_mean(advantages[row], cf[row]),
                "prefix_old_logprob": masked_mean(
                    old_log_probs[row] if old_log_probs is not None else None,
                    prefix[row],
                ),
                "cf_old_logprob": masked_mean(
                    old_log_probs[row] if old_log_probs is not None else None,
                    cf[row],
                ),
                "entropy_mean": float(
                    scalar("ract_entropy_mean", row, 0.0)
                ),
                "decoded_tokens": int(
                    scalar("ract_decoded_tokens", row, 0)
                ),
                "context_tokens": int(
                    scalar("ract_context_tokens", row, 0)
                ),
                "simulator_actions": int(
                    scalar("ract_simulator_actions", row, 0)
                ),
                "decode_seconds": float(
                    scalar("ract_decode_seconds", row, 0.0)
                ),
                "env_seconds": float(
                    scalar("ract_env_seconds", row, 0.0)
                ),
                "physical_state_key": str(
                    info.get("ract_physical_state_key", "")
                ),
                "policy_context_hash": str(
                    info.get("ract_policy_context_hash", "")
                ),
                "decode_seed_trace": [
                    int(seed) for seed in info.get("ract_decode_seed_trace", [])
                ],
                "trajectory": trajectory,
            }
        )
    return rows
