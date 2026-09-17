"""Current-G4 residual credit redistribution with an optional lagged upper cap.

Empirical binary contrasts are fitted sequentially to the remaining task
advantage. Balance shrinkage is NOT a confidence bound or an unbiased policy
gradient guarantee. The exact identity is trajectory-level, not token-mass
conservation: A_task = residual + sum(components).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict

import torch

from verl.trainer.ppo.risk_set_flow import _actor_spans, _event_map, _terminal_event_map


SCHEMA = "activevln.residual_credit.v1"


@torch.no_grad()
def redistribute_group(task, mask, edges, *, shrinkage=True):
    """Pure CPU G4 estimator. Edges contain risk, transition and token spans.

    A span is a list of [start,end) actor intervals for one sibling. If a
    physical transition has no separable policy decision (two events in one
    chunk), suppress that entire edge's fit, not just its inconvenient row.
    Fail loudly on overlapping/invalid spans rather than averaging credits.
    """
    task = torch.as_tensor(task).detach().to(device="cpu", dtype=torch.float64)
    mask = torch.as_tensor(mask).detach().to(device="cpu", dtype=torch.bool)
    if task.shape != (4,) or mask.ndim != 2 or mask.shape[0] != 4:
        raise ValueError("residual credit requires one complete current G4")
    if not torch.isfinite(task).all():
        raise ValueError("nonfinite task advantage")
    residual = task.clone()
    owner = torch.full(mask.shape, -1, dtype=torch.long)
    components, evidence = [], []
    for ei, edge in enumerate(edges):
        risk = torch.as_tensor(edge["risk"], dtype=torch.bool)
        transition = torch.as_tensor(edge["transition"], dtype=torch.bool)
        if risk.shape != (4,) or transition.shape != (4,) or (transition & ~risk).any():
            raise ValueError("invalid residual risk/transition")
        if len(edge["spans"]) != 4:
            raise ValueError("edge must supply spans for all four siblings")
        supported = True
        for i, intervals in enumerate(edge["spans"]):
            if intervals and not risk[i]:
                raise ValueError("non-risk sibling owns an edge")
            if risk[i] and not intervals:
                supported = False
            for start, end in intervals:
                if not 0 <= start < end <= mask.shape[1] or not mask[i, start:end].all():
                    raise ValueError("local span includes prefix/observation/padding or is out of bounds")
                if (owner[i, start:end] != -1).any():
                    raise ValueError("overlapping residual credit ownership")
                owner[i, start:end] = ei
        before = residual.clone()
        n = int(risk.sum())
        k = int(transition.sum())
        p = k / n if n else 0.0
        beta_raw = 0.0
        raw = torch.zeros(4, dtype=torch.float64)
        mixed = 0 < k < n
        if mixed and supported:
            beta_raw = float(residual[transition].mean() - residual[risk & ~transition].mean())
            raw = risk * max(beta_raw, 0.0) * (transition.double() - p)
        balance = 4 * p * (1 - p)
        beta_used = max(beta_raw, 0.)
        history = edge.get("history")
        if history is not None:
            cap = float(history["cap"])
            if not math.isfinite(cap) or cap < 0:
                raise ValueError("invalid historical beta cap")
            beta_used = min(beta_used, cap)
            delta = risk * beta_used * (transition.double() - p) * (balance if shrinkage else 1.)
        else:
            # Preserve the original disabled path, including floating-point order.
            delta = raw * (balance if shrinkage else 1.0)
        residual = residual - delta
        components.append(delta)
        var_before = float(before.var(unbiased=False))
        var_after = float(residual.var(unbiased=False))
        if var_after > var_before + 1e-10 * max(1.0, var_before):
            raise RuntimeError("residual empirical variance increased unexpectedly")
        evidence.append({
            "key": str(edge["key"]), "risk": risk.tolist(),
            "transition": transition.tolist(), "risk_count": n, "positive_count": k,
            "p": p, "balance": balance, "beta_raw": beta_raw,
            "beta_pos": max(0.0, beta_raw), "mixed": mixed,
            "beta_used_before_balance": beta_used,
            "history_key": edge.get("history_key"), "history": history,
            "supported": supported, "skip_reason": "unseparable_action_chunk" if not supported else "",
            "D_raw": raw.tolist(), "D": delta.tolist(),
            "residual_before": before.tolist(), "residual_after": residual.tolist(),
            "variance_before": var_before, "variance_after": var_after,
            "span_token_counts": [sum(b-a for a, b in spans) for spans in edge["spans"]],
        })
    total = torch.stack(components).sum(0) if components else torch.zeros_like(task)
    error = float((task - residual - total).abs().max())
    if error > 1e-6:
        raise RuntimeError(f"residual credit decomposition failed: {error}")
    final = residual[:, None].expand_as(mask).clone()
    for ei, delta in enumerate(components):
        final += (owner == ei) * delta[:, None]
    final.masked_fill_(~mask, 0.0)
    if not torch.isfinite(final).all():
        raise RuntimeError("nonfinite redistributed token advantage")
    task_tokens = task[:, None].expand_as(final)[mask]
    final_tokens = final[mask]
    cosine = float(torch.nn.functional.cosine_similarity(task_tokens, final_tokens, dim=0)) if task_tokens.numel() else 0.0
    return final, {
        "edges": evidence, "task": task.tolist(), "residual": residual.tolist(),
        "decomposition_error": error, "owned_tokens": int(((owner >= 0) & mask).sum()),
        "actor_tokens": int(mask.sum()),
        "changed_tokens": int(((final != task[:, None]) & mask).sum()),
        "task_advantage_cosine": cosine,  # NOT gradient cosine
        "task_token_energy": float(task_tokens.square().sum()),
        "final_token_energy": float(final_tokens.square().sum()),
        "positive_token_energy": float(final_tokens.clamp_min(0).square().sum()),
        "negative_token_energy": float(final_tokens.clamp_max(0).square().sum()),
        "history_used_for_actor_credit": any(e.get("history") is not None for e in edges),
    }


def _group_edges(infos, masks):
    """Build chronological, disjoint action-decision spans from physical events.

    Terminal decisions start AFTER the goal-entry chunk. Navigation ends at
    first entry, so post-entry wandering cannot own both route and terminal
    credit. Same-chunk successive milestones remain unidentifiable, not split
    at fabricated token offsets. Replay-completed milestones are never fitted.
    """
    records = []
    for info, mask in zip(infos, masks):
        structural = info.get("structural_milestones") or {}
        if not structural.get("independent_terminal_edges", False):
            raise ValueError("RCR requires independent physical terminal events")
        spans = _actor_spans(info, mask)
        if not spans or not structural.get("plan"):
            raise ValueError("active RCR trajectory is missing its action spans/plan")
        records.append({
            "spans": spans, "plan": structural["plan"],
            "route": _event_map(structural.get("events") or [], len(spans)),
            "terminal": _terminal_event_map(structural, len(spans)),
            "prefix": int(structural.get("prefix_completed_count", 0)),
            "prefix_goal": bool(structural.get("terminal_prefix_goal_entry", False)),
            "success": bool(info.get("task_success", False)),
        })
    if len({json.dumps(r["plan"], sort_keys=True) for r in records}) != 1:
        raise ValueError("sibling physical milestone plans differ")
    if len({(r["prefix"], r["prefix_goal"]) for r in records}) != 1:
        raise ValueError("sibling replay-prefix milestone states differ")
    plan = records[0]["plan"]
    route_indices = [i for i, m in enumerate(plan) if m["type"] not in {"goal_entry", "correct_stop"}]
    edge_specs = [(i, str(plan[i]["type"])) for i in route_indices] + [(None, "goal_entry"), (None, "correct_stop")]
    result = []
    for index, kind in edge_specs:
        edge = {"key": f"{index}:{kind}", "risk": [], "transition": [], "spans": []}
        for r in records:
            last = len(r["spans"]) - 1
            goal = r["terminal"].get("goal_entry")
            goal_turn = goal["turn"] if goal else None
            risk, transitioned, start, end = False, False, 0, -1
            if r["success"] and not (goal or r["prefix_goal"]):
                raise ValueError("successful trajectory has no physical goal-entry evidence")
            if kind == "correct_stop":
                risk = goal is not None or r["prefix_goal"]
                transitioned = risk and r["success"]
                start = 0 if r["prefix_goal"] else (goal_turn + 1 if goal else 0)
                end = last
            elif not r["prefix_goal"]:
                preceding = [i for i in route_indices if index is None or i < index]
                predecessor = preceding[-1] if preceding else None
                completed_in_prefix = index is not None and index < r["prefix"]
                predecessor_done = predecessor is None or predecessor < r["prefix"] or predecessor in r["route"]
                risk = not completed_in_prefix and predecessor_done
                if risk:
                    start = 0 if predecessor is None or predecessor < r["prefix"] else r["route"][predecessor]["turn"] + 1
                    event = goal if kind == "goal_entry" else r["route"].get(index)
                    transitioned = event is not None and (goal_turn is None or event["turn"] <= goal_turn)
                    end = event["turn"] if transitioned else min(last, goal_turn if goal_turn is not None else last)
            intervals = [[s["start"], s["end"]] for s in r["spans"][start:end+1]] if risk and 0 <= start <= end else []
            edge["risk"].append(bool(risk))
            edge["transition"].append(bool(transitioned))
            edge["spans"].append(intervals)
        result.append(edge)
    return result


@torch.no_grad()
def apply_residual_credit_advantage(data, config, *, step, history=None):
    """Called once on the complete batch, AFTER task GRPO and BEFORE sharding."""
    advantages = data.batch["advantages"]
    if advantages.dtype not in {torch.float32, torch.float64}:
        raise ValueError("RCR expects float32/64 task advantages, not bf16 fit statistics")
    mode = str(config.get("mode", "residual"))
    if mode not in {"residual", "task_only", "hard_local"}:
        raise ValueError(f"unsupported RCR mode: {mode}")
    history_enabled = bool(config.get("history_cap", {}).get("enable", False))
    if history_enabled != (history is not None):
        raise ValueError("history-enabled RCR requires its resumable controller")
    if history is not None:
        if mode != "residual" or not bool(config.get("shrinkage", True)):
            raise ValueError("history cap requires residual mode with unchanged balance shrinkage")
        history.begin_step(int(step))
    key = "loss_mask" if "loss_mask" in data.batch else "action_mask"
    masks = data.batch[key][:, -advantages.shape[1]:].detach().bool().cpu()
    task = advantages.detach().cpu()
    if masks.shape != task.shape:
        raise ValueError("RCR mask/advantage shape mismatch")
    if "replay_prefix_mask" in data.batch and (masks & data.batch["replay_prefix_mask"][:, -task.shape[1]:].bool().cpu()).any():
        raise ValueError("replay prefix enters RCR actor loss")
    infos = data.non_tensor_batch["info"]
    uids = data.non_tensor_batch["uid"]
    if len(infos) != len(task) or len(uids) != len(task):
        raise ValueError("RCR batch metadata length mismatch")
    groups = defaultdict(list)
    for row, uid in enumerate(uids):
        groups[str(uid)].append(row)
    final = task.clone().masked_fill_(~masks, 0)
    evidence = []
    for uid, rows in groups.items():
        if len(rows) != 4:
            raise ValueError(f"RCR received incomplete G4: {uid}, {len(rows)}")
        group_infos = [infos[i] for i in rows]
        for key in ("episode_id", "rbs_is_sample", "initial_normal_frontier_role", "initial_normal_length_bin"):
            if len({str(info.get(key)) for info in group_infos}) != 1:
                raise ValueError(f"RCR siblings differ in {key}")
        if group_infos[0].get("rbs_is_sample", False):
            recovery = [info.get("recovery_sampling") or {} for info in group_infos]
            if (any(r.get("branch_type") != "current_policy_suffix" for r in recovery)
                    or {r.get("branch_index") for r in recovery} != {0, 1, 2, 3}):
                raise ValueError("RCR recovery group must contain four NEW suffixes, not historical anchors")
            for key in ("candidate_id", "source_episode_id", "replay_prefix_actions", "replay_prefix_turns"):
                if recovery[0].get(key) is None or len({str(r.get(key)) for r in recovery}) != 1:
                    raise ValueError(f"RCR recovery sibling causal prefix differs: {key}")
        group_mask = masks[rows]
        group_meta = {"uid": uid, "episode_id": group_infos[0].get("episode_id"),
                      "length_bin": group_infos[0].get("initial_normal_length_bin"),
                      "frontier_role": group_infos[0].get("initial_normal_frontier_role"),
                      "is_rbs": bool(group_infos[0].get("rbs_is_sample", False)),
                      "source_length_bin": (group_infos[0].get("recovery_sampling") or {}).get("source_length_bin"),
                      "simulator_actions": sum(int(i.get("env_local_step", 0)) + int(i.get("discarded_simulator_actions", 0)) for i in group_infos),
                      "sampled_tokens": sum(int(i.get("total_sampled_policy_tokens", i.get("sampled_policy_tokens", 0))) for i in group_infos),
                      "replay_context_tokens": sum(int(i.get("replay_prefix_tokens", 0)) for i in group_infos),
                      "K": sum(bool(info.get("task_success", False)) for info in group_infos)}
        if not group_mask.any(dim=1).all():
            # Existing outcome-filtered/zero-loss diagnostics remain zero; do
            # not fit a selected subset or resurrect an invalid branch.
            evidence.append({**group_meta, "skipped": "incomplete_actor_support"})
            continue
        scalar = []
        for i in rows:
            values = task[i][masks[i]]
            if not torch.isfinite(values).all() or not torch.allclose(values, values[0].expand_as(values), atol=1e-7, rtol=1e-6):
                raise ValueError("RCR requires scalar outcome-GRPO, not an already-modified advantage")
            scalar.append(float(values[0]))
        edges = _group_edges(group_infos, group_mask)
        if history is not None:
            length_bin = group_meta["source_length_bin"] if group_meta["is_rbs"] else group_meta["length_bin"]
            if group_meta["is_rbs"] and any(r.get("source_length_bin") != length_bin for r in recovery):
                raise ValueError("RCR recovery siblings differ in source length bin")
            for edge in edges:
                history_key = history.key(edge["key"].split(":", 1)[-1], length_bin, group_meta["is_rbs"])
                edge["history_key"] = history_key
                edge["history"] = history.cap(history_key)
        redistributed, detail = redistribute_group(scalar, group_mask, edges, shrinkage=bool(config.get("shrinkage", True)))
        if history is not None:
            history.observe_group(uid, detail["edges"])
        if mode == "hard_local":
            redistributed -= torch.tensor(detail["residual"], dtype=torch.float64)[:, None] * group_mask
        if mode != "task_only":
            final[rows] = redistributed.to(final.dtype)
        # Physical transition completion is not proof of an instruction-correct
        # prefix. Report this narrowly named proxy, never call it a causal test.
        transition_failure = torch.zeros_like(group_mask)
        for edge in edges:
            for i, intervals in enumerate(edge["spans"]):
                if edge["transition"][i] and not group_infos[i].get("task_success", False):
                    for start, end in intervals:
                        transition_failure[i, start:end] = True
        detail["completed_transition_failed_episode_tokens"] = int(transition_failure.sum())
        detail["completed_transition_failure_task_negative_energy"] = float(task[rows][transition_failure].clamp_max(0).square().sum())
        detail["completed_transition_failure_final_negative_energy"] = float(final[rows][transition_failure].clamp_max(0).square().sum())
        detail["token_advantage_max_abs"] = float(final[rows].abs().max())
        detail["token_sign_flips"] = int(((final[rows] * task[rows] < 0) & group_mask).sum())
        evidence.append({**group_meta, **detail})
    data.batch["task_trajectory_advantages"] = advantages.clone()
    data.batch["advantages"] = final.to(advantages.device)
    data.batch["returns"] = data.batch["advantages"].clone()
    valid = [g for g in evidence if "edges" in g]
    metrics = {
        "residual_credit/groups": len(groups), "residual_credit/actor_groups": len(valid),
        "residual_credit/nonzero_edges": sum(any(v != 0 for v in e["D"]) for g in valid for e in g["edges"]),
        "residual_credit/ambiguous_edges": sum(not e["supported"] for g in valid for e in g["edges"]),
        "residual_credit/max_decomposition_error": max((g["decomposition_error"] for g in valid), default=0),
        "residual_credit/changed_tokens": int(((final != task) & masks).sum()),
        "residual_credit/actor_tokens": int(masks.sum()),
        "residual_credit/prefix_loss_tokens": 0,
        "residual_credit/history_cap_enabled": int(history is not None),
        "residual_credit/history_ready_edges": sum(bool(e["history"] and e["history"]["ready"]) for g in valid for e in g["edges"]),
        "residual_credit/history_capped_edges": sum(e["beta_used_before_balance"] < e["beta_pos"] for g in valid for e in g["edges"]),
    }
    return data, metrics, {"schema_version": SCHEMA, "step": int(step), "mode": mode,
                           "shrinkage": bool(config.get("shrinkage", True)), "metrics": metrics, "groups": evidence}
