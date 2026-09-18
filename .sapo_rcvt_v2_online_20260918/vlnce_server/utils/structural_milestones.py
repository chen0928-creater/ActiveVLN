"""Ordered structural milestones for continuous VLN trajectories.

The planner is deliberately independent of Habitat so it can be unit tested
without a simulator.  Habitat is only responsible for verifying an already
planned milestone with geodesic distance at rollout time.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


PLANNER_VERSION = "activevln.structural_milestones.v1"


def _as_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"expected Nx3 route positions, got {array.shape}")
    if len(array) == 0 or not np.isfinite(array).all():
        raise ValueError("route positions must be finite and non-empty")
    if len(array) == 1:
        return array.copy()
    keep = np.ones(len(array), dtype=bool)
    keep[1:] = np.linalg.norm(array[1:] - array[:-1], axis=1) > 1.0e-6
    return array[keep]


def resample_polyline(
    points: Sequence[Sequence[float]], spacing_m: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a 3-D polyline at deterministic arc-length intervals."""

    spacing_m = float(spacing_m)
    if not math.isfinite(spacing_m) or spacing_m <= 0.0:
        raise ValueError("spacing_m must be finite and positive")
    clean = _as_points(points)
    if len(clean) == 1:
        return clean, np.zeros(1, dtype=np.float64)
    edge_lengths = np.linalg.norm(clean[1:] - clean[:-1], axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(edge_lengths)))
    total = float(cumulative[-1])
    sample_s = np.arange(0.0, total, spacing_m, dtype=np.float64)
    if len(sample_s) == 0 or not math.isclose(
        float(sample_s[-1]), total, abs_tol=1.0e-8
    ):
        sample_s = np.concatenate((sample_s, np.asarray([total])))
    sampled = np.empty((len(sample_s), 3), dtype=np.float64)
    edge_index = 0
    for index, route_s in enumerate(sample_s):
        while (
            edge_index + 1 < len(cumulative) - 1
            and cumulative[edge_index + 1] < route_s
        ):
            edge_index += 1
        start_s = float(cumulative[edge_index])
        end_s = float(cumulative[edge_index + 1])
        fraction = 0.0 if end_s <= start_s else (route_s - start_s) / (end_s - start_s)
        sampled[index] = clean[edge_index] + fraction * (
            clean[edge_index + 1] - clean[edge_index]
        )
    return sampled, sample_s


def _point_at_s(points: np.ndarray, route_s: np.ndarray, target_s: float) -> list[float]:
    target_s = float(np.clip(target_s, route_s[0], route_s[-1]))
    upper = int(np.searchsorted(route_s, target_s, side="left"))
    if upper <= 0:
        return points[0].astype(float).tolist()
    if upper >= len(route_s):
        return points[-1].astype(float).tolist()
    lower = upper - 1
    width = float(route_s[upper] - route_s[lower])
    fraction = 0.0 if width <= 0.0 else (target_s - route_s[lower]) / width
    point = points[lower] + fraction * (points[upper] - points[lower])
    return point.astype(float).tolist()


def _horizontal_turn_angle_deg(before: np.ndarray, center: np.ndarray, after: np.ndarray) -> float:
    incoming = (center - before)[[0, 2]]
    outgoing = (after - center)[[0, 2]]
    lhs = float(np.linalg.norm(incoming))
    rhs = float(np.linalg.norm(outgoing))
    if lhs <= 1.0e-6 or rhs <= 1.0e-6:
        return 0.0
    cosine = float(np.clip(np.dot(incoming, outgoing) / (lhs * rhs), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _turn_candidates(
    points: np.ndarray,
    route_s: np.ndarray,
    *,
    lookaround_m: float,
    threshold_deg: float,
    post_turn_offset_m: float,
) -> list[dict]:
    if len(points) < 3:
        return []
    rows = []
    for index, center_s in enumerate(route_s):
        if center_s < lookaround_m or route_s[-1] - center_s < lookaround_m:
            continue
        before = int(np.searchsorted(route_s, center_s - lookaround_m, side="left"))
        after = int(np.searchsorted(route_s, center_s + lookaround_m, side="left"))
        after = min(after, len(points) - 1)
        angle = _horizontal_turn_angle_deg(points[before], points[index], points[after])
        if angle >= threshold_deg:
            rows.append(
                {
                    "center_s": float(center_s),
                    "route_s": float(min(route_s[-1], center_s + post_turn_offset_m)),
                    "turn_angle_deg": angle,
                }
            )
    if not rows:
        return []
    # Adjacent resampled points around one physical corner describe the same
    # event.  Keep the strongest angle from each one-metre neighborhood.
    clusters = [[rows[0]]]
    for row in rows[1:]:
        if row["center_s"] - clusters[-1][-1]["center_s"] <= lookaround_m:
            clusters[-1].append(row)
        else:
            clusters.append([row])
    return [max(cluster, key=lambda row: row["turn_angle_deg"]) for cluster in clusters]


def build_structural_milestones(
    gt_locations: Sequence[Sequence[float]],
    *,
    resample_spacing_m: float = 0.25,
    turn_lookaround_m: float = 0.75,
    turn_threshold_deg: float = 35.0,
    post_turn_offset_m: float = 0.625,
    min_spacing_m: float = 1.5,
    max_spacing_m: float = 4.0,
) -> list[dict]:
    """Build turn-completion milestones with bounded straight-route gaps.

    ``goal_entry`` and ``correct_stop`` are separate terminal events.  The
    former is verified by Habitat's oracle-success region and the latter only
    by an actually successful STOP, never by waypoint proximity.
    """

    min_spacing_m = float(min_spacing_m)
    max_spacing_m = float(max_spacing_m)
    if not (0.0 < min_spacing_m <= max_spacing_m):
        raise ValueError("milestone spacing requires 0 < min <= max")
    points, route_s = resample_polyline(gt_locations, resample_spacing_m)
    total_s = float(route_s[-1])
    turns = _turn_candidates(
        points,
        route_s,
        lookaround_m=float(turn_lookaround_m),
        threshold_deg=float(turn_threshold_deg),
        post_turn_offset_m=float(post_turn_offset_m),
    )

    # Enforce the minimum separation between structural events.  When two
    # corners collapse into one local maneuver, retain the sharper one.
    structural = []
    for candidate in turns:
        route_position = float(candidate["route_s"])
        if route_position < min_spacing_m or total_s - route_position < min_spacing_m:
            continue
        if structural and route_position - structural[-1]["route_s"] < min_spacing_m:
            if candidate["turn_angle_deg"] > structural[-1]["turn_angle_deg"]:
                structural[-1] = candidate
            continue
        structural.append(candidate)

    milestones = []
    previous_s = 0.0
    # Fill long straight intervals evenly.  This keeps every fallback gap at
    # most max_spacing_m without making fixed distance the primary definition.
    for target in structural + [{"route_s": total_s, "terminal": True}]:
        target_s = float(target["route_s"])
        interval_start_s = previous_s
        gap = target_s - interval_start_s
        parts = max(1, int(math.ceil(gap / max_spacing_m)))
        for part in range(1, parts):
            fallback_s = interval_start_s + gap * part / parts
            if fallback_s - previous_s < min_spacing_m:
                continue
            milestones.append(
                {
                    "type": "straight_progress",
                    "route_s": float(fallback_s),
                    "position": _point_at_s(points, route_s, fallback_s),
                    "turn_angle_deg": 0.0,
                }
            )
            previous_s = float(fallback_s)
        if not target.get("terminal"):
            milestones.append(
                {
                    "type": "turn_completion",
                    "route_s": target_s,
                    "position": _point_at_s(points, route_s, target_s),
                    "turn_angle_deg": float(target["turn_angle_deg"]),
                }
            )
            previous_s = target_s

    goal_position = points[-1].astype(float).tolist()
    milestones.extend(
        [
            {
                "type": "goal_entry",
                "route_s": total_s,
                "position": goal_position,
                "turn_angle_deg": 0.0,
            },
            {
                "type": "correct_stop",
                "route_s": total_s,
                "position": goal_position,
                "turn_angle_deg": 0.0,
            },
        ]
    )
    for index, milestone in enumerate(milestones):
        milestone["milestone_index"] = int(index)
    return milestones


def validate_ordered_milestones(milestones: Sequence[dict]) -> None:
    previous_s = -math.inf
    for index, milestone in enumerate(milestones):
        if int(milestone.get("milestone_index", -1)) != index:
            raise ValueError("milestone indices must be contiguous and ordered")
        route_s = float(milestone["route_s"])
        if not math.isfinite(route_s) or route_s < previous_s:
            raise ValueError("milestone route_s values must be finite and ordered")
        position = np.asarray(milestone["position"], dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("milestone positions must be finite xyz triples")
        previous_s = route_s
