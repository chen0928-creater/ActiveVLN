from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Mapping, Sequence


@dataclass(frozen=True)
class CompactNavigationState:
    progress_ratio: float
    progress_bucket: str
    route_offset_m: float
    route_offset: str
    target_direction: str
    stop_readiness: str
    nearest_index: int
    target_index: int
    path_length: int
    distance_to_goal: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _progress_bucket(progress_ratio: float) -> str:
    progress_ratio = min(1.0, max(0.0, float(progress_ratio)))
    idx = min(4, int(progress_ratio * 5.0))
    return f"P{idx}"


def _route_offset_bucket(
    route_offset_m: float,
    *,
    on_route_threshold_m: float = 0.5,
    off_route_threshold_m: float = 1.5,
) -> str:
    route_offset_m = max(0.0, float(route_offset_m))
    if route_offset_m < float(on_route_threshold_m):
        return "on_route"
    if route_offset_m < float(off_route_threshold_m):
        return "slightly_off"
    return "off_route"


def _normalize_angle(angle_rad: float) -> float:
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def _target_direction_from_delta(delta_rad: float) -> str:
    delta_rad = _normalize_angle(delta_rad)
    abs_delta = abs(delta_rad)
    if abs_delta <= math.radians(35.0):
        return "front"
    if abs_delta >= math.radians(145.0):
        return "back"
    return "left" if delta_rad > 0.0 else "right"


def infer_compact_navigation_state(
    *,
    current_position: Sequence[float],
    gt_locations: Sequence[Sequence[float]],
    distance_to_goal: float,
    current_heading: float | None = None,
    success_distance: float = 3.0,
    target_lookahead_m: float = 1.5,
    on_route_threshold_m: float = 0.5,
    off_route_threshold_m: float = 1.5,
) -> CompactNavigationState:
    if success_distance <= 0:
        raise ValueError("success_distance must be positive")
    if target_lookahead_m < 0:
        raise ValueError("target_lookahead_m must be non-negative")

    current = [float(v) for v in current_position]
    path = [[float(v) for v in point] for point in gt_locations]
    if len(current) < 3:
        raise ValueError(f"current_position must have at least 3 values: {current_position}")
    if not path:
        raise ValueError("gt_locations must not be empty")
    if any(len(point) < 3 for point in path):
        raise ValueError("each gt location must have at least 3 values")

    def l2(point_a: Sequence[float], point_b: Sequence[float]) -> float:
        return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(point_a[:3], point_b[:3])))

    distances = [l2(current, point) for point in path]
    nearest_index = min(range(len(distances)), key=distances.__getitem__)
    route_offset_m = float(distances[nearest_index])
    denom = max(1, len(path) - 1)
    progress_ratio = float(nearest_index) / float(denom)
    distance_to_goal = _finite_float(distance_to_goal, default=float("inf"))
    stop_readiness = "stop_yes" if distance_to_goal <= float(success_distance) else "stop_no"

    target_index = nearest_index
    walked = 0.0
    while target_index + 1 < len(path) and walked < float(target_lookahead_m):
        walked += l2(path[target_index], path[target_index + 1])
        target_index += 1

    target_direction = "unknown"
    if stop_readiness == "stop_yes":
        target_direction = "stop"
    elif current_heading is not None and math.isfinite(float(current_heading)):
        target = path[target_index]
        dx = float(target[0]) - float(current[0])
        dz = float(target[2]) - float(current[2])
        if math.hypot(dx, dz) > 1e-6:
            target_heading = math.atan2(-dz, dx) % (2.0 * math.pi)
            target_direction = _target_direction_from_delta(
                target_heading - float(current_heading)
            )

    return CompactNavigationState(
        progress_ratio=progress_ratio,
        progress_bucket=_progress_bucket(progress_ratio),
        route_offset_m=route_offset_m,
        route_offset=_route_offset_bucket(
            route_offset_m,
            on_route_threshold_m=on_route_threshold_m,
            off_route_threshold_m=off_route_threshold_m,
        ),
        target_direction=target_direction,
        stop_readiness=stop_readiness,
        nearest_index=int(nearest_index),
        target_index=int(target_index),
        path_length=int(len(path)),
        distance_to_goal=distance_to_goal,
    )


def format_navigation_state_token(state: Mapping[str, Any]) -> str:
    return (
        "[Navigation State] "
        f"progress={state.get('progress_bucket', 'P?')} "
        f"route_offset={state.get('route_offset', 'unknown')} "
        f"target_direction={state.get('target_direction', 'unknown')} "
        f"stop_readiness={state.get('stop_readiness', 'unknown')}."
    )
