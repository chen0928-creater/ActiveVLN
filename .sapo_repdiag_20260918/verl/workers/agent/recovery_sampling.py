from dataclasses import asdict, dataclass
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Sequence


@dataclass(frozen=True)
class RecoverableDriftDecision:
    triggered: bool
    failed: bool
    has_real_progress: bool
    has_regression: bool
    has_suffix: bool
    not_stop_case: bool
    start_distance: float
    best_distance: float
    final_distance: float
    progress_gain: float
    regression: float
    steps_after_best: int
    progress_threshold: float
    regression_threshold: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CompactNavigationState:
    """Compact VLN state used by SGCA-GRPO.

    The state deliberately stays small: progress, route offset, target direction,
    and stop readiness.  It is computed from simulator state and the reference
    route, so it does not require manual labels.
    """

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


@dataclass(frozen=True)
class StateGuidedHardStateDecision:
    triggered: bool
    hard_score: float
    stagnation: float
    route_offset_risk: float
    wrong_stop_risk: float
    direction_mismatch: float
    regression: float
    semantic_stagnation: float
    semantic_regression: float
    premature_stop_by_clause: float
    semantic_hard_score: float
    progress_delta: float
    distance_delta: float
    current_step: int
    min_hard_score: float
    state: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CounterfactualSuffixScore:
    total: float
    goal_progress: float
    route_recovery: float
    progress_gain: float
    semantic_progress_gain: float
    stop_correctness: float
    wrong_stop: float
    loop_penalty: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CounterfactualPreferenceSignal:
    """Bounded local credit signal for same-state suffix preference.

    The branch/original scores are detached simulator-derived CCA scores.  This
    object converts their margin into a small clipped token-level advantage for
    the recovery suffix.  The original suffix score is still used as the
    counterfactual baseline; the signal is zero unless the recovery suffix wins
    by more than ``min_margin``.
    """

    triggered: bool
    delta: float
    margin_excess: float
    normalized_margin: float
    branch_advantage: float
    original_penalty: float
    min_margin: float
    scale: float
    negative_scale: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NavigationStatePredictionScore:
    """Field-level score for model-predicted compact navigation state.

    The oracle state used here is a training/evaluation label only.  It is never
    injected into the action prompt in the predicted-state path; the policy must
    emit the compact state itself before emitting actions.
    """

    valid: bool
    comparable: bool
    progress_correct: float
    clause_correct: float
    route_offset_correct: float
    target_direction_correct: float
    stop_readiness_correct: float
    accuracy: float
    aux_reward: float
    predicted_state: Dict[str, str]
    oracle_state: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StateActionConsistencyScore:
    wrong_stop_by_stop_readiness: float
    premature_stop_by_clause: float
    target_direction_action_mismatch: float
    clause_regression: float
    stop_when_ready_bonus: float
    reward: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


VALID_PROGRESS_BUCKETS = {"P0", "P1", "P2", "P3", "P4"}
VALID_ROUTE_OFFSETS = {"on_route", "slightly_off", "off_route"}
VALID_TARGET_DIRECTIONS = {"front", "left", "right", "back", "stop", "unknown"}
VALID_STOP_READINESS = {"stop_yes", "stop_no"}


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


def _extract_clause_label(state: Mapping[str, Any] | None) -> tuple[int, int, bool]:
    state = dict(state or {})
    num = state.get("num_clauses", 0)
    idx = state.get("clause_idx", None)
    if idx is None and "clause" in state:
        match = re.search(r"(\d+)\s*/\s*(\d+)", str(state.get("clause", "")))
        if match:
            idx = match.group(1)
            num = match.group(2)
    try:
        num = int(num)
        idx = int(idx)
    except (TypeError, ValueError):
        return -1, 0, False
    if num <= 0 or idx < 0 or idx >= num:
        return -1, max(0, num), False
    return idx, num, True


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
    """Infer the four SGCA navigation-state variables from geometry.

    `current_heading` and the target heading are expected to use the same
    Habitat x/z convention. If heading is unavailable, target direction safely
    falls back to ``unknown`` while progress/offset/stop labels remain usable.
    """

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
    """Format SGCA state as a compact prompt token block."""

    return (
        "[Navigation State] "
        f"progress={state.get('progress_bucket', 'P?')} "
        f"route_offset={state.get('route_offset', 'unknown')} "
        f"target_direction={state.get('target_direction', 'unknown')} "
        f"stop_readiness={state.get('stop_readiness', 'unknown')}."
    )


def parse_predicted_navigation_state(text: str) -> Dict[str, str]:
    """Parse a model-emitted compact state block from text.

    Expected format is intentionally simple and robust:

    ``[STATE] progress=P2 route_offset=slightly_off
    target_direction=right stop_readiness=stop_no``

    The parser ignores surrounding reasoning/action text and returns a dict with
    ``valid=False`` when any required field is missing or outside the allowed
    compact label sets.
    """

    text = str(text or "").replace("<|im_end|>", " ")
    state_text = text
    state_match = re.search(
        r"\[\s*STATE\s*\](.*?)(?:\[\s*ACTION\s*\]|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if state_match:
        state_text = state_match.group(1)

    def find_value(field: str) -> str:
        match = re.search(
            rf"\b{re.escape(field)}\s*=\s*([A-Za-z0-9_?]+)",
            state_text,
            flags=re.IGNORECASE,
        )
        return match.group(1).strip() if match else ""

    clause_match = re.search(
        r"\bclause\s*=\s*(\d+)\s*/\s*(\d+)",
        state_text,
        flags=re.IGNORECASE,
    )
    clause_idx = -1
    num_clauses = 0
    clause_valid = False
    if clause_match:
        clause_idx = int(clause_match.group(1))
        num_clauses = int(clause_match.group(2))
        clause_valid = num_clauses > 0 and 0 <= clause_idx < num_clauses

    progress = find_value("progress").upper()
    route_offset = find_value("route_offset").lower()
    target_direction = find_value("target_direction").lower()
    stop_readiness = find_value("stop_readiness").lower()

    core_valid = (
        progress in VALID_PROGRESS_BUCKETS
        and route_offset in VALID_ROUTE_OFFSETS
        and target_direction in VALID_TARGET_DIRECTIONS
        and stop_readiness in VALID_STOP_READINESS
    )
    valid = core_valid and (not clause_match or clause_valid)
    return {
        "valid": bool(valid),
        "clause_valid": bool(clause_valid),
        "clause_idx": int(clause_idx),
        "num_clauses": int(num_clauses),
        "clause": f"{clause_idx}/{num_clauses}" if clause_valid else "",
        "progress_bucket": progress,
        "route_offset": route_offset,
        "target_direction": target_direction,
        "stop_readiness": stop_readiness,
    }


def format_state_action_target(
    *,
    oracle_state: Mapping[str, Any] | None,
    actions: Sequence[str],
    action_sep: str = ",",
    eos_token: str = "<|im_end|>",
    use_clause_state: bool = False,
) -> str:
    """Build the Phase-1 supervised target for compact state then action.

    The oracle compact state is used only as a target label.  It is deliberately
    not injected into the user prompt, so the policy still has to infer and emit
    the state from observation, instruction, and history at inference time.
    """

    state = dict(oracle_state or {})
    progress = str(state.get("progress_bucket", "P?")).upper()
    if progress not in VALID_PROGRESS_BUCKETS:
        progress = "P?"
    route_offset = str(state.get("route_offset", "unknown")).lower()
    if route_offset not in VALID_ROUTE_OFFSETS:
        route_offset = "unknown"
    target_direction = str(state.get("target_direction", "unknown")).lower()
    if target_direction not in VALID_TARGET_DIRECTIONS:
        target_direction = "unknown"
    stop_readiness = str(state.get("stop_readiness", "unknown")).lower()
    if stop_readiness not in VALID_STOP_READINESS:
        stop_readiness = "unknown"
    clause_text = ""
    if use_clause_state:
        clause_idx, num_clauses, clause_valid = _extract_clause_label(state)
        if not clause_valid:
            clause_idx, num_clauses = 0, 1
        clause_text = f"clause={clause_idx}/{num_clauses} "

    action_text = f"{action_sep} ".join(
        str(action).strip() for action in actions if str(action).strip()
    )
    target = (
        "[STATE] "
        f"{clause_text}"
        f"progress={progress} "
        f"route_offset={route_offset} "
        f"target_direction={target_direction} "
        f"stop_readiness={stop_readiness}\n"
        f"[ACTION] {action_text}"
    )
    if eos_token:
        target += eos_token
    return target


def score_predicted_navigation_state(
    *,
    predicted_state: Mapping[str, Any] | None,
    oracle_state: Mapping[str, Any] | None,
    reward_scale: float = 0.2,
    invalid_penalty: float = 0.05,
) -> NavigationStatePredictionScore:
    """Score a predicted compact state against oracle-derived labels.

    This produces a small bounded auxiliary reward for the state tokens.  It is
    deliberately much smaller than task success reward and is meant to make the
    predicted state learnable without overpowering VLN action learning.
    """

    reward_scale = float(reward_scale)
    invalid_penalty = float(invalid_penalty)
    if reward_scale < 0:
        raise ValueError("state auxiliary reward_scale must be non-negative")
    if invalid_penalty < 0:
        raise ValueError("state auxiliary invalid_penalty must be non-negative")

    predicted_state = dict(predicted_state or {})
    oracle_state = dict(oracle_state or {})
    oracle_clause_idx, oracle_num_clauses, oracle_clause_valid = _extract_clause_label(
        oracle_state
    )
    pred_clause_idx, pred_num_clauses, pred_clause_valid = _extract_clause_label(
        predicted_state
    )
    valid = bool(predicted_state.get("valid", False)) and (
        not oracle_clause_valid or pred_clause_valid
    )
    comparable = all(
        key in oracle_state
        for key in (
            "progress_bucket",
            "route_offset",
            "target_direction",
            "stop_readiness",
        )
    )

    if not valid or not comparable:
        aux_reward = -invalid_penalty if not valid else 0.0
        return NavigationStatePredictionScore(
            valid=valid,
            comparable=bool(comparable),
            progress_correct=0.0,
            clause_correct=0.0,
            route_offset_correct=0.0,
            target_direction_correct=0.0,
            stop_readiness_correct=0.0,
            accuracy=0.0,
            aux_reward=float(aux_reward),
            predicted_state={
                key: str(predicted_state.get(key, ""))
                for key in (
                    "progress_bucket",
                    "clause",
                    "route_offset",
                    "target_direction",
                    "stop_readiness",
                )
            },
            oracle_state=oracle_state,
        )

    progress_correct = float(
        str(predicted_state.get("progress_bucket", "")).upper()
        == str(oracle_state.get("progress_bucket", "")).upper()
    )
    clause_correct = 0.0
    if oracle_clause_valid:
        clause_correct = float(
            pred_clause_valid
            and pred_clause_idx == oracle_clause_idx
            and pred_num_clauses == oracle_num_clauses
        )
    route_offset_correct = float(
        str(predicted_state.get("route_offset", "")).lower()
        == str(oracle_state.get("route_offset", "")).lower()
    )
    target_direction_correct = float(
        str(predicted_state.get("target_direction", "")).lower()
        == str(oracle_state.get("target_direction", "")).lower()
    )
    stop_readiness_correct = float(
        str(predicted_state.get("stop_readiness", "")).lower()
        == str(oracle_state.get("stop_readiness", "")).lower()
    )
    num_fields = 4.0 + float(oracle_clause_valid)
    accuracy = (
        progress_correct
        + clause_correct
        + route_offset_correct
        + target_direction_correct
        + stop_readiness_correct
    ) / num_fields
    return NavigationStatePredictionScore(
        valid=True,
        comparable=True,
        progress_correct=progress_correct,
        clause_correct=clause_correct,
        route_offset_correct=route_offset_correct,
        target_direction_correct=target_direction_correct,
        stop_readiness_correct=stop_readiness_correct,
        accuracy=float(accuracy),
        aux_reward=float(reward_scale * accuracy),
        predicted_state={
            "clause": str(predicted_state.get("clause", "")),
            "progress_bucket": str(predicted_state.get("progress_bucket", "")),
            "route_offset": str(predicted_state.get("route_offset", "")),
            "target_direction": str(predicted_state.get("target_direction", "")),
            "stop_readiness": str(predicted_state.get("stop_readiness", "")),
        },
        oracle_state=oracle_state,
    )


def compute_suffix_credit_weights(
    num_items: int,
    *,
    decay: float = 0.9,
    normalize: bool = True,
) -> List[float]:
    """Return decayed weights for suffix-level counterfactual credit.

    The first sampled action token after the hard state gets the largest weight
    because early post-hard-state actions usually determine whether the agent
    recovers or keeps drifting.  When ``normalize`` is true, the weights sum to
    one, so the total local signal remains bounded.
    """

    num_items = int(num_items)
    decay = float(decay)
    if num_items <= 0:
        return []
    if decay <= 0.0 or decay > 1.0:
        raise ValueError("suffix credit decay must be in (0, 1]")
    weights = [decay**idx for idx in range(num_items)]
    if normalize:
        total = sum(weights)
        if total <= 0:
            raise ValueError("suffix credit weights must have positive sum")
        weights = [value / total for value in weights]
    return [float(value) for value in weights]


def _route_offset_risk(route_offset: str) -> float:
    return {
        "on_route": 0.0,
        "slightly_off": 0.5,
        "off_route": 1.0,
    }.get(str(route_offset), 0.0)


def _contains_action(actions: Sequence[Any], keyword: str) -> bool:
    keyword = keyword.lower()
    return any(keyword in str(action).lower() for action in actions)


def _direction_mismatch(
    *,
    target_direction: str,
    actions: Sequence[Any],
    stagnation: float,
) -> float:
    target_direction = str(target_direction)
    if target_direction in {"unknown", "stop"}:
        return 0.0
    turned_left = _contains_action(actions, "turn left")
    turned_right = _contains_action(actions, "turn right")
    moved_forward = _contains_action(actions, "move forward")

    if target_direction == "left" and turned_right and not turned_left:
        return 1.0
    if target_direction == "right" and turned_left and not turned_right:
        return 1.0
    if target_direction == "front" and not moved_forward and stagnation > 0:
        return 0.5
    if target_direction == "back" and moved_forward and stagnation > 0:
        return 0.5
    return 0.0


def evaluate_state_action_consistency(
    *,
    predicted_state: Mapping[str, Any] | None,
    actions: Sequence[Any],
    previous_clause_idx: int | None = None,
    scale: float = 0.05,
    clause_mono_scale: float = 0.05,
) -> StateActionConsistencyScore:
    """Small rule-based reward/penalty tying emitted state to emitted action.

    This is intentionally light-weight.  It is not an oracle action reward; it
    only checks whether the model's own compact state is internally consistent
    with the executable actions parsed by the environment.
    """

    state = dict(predicted_state or {})
    scale = max(0.0, float(scale))
    clause_mono_scale = max(0.0, float(clause_mono_scale))
    action_stop = _contains_action(actions, "stop")
    target_direction = str(state.get("target_direction", "unknown")).lower()
    stop_readiness = str(state.get("stop_readiness", "unknown")).lower()
    clause_idx, num_clauses, clause_valid = _extract_clause_label(state)

    wrong_stop = float(action_stop and stop_readiness == "stop_no")
    premature_stop = float(
        action_stop and clause_valid and num_clauses > 0 and clause_idx < num_clauses - 1
    )
    direction_mismatch = _direction_mismatch(
        target_direction=target_direction,
        actions=actions,
        stagnation=1.0,
    )
    clause_regression = 0.0
    if previous_clause_idx is not None and clause_valid:
        try:
            clause_regression = float(clause_idx < int(previous_clause_idx))
        except (TypeError, ValueError):
            clause_regression = 0.0
    stop_when_ready_bonus = float(
        action_stop and (stop_readiness == "stop_yes" or target_direction == "stop")
    )
    reward = (
        scale * stop_when_ready_bonus
        - scale * (wrong_stop + premature_stop + direction_mismatch)
        - clause_mono_scale * clause_regression
    )
    return StateActionConsistencyScore(
        wrong_stop_by_stop_readiness=float(wrong_stop),
        premature_stop_by_clause=float(premature_stop),
        target_direction_action_mismatch=float(direction_mismatch),
        clause_regression=float(clause_regression),
        stop_when_ready_bonus=float(stop_when_ready_bonus),
        reward=float(reward),
    )


def evaluate_state_guided_hard_state(
    *,
    navigation_state: Mapping[str, Any],
    actions: Sequence[Any],
    previous_distance: float,
    current_distance: float,
    previous_progress: float,
    current_progress: float,
    best_distance: float,
    current_step: int,
    min_step: int = 2,
    stagnation_epsilon_m: float = 0.25,
    progress_epsilon: float = 0.01,
    regression_normalization_m: float = 2.0,
    min_hard_score: float = 1.0,
    stagnation_weight: float = 1.0,
    route_offset_weight: float = 1.0,
    wrong_stop_weight: float = 1.2,
    direction_mismatch_weight: float = 0.7,
    regression_weight: float = 0.5,
    previous_clause_idx: int | None = None,
    current_clause_idx: int | None = None,
    num_clauses: int | None = None,
    semantic_stagnation_weight: float = 0.0,
    semantic_regression_weight: float = 0.0,
    premature_stop_clause_weight: float = 0.0,
) -> StateGuidedHardStateDecision:
    """Score whether the current state is a useful SGCA recovery point."""

    if regression_normalization_m <= 0:
        raise ValueError("regression_normalization_m must be positive")

    previous_distance = _finite_float(previous_distance)
    current_distance = _finite_float(current_distance)
    previous_progress = _finite_float(previous_progress)
    current_progress = _finite_float(current_progress)
    best_distance = _finite_float(best_distance)
    current_step = int(current_step)

    distance_delta = previous_distance - current_distance
    progress_delta = current_progress - previous_progress
    stagnation = float(
        current_step >= int(min_step)
        and distance_delta < float(stagnation_epsilon_m)
        and progress_delta <= float(progress_epsilon)
    )
    route_risk = _route_offset_risk(str(navigation_state.get("route_offset", "unknown")))
    wrong_stop_risk = float(
        _contains_action(actions, "stop")
        and navigation_state.get("stop_readiness") != "stop_yes"
    )
    direction_mismatch = _direction_mismatch(
        target_direction=str(navigation_state.get("target_direction", "unknown")),
        actions=actions,
        stagnation=stagnation,
    )
    regression = max(0.0, current_distance - best_distance)
    regression_score = min(1.0, regression / float(regression_normalization_m))
    if current_clause_idx is None or previous_clause_idx is None:
        current_clause_idx, num_clauses, current_clause_valid = _extract_clause_label(
            navigation_state
        )
        previous_clause_idx = current_clause_idx
    else:
        current_clause_valid = True
    try:
        previous_clause_idx = int(previous_clause_idx)
        current_clause_idx = int(current_clause_idx)
        num_clauses = int(num_clauses or navigation_state.get("num_clauses", 0))
    except (TypeError, ValueError):
        previous_clause_idx = current_clause_idx = -1
        num_clauses = 0
        current_clause_valid = False
    semantic_regression = float(
        current_clause_valid
        and previous_clause_idx >= 0
        and current_clause_idx < previous_clause_idx
    )
    semantic_stagnation = float(
        current_clause_valid
        and previous_clause_idx >= 0
        and current_step >= int(min_step)
        and current_clause_idx == previous_clause_idx
        and distance_delta < float(stagnation_epsilon_m)
        and progress_delta <= float(progress_epsilon)
    )
    premature_stop_by_clause = float(
        current_clause_valid
        and num_clauses > 0
        and current_clause_idx < num_clauses - 1
        and _contains_action(actions, "stop")
    )
    semantic_hard_score = (
        float(semantic_stagnation_weight) * semantic_stagnation
        + float(semantic_regression_weight) * semantic_regression
        + float(premature_stop_clause_weight) * premature_stop_by_clause
    )

    hard_score = (
        float(stagnation_weight) * stagnation
        + float(route_offset_weight) * route_risk
        + float(wrong_stop_weight) * wrong_stop_risk
        + float(direction_mismatch_weight) * direction_mismatch
        + float(regression_weight) * regression_score
        + semantic_hard_score
    )

    return StateGuidedHardStateDecision(
        triggered=hard_score >= float(min_hard_score),
        hard_score=float(hard_score),
        stagnation=float(stagnation),
        route_offset_risk=float(route_risk),
        wrong_stop_risk=float(wrong_stop_risk),
        direction_mismatch=float(direction_mismatch),
        regression=float(regression),
        semantic_stagnation=float(semantic_stagnation),
        semantic_regression=float(semantic_regression),
        premature_stop_by_clause=float(premature_stop_by_clause),
        semantic_hard_score=float(semantic_hard_score),
        progress_delta=float(progress_delta),
        distance_delta=float(distance_delta),
        current_step=current_step,
        min_hard_score=float(min_hard_score),
        state=dict(navigation_state),
    )


def compute_sgca_priority(decision: Mapping[str, Any]) -> float:
    """Rank SGCA hard states by state evidence and possible regret."""

    hard_score = max(0.0, _finite_float(decision.get("hard_score", 0.0)))
    regression = max(0.0, _finite_float(decision.get("regression", 0.0)))
    wrong_stop = max(0.0, _finite_float(decision.get("wrong_stop_risk", 0.0)))
    return hard_score + 0.25 * regression + 0.5 * wrong_stop


def compute_counterfactual_suffix_score(
    *,
    start_distance: float,
    final_distance: float,
    start_state: Mapping[str, Any] | None = None,
    final_state: Mapping[str, Any] | None = None,
    task_success: bool = False,
    end_reason: str = "",
    horizon_steps: int = 0,
    alpha_goal: float = 1.0,
    beta_route: float = 0.7,
    gamma_progress: float = 0.5,
    delta_stop: float = 0.3,
    eta_wrong_stop: float = 0.5,
    mu_loop: float = 0.3,
    semantic_progress_weight: float = 0.0,
) -> CounterfactualSuffixScore:
    """Same-state suffix score used by SGCA preference/recovery.

    Positive values mean the suffix improved the hard state.  The score is
    intentionally bounded and interpretable; it is not a replacement for the
    benchmark reward.
    """

    start_state = dict(start_state or {})
    final_state = dict(final_state or {})
    start_distance = _finite_float(start_distance)
    final_distance = _finite_float(final_distance)
    goal_progress = start_distance - final_distance

    start_offset = _finite_float(start_state.get("route_offset_m", 0.0))
    final_offset = _finite_float(final_state.get("route_offset_m", start_offset))
    route_recovery = start_offset - final_offset

    start_progress = _finite_float(start_state.get("progress_ratio", 0.0))
    final_progress = _finite_float(final_state.get("progress_ratio", start_progress))
    progress_gain = final_progress - start_progress
    start_clause_idx, _, start_clause_valid = _extract_clause_label(start_state)
    final_clause_idx, _, final_clause_valid = _extract_clause_label(final_state)
    semantic_progress_gain = (
        float(final_clause_idx - start_clause_idx)
        if start_clause_valid and final_clause_valid
        else 0.0
    )

    stop_readiness = final_state.get("stop_readiness", "unknown")
    stop_correctness = float(bool(task_success) or stop_readiness == "stop_yes")
    wrong_stop = float(
        (str(end_reason).lower().find("goal not reached") >= 0)
        or (not bool(task_success) and final_distance > 3.0 and stop_readiness == "stop_no")
    )
    loop_penalty = float(max(0, int(horizon_steps)) > 0 and goal_progress < 0.25)

    total = (
        float(alpha_goal) * goal_progress
        + float(beta_route) * route_recovery
        + float(gamma_progress) * progress_gain
        + float(semantic_progress_weight) * semantic_progress_gain
        + float(delta_stop) * stop_correctness
        - float(eta_wrong_stop) * wrong_stop
        - float(mu_loop) * loop_penalty
    )
    return CounterfactualSuffixScore(
        total=float(total),
        goal_progress=float(goal_progress),
        route_recovery=float(route_recovery),
        progress_gain=float(progress_gain),
        semantic_progress_gain=float(semantic_progress_gain),
        stop_correctness=float(stop_correctness),
        wrong_stop=float(wrong_stop),
        loop_penalty=float(loop_penalty),
    )


def compute_counterfactual_preference_signal(
    *,
    original_score: float,
    recovery_score: float,
    scale: float = 0.5,
    normalization: float = 2.0,
    clip_value: float = 1.0,
    min_margin: float = 0.1,
    negative_scale: float = 0.5,
) -> CounterfactualPreferenceSignal:
    """Convert same-hard-state CCA comparison into bounded local advantage.

    This is the algorithmic bridge from "branch replacement" to explicit
    counterfactual credit assignment: the failed original suffix is the
    baseline and only a recovery suffix that beats it by a margin receives
    positive token-level advantage. ``negative_scale`` controls the bounded
    original-suffix penalty when pair-retention can keep the bad/recovery
    suffixes in the same GRPO group.
    """

    scale = float(scale)
    normalization = float(normalization)
    clip_value = float(clip_value)
    min_margin = float(min_margin)
    negative_scale = float(negative_scale)
    if normalization <= 0:
        raise ValueError("counterfactual preference normalization must be positive")
    if clip_value <= 0:
        raise ValueError("counterfactual preference clip_value must be positive")
    if scale < 0:
        raise ValueError("counterfactual preference scale must be non-negative")
    if negative_scale < 0:
        raise ValueError("counterfactual preference negative_scale must be non-negative")

    original_score = _finite_float(original_score)
    recovery_score = _finite_float(recovery_score)
    delta = recovery_score - original_score
    margin_excess = max(0.0, delta - min_margin)
    normalized_margin = min(clip_value, margin_excess / normalization)
    branch_advantage = scale * normalized_margin
    original_penalty = scale * negative_scale * normalized_margin

    return CounterfactualPreferenceSignal(
        triggered=margin_excess > 0.0,
        delta=float(delta),
        margin_excess=float(margin_excess),
        normalized_margin=float(normalized_margin),
        branch_advantage=float(branch_advantage),
        original_penalty=float(original_penalty),
        min_margin=float(min_margin),
        scale=float(scale),
        negative_scale=float(negative_scale),
    )


def compute_recovery_priority(decision: Mapping[str, Any]) -> float:
    """Rank recoverable failures by evidence of a useful wrong-turn suffix.

    The bottleneck term prevents a trajectory with only progress or only
    regression from dominating the recovery budget. The small secondary term
    makes the ordering deterministic in favor of larger counterfactual regret.
    """
    if "hard_score" in decision:
        return compute_sgca_priority(decision)
    progress_gain = max(0.0, float(decision["progress_gain"]))
    regression = max(0.0, float(decision["regression"]))
    return min(progress_gain, regression) + 0.1 * regression


def select_recovery_candidates(
    *,
    candidate_indices: Iterable[int],
    decisions: Sequence[Mapping[str, Any]],
    rollout_n: int,
    max_branches_per_group: int,
) -> List[int]:
    """Select a bounded, deterministic set of recovery branches per GRPO group."""
    if rollout_n <= 0:
        raise ValueError("rollout_n must be positive")
    if max_branches_per_group <= 0:
        raise ValueError("max_branches_per_group must be positive")

    grouped: Dict[int, List[int]] = {}
    for idx in candidate_indices:
        idx = int(idx)
        if idx < 0 or idx >= len(decisions):
            raise IndexError(f"Recovery candidate index out of range: {idx}")
        grouped.setdefault(idx // rollout_n, []).append(idx)

    selected: List[int] = []
    for group_idx in sorted(grouped):
        ranked = sorted(
            grouped[group_idx],
            key=lambda idx: (-compute_recovery_priority(decisions[idx]), idx),
        )
        selected.extend(ranked[:max_branches_per_group])
    return selected


def compute_local_recovery_bonus(
    *,
    branch_start_distance: float,
    branch_final_distance: float,
    scale: float = 1.0,
    normalization_m: float = 2.0,
    clip_value: float = 1.0,
    min_improvement_m: float = 0.5,
) -> float:
    distances = (branch_start_distance, branch_final_distance)
    if not all(math.isfinite(float(value)) for value in distances):
        raise ValueError(f"Recovery bonus distances must be finite, got {distances}")
    if scale < 0:
        raise ValueError("Recovery bonus scale must be non-negative")
    if normalization_m <= 0:
        raise ValueError("Recovery bonus normalization_m must be positive")
    if clip_value <= 0:
        raise ValueError("Recovery bonus clip_value must be positive")
    if min_improvement_m < 0:
        raise ValueError("Recovery bonus min_improvement_m must be non-negative")

    improvement = float(branch_start_distance) - float(branch_final_distance)
    if improvement < float(min_improvement_m):
        return 0.0
    normalized = improvement / float(normalization_m)
    clipped = min(float(clip_value), max(-float(clip_value), normalized))
    return float(scale) * clipped


def compute_regret_reduction_bonus(
    *,
    branch_start_distance: float,
    original_final_distance: float,
    branch_final_distance: float,
    scale: float = 0.5,
    normalization_m: float = 2.0,
    clip_value: float = 1.0,
    min_improvement_m: float = 0.5,
    max_prefix_regression_m: float = 1.0,
) -> float:
    distances = (
        branch_start_distance,
        original_final_distance,
        branch_final_distance,
    )
    if not all(math.isfinite(float(value)) for value in distances):
        raise ValueError(
            f"Recovery regret-reduction distances must be finite, got {distances}"
        )
    if scale < 0:
        raise ValueError("Recovery regret-reduction scale must be non-negative")
    if normalization_m <= 0:
        raise ValueError(
            "Recovery regret-reduction normalization_m must be positive"
        )
    if clip_value <= 0:
        raise ValueError("Recovery regret-reduction clip_value must be positive")
    if min_improvement_m < 0 or max_prefix_regression_m < 0:
        raise ValueError(
            "Recovery regret-reduction thresholds must be non-negative"
        )

    # A recovery branch may not beat the historical best prefix immediately,
    # but it is still useful if it avoids most of the discarded suffix's
    # regression. Reject branches that drift too far from the saved prefix.
    if (
        float(branch_final_distance)
        > float(branch_start_distance) + float(max_prefix_regression_m)
    ):
        return 0.0

    improvement = float(original_final_distance) - float(branch_final_distance)
    if improvement < float(min_improvement_m):
        return 0.0
    normalized = improvement / float(normalization_m)
    clipped = min(float(clip_value), max(0.0, normalized))
    return float(scale) * clipped


def evaluate_recoverable_drift(
    *,
    task_success: bool,
    start_distance: float,
    best_distance: float,
    final_distance: float,
    best_step: int,
    final_step: int,
    min_progress_m: float = 1.0,
    min_progress_ratio: float = 0.15,
    min_regression_m: float = 1.5,
    min_regression_ratio: float = 0.20,
    min_steps_after_best: int = 2,
    success_distance: float = 3.0,
) -> RecoverableDriftDecision:
    distances = (start_distance, best_distance, final_distance)
    if not all(math.isfinite(float(value)) for value in distances):
        raise ValueError(f"Recovery distances must be finite, got {distances}")
    if min_progress_m < 0 or min_regression_m < 0:
        raise ValueError("Absolute recovery thresholds must be non-negative")
    if min_progress_ratio < 0 or min_regression_ratio < 0:
        raise ValueError("Relative recovery thresholds must be non-negative")
    if min_steps_after_best < 0:
        raise ValueError("min_steps_after_best must be non-negative")
    if success_distance <= 0:
        raise ValueError("success_distance must be positive")

    start_distance = float(start_distance)
    best_distance = float(best_distance)
    final_distance = float(final_distance)
    best_step = int(best_step)
    final_step = int(final_step)

    progress_gain = start_distance - best_distance
    regression = final_distance - best_distance
    steps_after_best = max(0, final_step - best_step)
    progress_threshold = max(float(min_progress_m), float(min_progress_ratio) * start_distance)
    regression_threshold = max(
        float(min_regression_m),
        float(min_regression_ratio) * start_distance,
    )

    failed = not bool(task_success)
    has_real_progress = progress_gain >= progress_threshold
    has_regression = regression >= regression_threshold
    has_suffix = steps_after_best >= int(min_steps_after_best)
    not_stop_case = best_distance > float(success_distance)
    triggered = failed and has_real_progress and has_regression and has_suffix and not_stop_case

    return RecoverableDriftDecision(
        triggered=triggered,
        failed=failed,
        has_real_progress=has_real_progress,
        has_regression=has_regression,
        has_suffix=has_suffix,
        not_stop_case=not_stop_case,
        start_distance=start_distance,
        best_distance=best_distance,
        final_distance=final_distance,
        progress_gain=progress_gain,
        regression=regression,
        steps_after_best=steps_after_best,
        progress_threshold=progress_threshold,
        regression_threshold=regression_threshold,
    )
