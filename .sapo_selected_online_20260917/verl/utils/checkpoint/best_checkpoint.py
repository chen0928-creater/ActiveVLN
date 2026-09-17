import math
from typing import Any, Mapping, Optional


def _normalized_metric(value: Any, *, key: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Checkpoint metric {key!r} must be finite, got {value}")
    return value


def metric_is_better(
    *,
    metrics: Mapping[str, Any],
    best_state: Optional[Mapping[str, Any]],
    primary_key: str,
    primary_mode: str = "max",
    tie_break_key: Optional[str] = None,
    tie_break_mode: str = "min",
    atol: float = 1e-12,
) -> bool:
    """Return whether validation metrics improve the persisted best checkpoint."""
    if primary_mode not in {"max", "min"}:
        raise ValueError("primary_mode must be 'max' or 'min'")
    if tie_break_mode not in {"max", "min"}:
        raise ValueError("tie_break_mode must be 'max' or 'min'")
    if atol < 0:
        raise ValueError("atol must be non-negative")
    if primary_key not in metrics:
        raise KeyError(f"Missing best-checkpoint metric: {primary_key}")

    current_primary = _normalized_metric(metrics[primary_key], key=primary_key)
    if not best_state:
        return True

    best_primary = _normalized_metric(
        best_state["primary_value"],
        key=primary_key,
    )
    primary_delta = current_primary - best_primary
    if abs(primary_delta) > atol:
        return primary_delta > 0 if primary_mode == "max" else primary_delta < 0

    if not tie_break_key:
        return False
    if tie_break_key not in metrics:
        raise KeyError(f"Missing best-checkpoint tie-break metric: {tie_break_key}")
    if best_state.get("tie_break_value") is None:
        return True

    current_tie = _normalized_metric(metrics[tie_break_key], key=tie_break_key)
    best_tie = _normalized_metric(
        best_state["tie_break_value"],
        key=tie_break_key,
    )
    tie_delta = current_tie - best_tie
    if abs(tie_delta) <= atol:
        return False
    return tie_delta > 0 if tie_break_mode == "max" else tie_delta < 0


def build_best_state(
    *,
    step: int,
    metrics: Mapping[str, Any],
    primary_key: str,
    primary_mode: str,
    tie_break_key: Optional[str],
    tie_break_mode: str,
) -> dict[str, Any]:
    validation_metrics = {}
    for key, value in metrics.items():
        try:
            validation_metrics[str(key)] = _normalized_metric(value, key=str(key))
        except (TypeError, ValueError):
            continue
    return {
        "step": int(step),
        "primary_key": primary_key,
        "primary_mode": primary_mode,
        "primary_value": _normalized_metric(metrics[primary_key], key=primary_key),
        "tie_break_key": tie_break_key,
        "tie_break_mode": tie_break_mode,
        "tie_break_value": (
            _normalized_metric(metrics[tie_break_key], key=tie_break_key)
            if tie_break_key
            else None
        ),
        "validation_metrics": validation_metrics,
    }
