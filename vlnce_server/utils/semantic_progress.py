import math
import re
from typing import Any, Dict, List, Mapping, Sequence


ACTION_VERBS = (
    "go",
    "walk",
    "turn",
    "stop",
    "enter",
    "exit",
    "pass",
    "head",
    "continue",
    "proceed",
    "follow",
)


def _clean_clause(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip(" ,.;:")
    return text


def split_instruction_into_subgoals(
    instruction: str,
    *,
    max_subgoals: int = 8,
    min_chars: int = 4,
) -> List[str]:
    """Split a VLN instruction into lightweight semantic subgoals.

    This is intentionally deterministic and model-free.  It is only allowed to
    use the raw instruction text, so the resulting subgoal list is safe to put in
    the action prompt.  The current clause index is inferred separately and must
    never be injected into the prompt as an oracle answer.
    """

    max_subgoals = max(1, int(max_subgoals))
    min_chars = max(1, int(min_chars))
    text = _clean_clause(instruction)
    if not text:
        return ["follow the instruction"]

    # First split on explicit discourse connectors and punctuation.  This
    # catches most R2R instructions without over-fragmenting noun phrases.
    normalized = re.sub(
        r"\b(?:and\s+then|then|after\s+that|afterwards|after|before|until|and)\b",
        " || ",
        text,
        flags=re.IGNORECASE,
    )
    normalized = re.sub(r"[.;]", " || ", normalized)
    normalized = re.sub(r",\s+(?=(?:go|walk|turn|stop|enter|exit|pass|head|continue|proceed|follow)\b)", " || ", normalized, flags=re.IGNORECASE)

    pieces: List[str] = []
    for chunk in normalized.split("||"):
        chunk = _clean_clause(chunk)
        if not chunk:
            continue

        # If a connector-less chunk contains multiple action verbs, split before
        # later verbs only when the preceding fragment has enough content.
        matches = list(
            re.finditer(
                r"\b(?:go|walk|turn|stop|enter|exit|pass|head|continue|proceed|follow)\b",
                chunk,
                flags=re.IGNORECASE,
            )
        )
        if len(matches) <= 1:
            pieces.append(chunk)
            continue

        start = 0
        for match in matches[1:]:
            before = _clean_clause(chunk[start:match.start()])
            if len(before) >= min_chars:
                pieces.append(before)
                start = match.start()
        pieces.append(_clean_clause(chunk[start:]))

    subgoals: List[str] = []
    for piece in pieces:
        piece = _clean_clause(piece)
        if len(piece) < min_chars:
            continue
        if not subgoals or piece.lower() != subgoals[-1].lower():
            subgoals.append(piece)
        if len(subgoals) >= max_subgoals:
            break

    return subgoals or [text]


def format_subgoals_block(subgoals: Sequence[str], *, title: str = "[SUBGOALS]") -> str:
    """Format instruction-derived subgoals for the prompt."""

    clean = [_clean_clause(item) for item in subgoals if _clean_clause(item)]
    if not clean:
        clean = ["follow the instruction"]
    lines = [title]
    lines.extend(f"{idx}: {item}" for idx, item in enumerate(clean))
    return "\n".join(lines)


def infer_clause_label(progress_ratio: Any, num_clauses: Any) -> Dict[str, int | str]:
    """Map route progress to a zero-based instruction clause label."""

    try:
        n = int(num_clauses)
    except (TypeError, ValueError):
        n = 1
    n = max(1, n)
    try:
        ratio = float(progress_ratio)
    except (TypeError, ValueError):
        ratio = 0.0
    if not math.isfinite(ratio):
        ratio = 0.0
    ratio = min(1.0, max(0.0, ratio))
    idx = int(math.floor(ratio * n))
    idx = max(0, min(n - 1, idx))
    return {
        "clause_idx": idx,
        "num_clauses": n,
        "clause": f"{idx}/{n}",
    }


def attach_clause_label(
    state: Mapping[str, Any] | None,
    subgoals: Sequence[str] | None,
) -> Dict[str, Any]:
    """Return a copy of ``state`` with clause fields derived from progress."""

    out = dict(state or {})
    n = len(list(subgoals or [])) or int(out.get("num_clauses", 1) or 1)
    out.update(infer_clause_label(out.get("progress_ratio", 0.0), n))
    return out

