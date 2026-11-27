"""
Confidence gate (MH5 honesty). Confidence = the dense cosine of the top-ranked
candidate. Below the threshold we return an explicit low/no-coverage signal rather
than a fabricated answer. (RRF scores order results but are not a confidence signal.)
"""
from __future__ import annotations

from config import get_settings

settings = get_settings()


def assess(ranked: list[str], dense: dict[str, float]) -> tuple[bool, float, str | None]:
    """Return (matched, confidence, top_qa_id)."""
    if not ranked:
        return False, 0.0, None
    top = ranked[0]
    # Confidence = the TOP result's OWN dense cosine. If the top (RRF-fused) result is a
    # keyword-only hit with no semantic support, it isn't in `dense` -> confidence 0.0 ->
    # honest miss. (Previously we borrowed max(dense.values()) here, which let a lexical-only
    # top inherit a *different* node's high cosine and read as a confident match.)
    confidence = dense.get(top, 0.0)
    matched = confidence >= settings.confidence_threshold
    return matched, round(float(confidence), 4), top
