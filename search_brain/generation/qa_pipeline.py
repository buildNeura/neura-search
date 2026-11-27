"""
Fast node completion: ONE LLM call fills the missing pieces of a user-created node
(question / context / label / hover / topic / entities) via the model-agnostic
provider. Marks which fields the LLM produced (llm_completed_fields, transparency).
"""
from __future__ import annotations

import json
from typing import Any

from loguru import logger

from clients.llm_provider import generate_json
from generation.prompts import FILL_MISSING_SYSTEM

_OUTPUT_FIELDS = ["question", "answer", "context", "label", "hover_sentence", "topic", "entities"]


async def fill_missing(question: str | None, answer: str | None, theme: str | None, plan=None) -> dict[str, Any]:
    """Return a complete node dict + `llm_completed_fields` (+ `_tokens` usage for metering)."""
    provided = {
        k: v
        for k, v in {"question": question, "answer": answer, "theme": theme}.items()
        if v
    }
    user_msg = "Complete this node. Provided fields:\n" + json.dumps(provided, ensure_ascii=False)

    gen, usage = await generate_json(FILL_MISSING_SYSTEM, user_msg, max_tokens=900, plan=plan)
    gen = gen or {}

    out: dict[str, Any] = {
        "question": (question or gen.get("question") or "").strip(),
        "answer": (answer or gen.get("answer") or "").strip(),
        "context": (gen.get("context") or answer or "").strip(),
        "label": (gen.get("label") or "").strip()[:120],
        "hover_sentence": (gen.get("hover_sentence") or "").strip(),
        "topic": (theme or gen.get("topic") or "").strip()[:200],
        "entities": _coerce_entities(gen.get("entities")),
    }

    # Which fields did the LLM supply (not the user)?
    completed: list[str] = []
    if not question and out["question"]:
        completed.append("question")
    if not answer and out["answer"]:
        completed.append("answer")
    if not theme and out["topic"]:
        completed.append("topic")
    for f in ("context", "label", "hover_sentence", "entities"):
        if out[f]:
            completed.append(f)
    out["llm_completed_fields"] = completed
    out["_tokens"] = (usage or {}).get("total", 0)

    if not out["question"] or not out["answer"]:
        logger.warning("fill_missing produced an incomplete node (missing question/answer)")
    return out


def _coerce_entities(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip().lower() for x in val if str(x).strip()][:6]
    if isinstance(val, str) and val.strip():
        return [p.strip().lower() for p in val.split(",") if p.strip()][:6]
    return []
