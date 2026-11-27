"""
Workbench augmentation engines.

Two ways to grow the set of nodes feeding the Analysis Workbench beyond the user's current selection:

  A. related_existing() — gather EXISTING brain nodes most relevant to the selection (Qdrant ANN over
     the selection's mean embedding, permission-scoped, excluding the ones already selected). No new
     data is created — it surfaces what the brain already knows.

  B. derive_query() — turn the selection into a web-search query (zero-LLM TF-IDF over the nodes' text)
     so the caller can run the normal web-growth pipeline to CREATE new nodes on the same theme.

Both let the caller cap "how many" (or pass 0/None for an auto count scaled to the selection).
"""
from __future__ import annotations

import numpy as np

from models import Viewer
from clients import qdrant_client
from permissions.visibility import qdrant_filter
from graph.nodes import fetch_nodes_by_ids
from analysis import ml


def _auto_count(n_selected: int) -> int:
    """A sensible default when the user picks 'Auto': scale to the selection, bounded."""
    return int(min(50, max(10, n_selected)))


async def related_existing(viewer: Viewer, ids: list[str], count: int | None = None) -> dict:
    """Top-``count`` EXISTING nodes most similar to the selection (mean-embedding ANN), permission-scoped
    and excluding the already-selected ids. count<=0/None → auto."""
    ids = [str(i) for i in (ids or []) if i]
    if not ids:
        return {"ids": [], "count": 0, "requested": count or 0}
    k = int(count) if count and int(count) > 0 else _auto_count(len(ids))
    # Viewer-scope the CLIENT-supplied ids before touching their embeddings (same guard as
    # derive_query below): retrieve_vectors has no permission filter of its own, so a foreign
    # tenant's node UUID would otherwise seed the mean embedding — a similarity oracle against
    # private content even though the ANN results themselves are permission-filtered.
    visible = await fetch_nodes_by_ids(ids, viewer=viewer)
    ids = [i for i in ids if i in visible]
    if not ids:
        return {"ids": [], "count": 0, "requested": k}
    vecs = await qdrant_client.retrieve_vectors(ids)
    vlist = [vecs[i] for i in ids if i in vecs]
    if not vlist:
        return {"ids": [], "count": 0, "requested": k}
    mean = np.asarray(vlist, dtype=float).mean(axis=0).tolist()
    sel = set(ids)
    # over-fetch: ANN returns the selection itself + variant points; we filter those out below
    hits = await qdrant_client.search_questions(mean, qdrant_filter(viewer), top_k=k + len(ids) + 12)
    out: list[str] = []
    seen: set[str] = set()
    for nid, _score, payload in hits:
        node_id = (payload or {}).get("node_id") or nid     # a variant point → its parent node
        if node_id in sel or node_id in seen:
            continue
        seen.add(node_id)
        out.append(node_id)
        if len(out) >= k:
            break
    return {"ids": out, "count": len(out), "requested": k}


async def derive_query(viewer: Viewer, ids: list[str], top_terms: int = 5) -> str:
    """Zero-LLM web-search query for the selection: the top TF-IDF terms across the selected nodes' text
    (label + topic + answer). Used to web-grow NEW nodes on the same theme as the selection."""
    ids = [str(i) for i in (ids or []) if i]
    if not ids:
        return ""
    bodies = await fetch_nodes_by_ids(ids, viewer=viewer)   # viewer-scoped: client ids can't read foreign nodes
    docs = []
    for b in bodies.values():
        docs.append(" ".join(str(b.get(k) or "") for k in ("label", "topic", "answer")).strip())
    docs = [d for d in docs if d]
    if not docs:
        return ""
    terms = ml.tfidf_keywords(docs, top=max(2, top_terms))
    q = " ".join(t["term"] for t in terms[:top_terms]).strip()
    return q
