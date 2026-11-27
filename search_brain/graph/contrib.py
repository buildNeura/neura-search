"""Zero-LLM knowledge contributions from external agents (the developer-API flywheel).

The caller's LLM already did the thinking — it hands us the finished label/body/
attributes. We embed + upsert (the extract.py zero-LLM template via create_node), stamp
provenance (gen_model='api_contrib', metadata.contributed_by), and wire the CASE GRAPH:
decision node → its media source(s) (source_id + same_source edges via the media's
derived nodes when present) and → the confirmed match node(s) (related edges), so
pic ↔ attributes ↔ decision stay mutually traversable. NO describe_image, NO extraction
LLM, NO ingest_graph — attributes arrive from the caller, whatever shape the case needs
(free-form JSONB; sector-agnostic by design).

Visibility is caller-selected per write: 'private' (default) = tenant-scoped;
'public' = world-readable, origin='user_public', lands in the admin moderation queue.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from loguru import logger

from database import get_knowledge_pool
from models import CreateNodeRequest, CreatedBy, Viewer

EDGE_TYPES = ("related", "contradicts", "same_source")
MAX_BODY = 64 * 1024
MAX_LABEL = 300


def _first_sentence(text: str) -> str:
    m = re.split(r"(?<=[.!?])\s+", (text or "").strip(), maxsplit=1)
    return (m[0] if m else "")[:240]


def _render_attributes(attributes: Any) -> str:
    """Free-form attributes → searchable text lines (the JSONB original is kept intact
    in metadata.attributes). Handles dicts, lists, scalars — no fixed schema."""
    if not attributes:
        return ""
    lines: list[str] = []
    if isinstance(attributes, dict):
        for k, v in list(attributes.items())[:60]:
            lines.append(f"{k}: {v}")
    elif isinstance(attributes, list):
        for item in attributes[:60]:
            if isinstance(item, dict):
                lines.append("; ".join(f"{k}: {v}" for k, v in list(item.items())[:8]))
            else:
                lines.append(str(item))
    else:
        lines.append(str(attributes))
    return "\n".join(f"- {ln[:400]}" for ln in lines if str(ln).strip())


async def _solo_tenant_id(user_id: str) -> Optional[str]:
    """The key owner's PERSONAL (solo) tenant — 'personal' scope pins knowledge there even
    when the active workspace is a company (one member ⇒ effectively only-me)."""
    try:
        from database import get_pool
        return await (await get_pool()).fetchval(
            "SELECT tenant_id::text FROM tenants WHERE owner_user_id=$1::uuid AND kind='solo' LIMIT 1",
            user_id)
    except Exception:
        return None


async def _resolve_scope(visibility: Optional[str], viewer: Viewer, user_id: str,
                         allowed_roles: Optional[list] = None,
                         allowed_users: Optional[list] = None,
                         ) -> tuple[str, Optional[str], list[str], list[str]]:
    """Caller-selected publishing scope → (visibility, tenant_id, allowed_roles,
    allowed_users). Mirrors the dashboard's 5-scope model (routers/ingest._resolve_scope):

      public   — world-readable (admin-moderated)
      personal — only the key owner (company visibility on their SOLO tenant)
      private | company — the whole workspace brain (default)
      role     — workspace members holding ANY given catalog token (title:cto, dept:…)
      account  — the specific user_ids given (+ the key owner, always)
    """
    v = (visibility or "private").lower()
    roles = [str(r).strip() for r in (allowed_roles or []) if str(r).strip()][:24]
    users = [str(u).strip() for u in (allowed_users or []) if str(u).strip()][:24]
    if v == "public":
        return "public", None, [], []
    if v == "personal":
        return "company", (await _solo_tenant_id(user_id)) or viewer.tenant_id, [], []
    if v == "role":
        if not viewer.tenant_id:
            raise ValueError("role scope needs a workspace — your key's owner has no active tenant")
        if not roles:
            raise ValueError("role scope requires allowed_roles (workspace catalog tokens, e.g. 'title:cto')")
        return "role", viewer.tenant_id, roles, []
    if v == "account":
        if not viewer.tenant_id:
            raise ValueError("account scope needs a workspace — your key's owner has no active tenant")
        if user_id and user_id not in users:
            users.append(user_id)   # the contributor always keeps access to their own node
        return "account", viewer.tenant_id, [], users
    # 'private' | 'company' | anything else → the workspace brain
    return "company", viewer.tenant_id, [], []


async def _visible_ids(viewer: Viewer, ids: list[str]) -> set[str]:
    if not ids:
        return set()
    from graph.edges import get_subgraph
    g = await get_subgraph(viewer, ids)
    return {n["id"] for n in g["nodes"]}


async def _add_edge(a: str, b: str, edge_type: str, score: float = 0.9) -> bool:
    if edge_type not in EDGE_TYPES:
        return False
    kpool = await get_knowledge_pool()
    try:
        await kpool.execute(
            """INSERT INTO sb_edges (from_node, to_node, edge_type, score)
               VALUES ($1,$2,$3,$4)
               ON CONFLICT (from_node, to_node, edge_type) DO NOTHING""",
            a, b, edge_type, min(1.0, max(0.0, float(score))))
        return True
    except Exception as e:
        logger.warning(f"contrib: edge {a}->{b} ({edge_type}) failed: {e}")
        return False


async def upload_media(*, viewer: Viewer, user_id: str, filename: str, mime: str,
                       data: bytes, visibility: Optional[str] = None,
                       max_mb: int = 8) -> dict[str, Any]:
    """Archive an agent-uploaded file (original bytes + any text we can decode) as an
    sb_sources row — the raw layer a contributed decision node links back to. ZERO-LLM:
    no captioning, no transcription; the caller's LLM perceives the media itself."""
    if not data:
        return {"error": "empty file"}
    if len(data) > max_mb * 1024 * 1024:
        return {"error": f"file exceeds the {max_mb}MB tier cap"}
    import media_handlers
    modality = media_handlers.detect(filename or "") or "file"
    # Sources support public / personal / workspace scoping; fine-grained role/account
    # sharing applies at the NODE level (contribute_node), not the raw-source layer.
    v = (visibility or "private").lower()
    if v in ("role", "account"):
        return {"error": "role/account scopes apply to contribute_node; media uploads take "
                         "visibility private | personal | public"}
    vis, tenant_id, _roles, _users = await _resolve_scope(v, viewer, user_id)
    # Media (image/audio/video): archive bytes only — text stays empty on purpose (zero-LLM).
    # Text-ish files: keep a decoded snapshot so get_source_raw can serve it.
    text = ""
    if modality == "file":
        try:
            text = data.decode("utf-8", errors="ignore")[:2_000_000]
        except Exception:
            text = ""
    import billing as billing_mod
    # Meter storage against the OWNER's workspace even when the node is published 'public' (which
    # resolves tenant_id=None) — otherwise flipping visibility to public skipped byte metering + the
    # storage quota entirely (unbilled storage / quota-evasion).
    bill_tenant = tenant_id or getattr(viewer, "tenant_id", None)
    if bill_tenant:
        ok, why = await billing_mod.media_quota_ok(bill_tenant)
        if not ok:
            return {"error": why}
    import growth_audit
    source_id = await growth_audit.archive_source(
        f"upload://{filename or 'media'}", filename or "agent upload", text,
        tenant_id=tenant_id, visibility=vis, source_kind="upload",
        original_bytes=data, original_filename=filename, content_type=mime)
    if bill_tenant:
        try:
            await billing_mod.record_media(bill_tenant, minutes=0.0, bytes_stored=len(data))
        except Exception:
            pass
    return {"media_id": source_id, "source_id": source_id, "modality": modality,
            "visibility": vis, "bytes": len(data),
            "note": "Stored raw (zero-LLM). Extract its attributes with YOUR model, then "
                    "call match / contribute_node referencing this media_id."}


async def contribute_node(*, viewer: Viewer, user_id: str, client_id: str,
                          label: str, body: str, attributes: Any = None,
                          media_ids: Optional[list[str]] = None,
                          matched_node_ids: Optional[list[str]] = None,
                          links: Optional[list[dict]] = None,
                          visibility: Optional[str] = None,
                          allowed_roles: Optional[list] = None,
                          allowed_users: Optional[list] = None,
                          source_url: Optional[str] = None) -> dict[str, Any]:
    """Persist a caller-LLM conclusion as a knowledge node + its case graph."""
    label = (label or "").strip()[:MAX_LABEL]
    body = (body or "").strip()
    if not label or not body:
        return {"error": "label and body are required"}
    # Drop a non-public source_url before it's stored — a stored javascript:/data: value is an XSS
    # seed and an internal host is an SSRF seed (the node's source_url is fetched server-side on
    # enrich/refresh). Same guard as the ingest paths; the dev-API write path previously skipped it.
    if source_url:
        import ingest_guard
        source_url = ingest_guard.sanitize_source_url(source_url)
    if len(body) > MAX_BODY:
        return {"error": f"body exceeds {MAX_BODY // 1024}KB"}
    # The raw `attributes` blob is stored verbatim in sb_qa_nodes.metadata; without a cap it defeats
    # the body limit above (DB-bloat DoS). Bound its serialized size to the same MAX_BODY.
    if attributes is not None:
        try:
            if len(json.dumps(attributes)) > MAX_BODY:
                return {"error": f"attributes exceed {MAX_BODY // 1024}KB"}
        except (TypeError, ValueError, RecursionError):
            return {"error": "attributes must be JSON-serializable and reasonably sized"}
    try:
        vis, tenant_id, roles, users = await _resolve_scope(
            visibility, viewer, user_id, allowed_roles, allowed_users)
    except ValueError as e:
        return {"error": str(e)}
    # origin stays 'user_public'; create_node auto-flips it to 'user_accredited'
    # (authority tier 3) when the key owner is an admin-accredited author.
    origin = "user_public"

    attr_text = _render_attributes(attributes)
    answer = body if not attr_text else f"{body}\n\n{attr_text}"

    # Attribution: the key owner's profile (same as dashboard uploads).
    created_by = None
    try:
        from routers.ingest import _creator
        from auth import Principal
        created_by_d = await _creator(Principal(user_id=user_id, viewer=viewer, is_platform_admin=False))
        created_by = CreatedBy(**created_by_d) if created_by_d else None
    except Exception:
        created_by = CreatedBy(user_id=user_id)

    media_ids = [str(m) for m in (media_ids or []) if m][:8]
    # Ownership gate (audit 2026-07-09): media_ids[0] becomes the node's source_id and the rest wire
    # case-graph edges — an arbitrary UUID here would link the node to (and confirm the existence of)
    # another tenant's source row, bypassing the source_id scrub in routers/nodes._create. Every id
    # must be an UPLOADED source the key owner can actually see: public, in one of their workspaces,
    # or shared to them. One combined error for missing/foreign — no existence oracle.
    if media_ids:
        import uuid as _uuid
        try:
            [_uuid.UUID(m) for m in media_ids]
        except (ValueError, AttributeError, TypeError):
            return {"error": "media_ids must be UUIDs returned by upload_media"}
        tenants = [t for t in {getattr(viewer, "tenant_id", None), await _solo_tenant_id(user_id)} if t]
        kpool = await get_knowledge_pool()
        rows = await kpool.fetch(
            """SELECT source_id::text AS id FROM sb_sources
               WHERE source_id = ANY($1::uuid[]) AND source_kind = 'upload'
                 AND (visibility = 'public' OR tenant_id = ANY($2::uuid[])
                      OR $3::uuid = ANY(COALESCE(allowed_users, '{}')))""",
            media_ids, tenants, user_id)
        ok_ids = {r["id"] for r in rows}
        if any(m not in ok_ids for m in media_ids):
            return {"error": "one or more media_ids were not found among your uploads"}
    req = CreateNodeRequest(
        question=label, answer=answer, origin=origin, visibility=vis, tenant_id=tenant_id,
        allowed_roles=roles, allowed_users=users,
        created_by=created_by, author_type="agent",
        why_created=f"contributed via developer API ({client_id})",
        source_id=(media_ids[0] if media_ids else None), source_url=source_url,
        gen_model="api_contrib", gen_provider="dev_api")
    filled = {
        "question": label,
        "answer": answer,
        "context": answer,
        "label": label[:80],
        "hover_sentence": _first_sentence(body),
        "entities": [],
        "topic": None,
        "llm_completed_fields": [],
    }
    from graph.nodes import create_node
    node = await create_node(req, filled)
    qa_id = node["qa_id"]

    # Case metadata: the caller's free-form attribute structure, verbatim + provenance.
    try:
        meta = {"attributes": attributes, "contributed_by": client_id,
                "api_contrib": True, "media_ids": media_ids}
        kpool = await get_knowledge_pool()
        await kpool.execute("UPDATE sb_qa_nodes SET metadata = $2::jsonb WHERE qa_id = $1::uuid",
                            qa_id, json.dumps(meta, default=str))
    except Exception as e:
        logger.warning(f"contrib: metadata store failed for {qa_id}: {e}")

    # Case-graph edges: decision → confirmed matches (related) + explicit links.
    edges_made: list[dict[str, Any]] = []
    match_ids = [str(m) for m in (matched_node_ids or []) if m][:12]
    ok_ids = await _visible_ids(viewer, match_ids) if match_ids else set()
    for mid in match_ids:
        if mid in ok_ids and await _add_edge(qa_id, mid, "related", 0.95):
            edges_made.append({"to": mid, "type": "related"})
    link_list = [l for l in (links or []) if isinstance(l, dict)][:12]
    link_targets = [str(l.get("to_node")) for l in link_list if l.get("to_node")]
    ok_links = await _visible_ids(viewer, link_targets) if link_targets else set()
    for l in link_list:
        to = str(l.get("to_node") or "")
        et = str(l.get("edge_type") or "related")
        if to and to in ok_links and et in EDGE_TYPES:
            if await _add_edge(qa_id, to, et, float(l.get("score") or 0.9)):
                edges_made.append({"to": to, "type": et})

    return {"node_id": qa_id, "label": label, "visibility": vis,
            "source_id": req.source_id, "media_ids": media_ids,
            "edges": edges_made,
            "moderation": "public contributions are reviewed by admins" if vis == "public" else None}


async def link_nodes(*, viewer: Viewer, from_node: str, to_node: str,
                     edge_type: str = "related", score: float = 0.9) -> dict[str, Any]:
    if edge_type not in EDGE_TYPES:
        return {"error": f"edge_type must be one of {EDGE_TYPES}"}
    ok = await _visible_ids(viewer, [str(from_node), str(to_node)])
    if str(from_node) not in ok or str(to_node) not in ok:
        return {"error": "both nodes must exist and be visible to you"}
    made = await _add_edge(str(from_node), str(to_node), edge_type, score)
    return {"linked": made, "from_node": str(from_node), "to_node": str(to_node),
            "edge_type": edge_type}
