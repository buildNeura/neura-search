"""
Q&A node persistence: Postgres (sb_qa_nodes) as the system of record + Qdrant
(sb_qa_questions) for the dense question vector. Reuses the shared asyncpg pool.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Optional

from loguru import logger

from database import get_knowledge_pool as get_pool  # knowledge tables live in the dedicated brain DB
from clients import embeddings
from clients import qdrant_client
from models import CreateNodeRequest, Viewer
from permissions.visibility import sql_clause

_AUTHORITY_TIER = {
    "scholarly": 3,
    "user_accredited": 3,
    "system": 2,
    "company": 2,
    "user_public": 1,
}


async def ensure_schema() -> None:
    """Idempotently add the INTERNAL-ONLY model-provenance columns (covers existing prod
    DBs, where brain_init only runs on a fresh volume). Called at startup; safe to repeat.
    These columns are never surfaced in any public payload — admin inspection only."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS gen_model TEXT;"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS gen_provider TEXT;"
            # Media provenance: the vision/STT model that perceived the raw image/audio/video
            # (NULL for text-only nodes). gen_model still records the text model that wrote the Q&A.
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS media_model TEXT;"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS media_provider TEXT;"
            # Real images from the source page (lead first); displayed as thumbnails in the viewer.
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS image_urls TEXT[];"
            # Account-level sharing (specific user_ids) — additive on top of public/company/role.
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS allowed_users UUID[] DEFAULT '{}';"
            # Raw upload layer on sb_sources: original bytes + clean text kept as a distinct upload layer.
            "ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS allowed_users UUID[] DEFAULT '{}';"
            "ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS source_kind VARCHAR(12) DEFAULT 'web';"
            "ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS original_ref TEXT;"
            "ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS original_filename TEXT;"
            "ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS original_content_type TEXT;"
            # Original PUBLISH date of the page (HTML meta/JSON-LD at scrape time). Held on the SOURCE
            # so every node tiled from it (blob + paras) inherits the same authoritative date.
            "ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS published_date DATE;"
            "UPDATE sb_qa_nodes SET gen_model='deepseek-ai/DeepSeek-V4-pro' WHERE gen_model IS NULL;")
        # FTS over the ANSWER body (answer-content retrieval) — lets a node match queries about any
        # facet in its text, not just its question. GIN index so the FTS is index-backed.
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sb_qa_answer_fts "
            "ON sb_qa_nodes USING gin (to_tsvector('english', answer));")
        # STORED tsvector columns (Tier-1 latency): ts_rank over an expression re-parses the text for
        # EVERY matching row (measured 0.55-0.7s per lexical leg at 13k matches); generated columns
        # precompute it once at write time so ranking reads a column. hybrid._lexical/_lexical_answer/
        # _phrase query these. Idempotent; the one-time table rewrite ran on prod 2026-07-14.
        await conn.execute(
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS question_tsv tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', coalesce(question, ''))) STORED;"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS answer_tsv tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', coalesce(answer, ''))) STORED;")
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sb_qa_question_tsv ON sb_qa_nodes USING gin (question_tsv);"
            "CREATE INDEX IF NOT EXISTS idx_sb_qa_answer_tsv ON sb_qa_nodes USING gin (answer_tsv);")
        # Page Partitioning schema (plan v3, docs/page-partitioning.md) — DARK: additive columns,
        # nothing writes them until sb_settings('tiling').enabled (Phase 2+). Mirrors migration
        # 077 / brain_init 013. node_kind: 'node' legacy | 'page' anchor | 'para' | 'excerpt'(deferred).
        await conn.execute(
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS node_kind VARCHAR(12) DEFAULT 'node';"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS page_no INT;"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS para_no INT;"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS seq INT;"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS tag_id TEXT;"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS para_hash TEXT;"
            # CONTENT date — the date the article/page itself carries (body text, URL path, or a
            # relative byline anchored to crawl time), NOT when we scraped it. Computed once at
            # write time (freshness.content_date, zero LLM); powers date badges, event-query
            # recency ranking, and date-range filtering. Precision: 'day' | 'month'.
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS content_date DATE;"
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS content_date_p VARCHAR(5);")
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sb_qa_content_date ON sb_qa_nodes (content_date) "
            "WHERE content_date IS NOT NULL;")
        await conn.execute(
            # page reconstruction + O(1) seq±1 neighbor expansion
            "CREATE INDEX IF NOT EXISTS idx_sb_qa_page_order ON sb_qa_nodes (source_id, seq) "
            "WHERE source_id IS NOT NULL AND node_kind = 'para';"
            # idempotency key per source generation (COALESCE: NULL page_no must collide, and plain
            # unique indexes treat NULLs as pairwise-distinct)
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_sb_qa_para_key ON sb_qa_nodes "
            "(source_id, (COALESCE(page_no, 0)), para_no) WHERE node_kind = 'para';"
            # human-citable positional tag {url8}:p{page}.{para} (I5) — NON-unique: the same tag is
            # legitimately shared across re-scrape generations AND across scopes (public vs a tenant's
            # private copy of the same URL). Durable identity is qa_id; intra-generation dedup is the
            # (source_id,page_no,para_no) unique index above. Drop any prior UNIQUE version first.
            "DROP INDEX IF EXISTS idx_sb_qa_tag;"
            "CREATE INDEX IF NOT EXISTS idx_sb_qa_tag ON sb_qa_nodes (tag_id) "
            "WHERE tag_id IS NOT NULL;"
            # I2 carry-over: previous generation's (para_hash -> qa_id) lookup
            "CREATE INDEX IF NOT EXISTS idx_sb_qa_para_hash ON sb_qa_nodes (source_id, para_hash) "
            "WHERE para_hash IS NOT NULL AND node_kind = 'para';")
        # I3 embedding cache — content-addressed; consulted for PUBLIC-visibility content only (T11).
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS sb_embed_cache ("
            " text_sha256 CHAR(64) PRIMARY KEY,"
            " vector REAL[] NOT NULL,"
            " created_at TIMESTAMPTZ DEFAULT NOW());")
        # Model column (cost audit 2026-07-25 §9.2 item 6): the key was text-only, so the planned
        # same-dimension voyage-4 → BGE-M3 swap (F3) would silently serve the OLD model's vectors
        # forever. Reads now filter by model; a swap just misses and lazily overwrites — no
        # truncate-and-pray migration step. Existing rows are all voyage-4, hence the default.
        await conn.execute(
            "ALTER TABLE sb_embed_cache ADD COLUMN IF NOT EXISTS "
            "model TEXT NOT NULL DEFAULT 'voyage-4';")


async def create_node(req: CreateNodeRequest, filled: dict[str, Any]) -> dict[str, Any]:
    """Insert a node, embed its question, upsert to Qdrant. Returns the node dict."""
    qa_id = str(uuid.uuid4())
    created_by = req.created_by.model_dump() if req.created_by else {}
    # Accredited verification: if this creator is verified, their nodes rank as accredited.
    if created_by.get("user_id"):
        try:
            import billing as _billing
            verified = (await _billing.get_setting("verified_authors", {})).get("ids") or []
            if created_by["user_id"] in verified:
                req.origin = "user_accredited"
                created_by["verification_status"] = "verified"
        except Exception:
            pass
    tier = _AUTHORITY_TIER.get(req.origin, 2)
    # Web-ingested nodes (grow / crawl / refresh / internal synthesis all use origin="system") get their
    # tier from the SOURCE DOMAIN's reputation, not the flat "system"→2 label — so gov/edu/journals rank
    # tier 3, reputable press/refs tier 2, and the general web tier 1 (instead of everything at tier 2).
    # Curated origins (company/scholarly/user_accredited/user_public) keep their explicit tier.
    if req.origin == "system" and req.source_url:
        try:
            from graph import authority
            tier = await authority.tier_for_url(req.source_url)
            # extraction-time bump: scholarly content signals (DOI/citations) in the text → tier 3 floor,
            # even on a non-.edu domain (a journal PDF on a .com, a cited whitepaper, etc.).
            sig = authority.signal_tier(filled.get("context") or filled.get("answer") or "")
            if sig > tier:
                tier = sig
        except Exception as e:
            logger.warning(f"domain tier classify failed ({req.source_url}): {e}")
    theme_source = "user" if req.theme else "llm"
    # CONTENT date (the article's own date — never our scrape time): body/URL signals; a relative
    # byline ("2 days ago") resolves against NOW because creation time IS crawl time here.
    _cdate, _cdate_p = None, None
    try:
        from retrieval import freshness as _freshness
        import datetime as _dtm
        _cdate, _cdate_p = _freshness.content_date(
            req.source_url or "",
            (filled.get("answer") or "") + " " + (filled.get("context") or ""),
            crawled=_dtm.date.today(), meta_date=req.published_date)
    except Exception:
        pass

    pool = await get_pool()
    # ON CONFLICT DO NOTHING (see the tail of the statement): idx_sb_qa_node_body_key makes a
    # byte-identical whole-page node for the same source a duplicate by definition, and a grow
    # that re-encounters unchanged content hits it constantly. Before this, that raised out of
    # the enrich task and the whole result was DROPPED — "grow: result enrich failed: duplicate
    # key" in prod — so the dedup constraint was silently costing us results it was only ever
    # meant to stop being stored twice. Re-inserting the same node is a no-op, not an error.
    async with pool.acquire() as conn:
        _inserted = await conn.fetchval(
            """
            INSERT INTO sb_qa_nodes (
                qa_id, question, answer, context, label, hover_sentence, entities, topic,
                source_url, origin, author_type, created_by, why_created, theme_source,
                llm_completed_fields, authority_tier, citation, coverage_origin,
                tenant_id, visibility, allowed_roles, modalities, provenance, status,
                gen_model, gen_provider, media_model, media_provider, image_urls, valid_to,
                allowed_users, source_id,
                node_kind, page_no, para_no, seq, tag_id, para_hash,
                content_date, content_date_p
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,
                $9,$10,$11,$12::jsonb,$13,$14,
                $15,$16,$17::jsonb,'user_created',
                $18,$19,$20,$21,$22::jsonb,'active',
                $23,$24,$25,$26,$27,$28,
                $29::uuid[],$30::uuid,
                $31,$32,$33,$34,$35,$36,
                $37,$38
            )
            ON CONFLICT DO NOTHING
            RETURNING qa_id
            """,
            qa_id,
            filled["question"],
            filled["answer"],
            filled.get("context"),
            filled.get("label"),
            filled.get("hover_sentence"),
            filled.get("entities") or [],
            filled.get("topic"),
            req.source_url,
            req.origin,
            req.author_type or req.origin,  # distinct author_type, defaults to origin
            json.dumps(created_by),
            req.why_created,
            theme_source,
            filled.get("llm_completed_fields") or [],
            tier,
            json.dumps(req.citation) if req.citation else None,
            req.tenant_id,
            req.visibility,
            req.allowed_roles or [],
            req.modalities or ["text"],
            json.dumps(filled.get("provenance")) if filled.get("provenance") else None,
            req.gen_model or "unknown",   # INTERNAL-ONLY model provenance (never public)
            req.gen_provider,
            req.media_model,              # vision/STT model for media nodes (NULL for text)
            req.media_provider,
            req.image_urls or [],         # real source-page images (lead first)
            req.valid_to,                 # TTL expiry (time-sensitive grows); NULL = evergreen
            req.allowed_users or [],      # account-level sharing (specific user_ids)
            req.source_id,                # link to archived raw source (uploads)
            req.node_kind or "node",      # Page Partitioning (v3): 'node'|'page'|'para'|'excerpt'
            req.page_no,
            req.para_no,
            req.seq,
            req.tag_id,                   # positional citation address {url8}:p{page}.{para}
            req.para_hash,                # carry-over identity (I2)
            _cdate,                       # CONTENT date (article's own date, never scrape time)
            _cdate_p,                     # 'day' | 'month' | NULL
        )
        if _inserted is None:
            # The row already existed (idx_sb_qa_node_body_key: same source, same kind, byte-
            # identical body). DO NOTHING stopped the crash that was dropping grown results, but
            # returning this qa_id anyway invented a node that does not exist — downstream then
            # indexed a phantom and Postgres rejected it: "sb_qa_sentences_qa_id_fkey … Key
            # (qa_id)=(…) is not present in sb_qa_nodes", six times in one grow, silently costing
            # those nodes their sentence vectors. Return the EXISTING row instead; "already have
            # it" must mean the caller gets the one we already have.
            _existing = await conn.fetchval(
                "SELECT qa_id::text FROM sb_qa_nodes WHERE source_id = $1::uuid "
                "AND node_kind = $2 AND md5(coalesce(answer,'')) = md5(coalesce($3,'')) LIMIT 1",
                req.source_id, (req.node_kind or "node"), filled.get("answer"))
            if _existing:
                logger.debug(f"create_node: identical node already stored, reusing {_existing}")
                # SAME SHAPE as the normal return — a caller must not have to know whether the
                # node was minted now or already held, only which id to use.
                return {
                    "qa_id": _existing,
                    "question": filled["question"],
                    "answer": filled["answer"],
                    "label": filled.get("label"),
                    "hover_sentence": filled.get("hover_sentence"),
                    "topic": filled.get("topic"),
                    "entities": filled.get("entities") or [],
                    "origin": req.origin,
                    "visibility": req.visibility,
                    "source_url": req.source_url,
                    "llm_completed_fields": filled.get("llm_completed_fields") or [],
                    "provenance": filled.get("provenance"),
                    "existing": True,
                }

    # Permission + ranking payload shared by every Qdrant point of this node (question, paraphrase
    # variants, and answer-sentence points). Built once so all channels filter identically.
    payload = {
        "node_id": qa_id,
        "tenant_id": req.tenant_id,
        "visibility": req.visibility,
        "allowed_roles": req.allowed_roles or [],
        "allowed_users": [str(u) for u in (req.allowed_users or [])],  # account-level sharing (string ids)
        "origin": req.origin,
        "authority_tier": tier,
        "status": "active",
        # Page Partitioning (v3): lets dense channels / rollback filter by kind server-side.
        "node_kind": req.node_kind or "node",
    }
    # Embed the question (+ up to 2 paraphrase variants for recall) and upsert to Qdrant with
    # the permission payload. Variant points carry node_id=qa_id so they resolve back to the node.
    try:
        variants = [v for v in (filled.get("variants") or []) if isinstance(v, str) and v.strip()][:2]
        texts = [filled["question"]] + variants
        # I3 embedding cache (Page Partitioning Phase 6). SECURITY T11: `public` is computed from
        # the REQUEST's row-derived scope (tiling passes the source row's visibility/tenant; the
        # client route scrubs tenancy from the principal) — NEVER a caller-supplied flag. Private/
        # tenant content always embeds fresh and never touches the shared cache (existence oracle).
        _cache_ok = (req.visibility == "public" and not req.tenant_id)
        from embed_cache import embed_documents as _embed_cached
        vecs = await _embed_cached(texts, public=_cache_ok)
        if vecs:
            pts = [(qa_id, vecs[0], payload)]
            for i, vv in enumerate(vecs[1:], 1):
                # variant point ids must be valid UUIDs (Qdrant); derive deterministically
                vid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{qa_id}:v{i}"))
                pts.append((vid, vv, {**payload, "is_variant": True}))
            await qdrant_client.upsert_points(pts)
    except Exception as e:  # node still exists in PG; index can be backfilled
        # RETRY ONCE. This except is why 4% of page nodes and 13% of para nodes have no vector: a
        # transient embed or Qdrant hiccup was logged and forgotten, the comment promised a
        # backfill that did not exist, and the node stayed lexical-only forever — invisible to
        # semantic search however well it matched. One retry catches the transient majority; the
        # repair function below handles whatever still slips through.
        logger.error(f"create_node: Qdrant upsert failed for {qa_id}: {e} — retrying once")
        try:
            import asyncio as _aio
            await _aio.sleep(0.5)
            from embed_cache import embed_documents as _embed_retry
            _v = await _embed_retry([texts[0]], public=_cache_ok)
            if _v:
                await qdrant_client.upsert_points([(qa_id, _v[0], payload)])
                logger.info(f"create_node: vector recovered on retry for {qa_id}")
        except Exception as e2:
            logger.error(f"create_node: vector STILL missing for {qa_id}: {e2}")

    # Precompute answer-sentence vectors for read-path highlighting (step 2) AND push them to Qdrant as
    # answer-content retrieval points (so the node is findable by its answer body, not just its question
    # — multi-facet recall). Passing `payload` enables the Qdrant side; reuses the permission payload
    # built above (falls back to a minimal public payload if the question upsert block failed early).
    try:
        from retrieval import sentence_index
        # Page Partitioning A12 cost dial: PARA nodes skip the Qdrant answer-sentence points by
        # default (a paragraph ~is~ its answer — the question point already covers it) but KEEP
        # the PG sentence vectors (payload=None) so read-path highlighting stays precomputed.
        # Fail-closed on the cheap side: if the setting can't be read, paras skip Qdrant points.
        _para_points = payload
        if (req.node_kind or "node") == "para":
            try:
                import tiling_ingest as _ti
                if not bool((await _ti.cfg_cached()).get("sentence_points")):
                    _para_points = None
            except Exception:
                _para_points = None
        await sentence_index.index_node(qa_id, filled.get("answer") or "", payload=_para_points)
    except Exception as e:
        logger.warning(f"create_node: sentence index failed for {qa_id}: {e}")

    return {
        "qa_id": qa_id,
        "question": filled["question"],
        "answer": filled["answer"],
        "label": filled.get("label"),
        "hover_sentence": filled.get("hover_sentence"),
        "topic": filled.get("topic"),
        "entities": filled.get("entities") or [],
        "origin": req.origin,
        "visibility": req.visibility,
        "source_url": req.source_url,
        "llm_completed_fields": filled.get("llm_completed_fields") or [],
        "provenance": filled.get("provenance"),
    }


async def backfill_missing_vectors(limit: int | None = None, batch_size: int = 200) -> dict:
    """Re-embed and upsert every active node whose vector never landed.

    Measured gap: 4% of `page` nodes and 13% of `para` nodes had no point in Qdrant. Those
    records are findable by keyword and invisible to semantic search — the worst kind of failure,
    because nothing in the result set says anything is missing.

    Idempotent and resumable: asks Qdrant which ids it already holds and only embeds the rest, so
    re-running is cheap and interrupting it costs nothing."""
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text id, question FROM sb_qa_nodes WHERE status='active' "
        "ORDER BY created_at DESC" + (f" LIMIT {int(limit)}" if limit else ""))
    scanned = repaired = failed = 0
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        scanned += len(chunk)
        try:
            have = await qdrant_client.retrieve_vectors([r["id"] for r in chunk])
        except Exception as e:
            logger.warning(f"backfill: retrieve failed for a batch, skipping: {e}")
            continue
        missing = [r for r in chunk if r["id"] not in (have or {}) and (r["question"] or "").strip()]
        if not missing:
            continue
        try:
            vecs = await embeddings.embed_documents([r["question"] for r in missing])
            pts = [(missing[j]["id"], vecs[j], {"node_id": missing[j]["id"]})
                   for j in range(len(missing)) if j < len(vecs)]
            if pts:
                await qdrant_client.upsert_points(pts)
                repaired += len(pts)
        except Exception as e:
            failed += len(missing)
            logger.warning(f"backfill: embed/upsert failed for {len(missing)} nodes: {e}")
        logger.info(f"backfill: {scanned}/{len(rows)} scanned, {repaired} repaired, {failed} failed")
    return {"scanned": scanned, "repaired": repaired, "failed": failed}


async def rebuild_raw_nodes(limit: int | None = None) -> dict[str, int]:
    """Backfill: recompute label + focused embed key for existing RAW nodes (no LLM-completed fields)
    from their stored title/content, and RE-EMBED — fixes meaningless legacy names ('Working as') and
    raises topical scores (the old key was title + a diluted 1k-char prose blob). Idempotent; safe to
    re-run. Approximate title = the old key's lead segment (it always led with the title)."""
    from generation.extract import raw_node_fields
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text, question, answer, context, tenant_id, visibility, allowed_roles, "
        "       origin, authority_tier "
        "FROM sb_qa_nodes WHERE status='active' "
        "  AND (llm_completed_fields IS NULL OR cardinality(llm_completed_fields)=0) "
        "ORDER BY created_at DESC" + (f" LIMIT {int(limit)}" if limit else ""))
    done = 0
    batch: list[tuple] = []   # (qa_id, question, payload) awaiting embed

    async def _flush():
        nonlocal batch
        if not batch:
            return
        try:
            vecs = await embeddings.embed_documents([q for (_id, q, _p) in batch])
            pts = [(batch[i][0], vecs[i], batch[i][2]) for i in range(len(batch)) if i < len(vecs)]
            if pts:
                await qdrant_client.upsert_points(pts)
        except Exception as e:
            logger.warning(f"rebuild_raw: embed/upsert batch failed: {e}")
        batch = []

    for r in rows:
        old_q = r["question"] or ""
        title = (old_q.split(". ", 1)[0] or "")[:120]
        content = r["answer"] or r["context"] or old_q
        f = raw_node_fields(content, title)
        await pool.execute(
            "UPDATE sb_qa_nodes SET label=$2, question=$3, topic=$4, entities=$5, hover_sentence=$6 "
            "WHERE qa_id=$1::uuid",
            r["qa_id"], f["label"], f["question"], f["topic"], f["entities"], f["hover_sentence"])
        payload = {"node_id": r["qa_id"], "tenant_id": r["tenant_id"], "visibility": r["visibility"],
                   "allowed_roles": r["allowed_roles"] or [], "origin": r["origin"],
                   "authority_tier": r["authority_tier"], "status": "active"}
        batch.append((r["qa_id"], f["question"], payload))
        done += 1
        if len(batch) >= 64:
            await _flush()
    await _flush()
    logger.info(f"rebuild_raw_nodes: relabeled + re-embedded {done} raw nodes")
    return {"rebuilt": done}


async def list_my_nodes(user_id: str, limit: int = 200) -> list[dict[str, Any]]:
    """Nodes this user saved/created, newest first — backs the viewer's 'Saved' pane."""
    if not user_id:
        return []
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text, label, answer, topic, source_url, visibility, created_at "
        "FROM sb_qa_nodes WHERE created_by->>'user_id'=$1 AND status='active' "
        "ORDER BY created_at DESC LIMIT $2",
        user_id, limit)
    out: list[dict[str, Any]] = []
    for r in rows:
        ans = (r["answer"] or "").strip()
        out.append({
            "qa_id": r["qa_id"],
            "label": r["label"] or (ans[:60] + ("…" if len(ans) > 60 else "")) or "Saved answer",
            "snippet": ans[:160] + ("…" if len(ans) > 160 else ""),
            "topic": r["topic"],
            "source_url": r["source_url"],
            "visibility": r["visibility"],
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        })
    return out


async def get_node(qa_id: str, viewer: Viewer) -> Optional[dict[str, Any]]:
    """Fetch a node by id, permission-checked (returns None if not visible)."""
    clause, params = sql_clause(viewer, next_param_idx=2)
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            f"""
            SELECT qa_id, question, answer, context, label, hover_sentence, topic,
                   entities, origin, visibility, source_url, why_created, modalities, image_urls,
                   metadata, llm_completed_fields, provenance, created_by, status,
                   superseded_by::text AS superseded_by,
                   canonical, COALESCE(array_length(endorsed_by, 1), 0) AS endorsed,
                   last_verified_at
            FROM sb_qa_nodes
            WHERE qa_id = $1 AND {clause}
            """,
            qa_id,
            *params,
        )
    if not row:
        return None
    d = dict(row)
    d["qa_id"] = str(d["qa_id"])
    return d


async def get_node_admin(qa_id: str) -> Optional[dict[str, Any]]:
    """Fetch a node WITHOUT visibility filtering (for owner/admin actions: flag/fix/remove)."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT qa_id, question, answer, context, label, hover_sentence, topic, entities, "
            "origin, visibility, source_url, created_by, status, flags FROM sb_qa_nodes WHERE qa_id=$1",
            qa_id)
    if not row:
        return None
    d = dict(row)
    d["qa_id"] = str(d["qa_id"])
    return d


async def add_flag(qa_id: str, flag: dict[str, Any]) -> bool:
    """Append a flag to flags[] (feedback loop, MH3). Returns False if the node is gone."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        res = await conn.execute(
            "UPDATE sb_qa_nodes SET flags = COALESCE(flags,'[]'::jsonb) || $2::jsonb WHERE qa_id=$1",
            qa_id, json.dumps([flag]))
    return res.endswith("1")


async def set_node_status(qa_id: str, status: str, superseded_by: Optional[str] = None) -> bool:
    """Bi-temporal close: set status, and for a REMOVAL also close valid_to and drop the dense
    point so it leaves retrieval. Reversible in PG.

    SUPERSEDED IS NOT REMOVAL, and it used to be treated as one — same valid_to stamp, same
    Qdrant delete — which made "a newer version exists" indistinguishable from "this is gone".
    That is wrong on the facts: a superseded claim was true when it was written and stays true
    ABOUT THAT TIME. It is the record behind provenance, trend work and as_of time-travel, and
    the whole point of as_of is to answer what was known on a date, which cannot work if the
    evidence has been withdrawn from the index. Worse, valid_to is the TTL prune_expired deletes
    on, so marking something superseded quietly queued it for reclamation.

    So supersession now keeps valid_to NULL and keeps the dense point. The node stays
    searchable and citable; the ranker demotes it (retrieval.quality) and the card carries
    superseded_by so a caller can say "as of March this was X, superseded in May by Y".
    Only a genuine removal closes the record.
    """
    removing = status != "superseded"
    pool = await get_pool()
    async with pool.acquire() as conn:
        if removing:
            res = await conn.execute(
                "UPDATE sb_qa_nodes SET status=$2, valid_to=NOW(), superseded_by=$3::uuid "
                "WHERE qa_id=$1", qa_id, status, superseded_by)
        else:
            res = await conn.execute(
                "UPDATE sb_qa_nodes SET status='superseded', superseded_by=$2::uuid, "
                "valid_to=NULL WHERE qa_id=$1", qa_id, superseded_by)
    if removing:
        await qdrant_client.delete_question(qa_id)   # supersession keeps its vector
    return res.endswith("1")


async def withdraw_source(url: str) -> int:
    """A web page now asks not to be indexed (meta robots noindex): what was kept from it leaves
    retrieval (status 'withdrawn', valid_to closed, dense points dropped). Only public web
    knowledge is touched, never a company's own. Returns how many nodes were withdrawn."""
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text AS id FROM sb_qa_nodes WHERE source_url = $1 AND status = 'active' "
        "AND visibility = 'public'", url)
    n = 0
    for r in rows:
        if await set_node_status(r["id"], "withdrawn"):
            n += 1
    if n:
        logger.info(f"withdrew {n} node(s) of {url}: the page now asks not to be indexed")
    return n


async def prune_expired(hard: bool = True) -> dict[str, Any]:
    """Remove time-sensitive nodes past their valid_to TTL so stale ephemera (yesterday's schedule,
    last hour's scores) don't bloat the graph — a smaller graph means less storage, faster ANN, and
    cheaper retrieval. ``hard`` deletes the PG rows + their edges + dense points (real shrink);
    ``hard=False`` only flips status→'expired' (instantly hidden from retrieval, fully reversible).
    Sector-agnostic: keyed purely on the node's own TTL, never on topic/sector."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT qa_id::text AS id FROM sb_qa_nodes "
            "WHERE valid_to IS NOT NULL AND valid_to < NOW() AND status='active'")
        ids = [r["id"] for r in rows]
        if not ids:
            return {"expired": 0, "hard": hard}
        if hard:
            # Serialize against edge writers (edges.build_edges / build_edges_for) via the shared
            # advisory lock, so a concurrent edge INSERT can't reference a node we delete here →
            # sb_edges_from_node_fkey. Edges deleted then nodes, both inside the locked txn.
            from graph.edges import EDGES_LOCK_KEY
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1)", EDGES_LOCK_KEY)
                await conn.execute(
                    "DELETE FROM sb_edges WHERE from_node = ANY($1::uuid[]) OR to_node = ANY($1::uuid[])", ids)
                await conn.execute("DELETE FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])", ids)
        else:
            await conn.execute("UPDATE sb_qa_nodes SET status='expired' WHERE qa_id = ANY($1::uuid[])", ids)
    for i in ids:                          # drop dense points either way so they leave retrieval
        try:
            await qdrant_client.delete_question(i)
        except Exception:
            pass
    logger.info(f"prune_expired: {'deleted' if hard else 'expired'} {len(ids)} stale TTL node(s)")
    return {"expired": len(ids), "hard": hard}


async def update_completion(qa_id: str, filled: dict[str, Any]) -> None:
    """Overwrite a node's generated fields (regenerate/fix) and re-embed its question."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE sb_qa_nodes SET question=$2, answer=$3, context=$4, label=$5, "
            "hover_sentence=$6, topic=$7, entities=$8, llm_completed_fields=$9, "
            "last_verified_at=NOW() WHERE qa_id=$1",
            qa_id, filled["question"], filled["answer"], filled.get("context"),
            filled.get("label"), filled.get("hover_sentence"), filled.get("topic"),
            filled.get("entities") or [], filled.get("llm_completed_fields") or [])
        # Persist the content (publish) date + precision when the caller resolved one — e.g. the deepen
        # scrape carries the page's HTML publish metadata, which the snippet-first create couldn't see.
        cd = filled.get("content_date")
        if cd:
            try:
                # asyncpg binds a DATE param as datetime.date even under an explicit ::date cast —
                # an ISO string here raised ('str' object has no attribute 'toordinal') and every
                # grown page silently lost its publish date.
                if isinstance(cd, str):
                    import datetime as _dt
                    cd = _dt.date.fromisoformat(cd[:10])
                await conn.execute(
                    "UPDATE sb_qa_nodes SET content_date=$2::date, content_date_p=$3 WHERE qa_id=$1",
                    qa_id, cd, (filled.get("content_date_p") or "day")[:5])
            except Exception as e:
                logger.warning(f"update_completion: content_date set failed for {qa_id}: {e}")
    try:
        vec = await embeddings.embed_documents([filled["question"]])
        if vec:
            row = await (await get_pool()).fetchrow(
                "SELECT tenant_id::text, visibility, allowed_roles, origin, authority_tier "
                "FROM sb_qa_nodes WHERE qa_id=$1", qa_id)
            await qdrant_client.upsert_question(qa_id, vec[0], {
                "node_id": qa_id, "tenant_id": row["tenant_id"], "visibility": row["visibility"],
                "allowed_roles": row["allowed_roles"] or [], "origin": row["origin"],
                "authority_tier": row["authority_tier"], "status": "active"})
    except Exception as e:
        logger.error(f"update_completion: re-embed failed for {qa_id}: {e}")
    # Answer changed → rebuild its sentence vectors for highlighting (step 2). Best-effort.
    try:
        from retrieval import sentence_index
        await sentence_index.index_node(qa_id, filled.get("answer") or "")
    except Exception as e:
        logger.warning(f"update_completion: sentence re-index failed for {qa_id}: {e}")


async def set_visibility(qa_id: str, visibility: str, tenant_id: Optional[str], anonymize: bool = False) -> bool:
    """MH1 publish toggle: change a node's visibility (private→role→public). On make-public with
    anonymize, strip the company/author provenance. Keeps the dense payload in sync.

    SECURITY (Page Partitioning): a node's page may also live as node_kind='para' siblings minted
    from the SAME source_id (second copies of the same content). Re-scoping the node WITHOUT
    cascading would leave those paragraphs at their old visibility — e.g. retracting public content
    to 'company' would keep every paragraph publicly searchable. So the re-scope cascades to the
    source's para/page nodes (only when this node itself is source-linked)."""
    pool = await get_pool()
    tid = None if visibility == "public" else tenant_id
    # Any re-scope away from plain company visibility must drop the website-embed publish flag too —
    # the embed serve-filter re-checks visibility (fail-closed), and this keeps the dense payload +
    # the tenant's /published list honest rather than leaving a stale flag behind.
    drop_embed = visibility != "company"
    clear_sql = ", metadata = (COALESCE(metadata,'{}'::jsonb) - 'embeddable')" if drop_embed else ""
    if anonymize:
        res = await pool.execute(
            f"UPDATE sb_qa_nodes SET visibility=$2, tenant_id=$3::uuid, created_by='{{}}'::jsonb, "
            f"author_type=origin{clear_sql} WHERE qa_id=$1", qa_id, visibility, tid)
    else:
        res = await pool.execute(
            f"UPDATE sb_qa_nodes SET visibility=$2, tenant_id=$3::uuid{clear_sql} WHERE qa_id=$1",
            qa_id, visibility, tid)
    payload = {"visibility": visibility, "tenant_id": tid}
    if drop_embed:
        payload["embeddable"] = False
    await qdrant_client.set_node_payload(qa_id, payload)
    # Cascade to the same source's partitioned nodes (para/page) so no paragraph is left behind at
    # a looser scope than the page it belongs to.
    src = await pool.fetchval("SELECT source_id::text FROM sb_qa_nodes WHERE qa_id=$1", qa_id)
    if src:
        sib = await pool.fetch(
            "SELECT qa_id::text AS id FROM sb_qa_nodes WHERE source_id=$1::uuid AND qa_id <> $2 "
            "AND node_kind IN ('para','page')", src, qa_id)
        if sib:
            await pool.execute(
                f"UPDATE sb_qa_nodes SET visibility=$2, tenant_id=$3::uuid{clear_sql} "
                f"WHERE source_id=$1::uuid AND qa_id <> $4 AND node_kind IN ('para','page')",
                src, visibility, tid, qa_id)
            for r in sib:
                await qdrant_client.set_node_payload(r["id"], payload)
    return res.endswith("1")


async def verify_author(user_id: str) -> int:
    """Accredit a creator (NH/authorship): mark their nodes verified + accredited (tier 3 boost).
    Returns count updated. Future nodes auto-accredit via the verified_authors setting."""
    pool = await get_pool()
    res = await pool.execute(
        "UPDATE sb_qa_nodes SET origin='user_accredited', author_type='user_accredited', "
        "authority_tier=3, created_by = jsonb_set(COALESCE(created_by,'{}'::jsonb), "
        "'{verification_status}', '\"verified\"') WHERE created_by->>'user_id' = $1", user_id)
    try:
        n = int(res.split()[-1])
    except Exception:
        n = 0
    # reflect the authority bump in the dense payload so ranking boosts apply
    rows = await pool.fetch("SELECT qa_id::text FROM sb_qa_nodes WHERE created_by->>'user_id'=$1", user_id)
    for r in rows:
        await qdrant_client.set_node_payload(r["qa_id"], {"origin": "user_accredited", "authority_tier": 3})
    return n


async def endorse(qa_id: str, by: str) -> bool:
    """Add an expert endorsement (NH4) — appended to endorsed_by[] (deduped)."""
    pool = await get_pool()
    res = await pool.execute(
        "UPDATE sb_qa_nodes SET endorsed_by = (SELECT ARRAY(SELECT DISTINCT unnest("
        "COALESCE(endorsed_by,'{}') || ARRAY[$2]))) WHERE qa_id=$1", qa_id, by)
    return res.endswith("1")


async def set_canonical(qa_id: str, value: bool) -> bool:
    """Pin/unpin a node as canonical (NH4) — boosts its ranking weight."""
    pool = await get_pool()
    res = await pool.execute("UPDATE sb_qa_nodes SET canonical=$2 WHERE qa_id=$1", qa_id, value)
    return res.endswith("1")


async def bump_usage(qa_ids: list[str]) -> None:
    """Increment usage_count for served nodes (MH7 most-used analytics) and stamp last_served_at —
    the DEMAND signal the refresh worker's eviction gate reads (F5): only sources with a recently
    SERVED node stay on the recrawl schedule. Same single UPDATE, no extra hot-path query.
    Best-effort."""
    if not qa_ids:
        return
    try:
        pool = await get_pool()
        await pool.execute(
            "UPDATE sb_qa_nodes SET usage_count = COALESCE(usage_count,0)+1, last_served_at = NOW() "
            "WHERE qa_id = ANY($1::uuid[])",
            qa_ids)
    except Exception:
        pass


async def fetch_nodes_by_ids(qa_ids: list[str], viewer=None) -> dict[str, dict[str, Any]]:
    """Bulk-fetch node bodies for a set of ids (used to hydrate search hits).

    SECURITY: pass `viewer` whenever the ids can be CLIENT-supplied — it applies the same
    visibility filter (permissions.visibility.sql_clause) as the rest of the graph, so a caller
    can't read another tenant's private/company/role/account node by passing its UUID (IDOR).
    Callers that already pre-intersect ids with a viewer-scoped retrieval may omit it."""
    if not qa_ids:
        return {}
    _cols = ("qa_id, question, answer, context, label, source_url, provenance, image_urls, "
             "topic, entities, metadata->>'item_url' AS item_url, "
             "node_kind, tag_id, source_id::text AS source_id, created_at, updated_at, "
             "content_date, content_date_p, superseded_by::text AS superseded_by")
    if viewer is not None:
        from permissions.visibility import sql_clause
        clause, params = sql_clause(viewer, next_param_idx=2)   # clause already includes status='active'
        sql = f"SELECT {_cols} FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[]) AND {clause}"
        args = [qa_ids, *params]
    else:
        sql = f"SELECT {_cols} FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[]) AND status = 'active'"
        args = [qa_ids]
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(sql, *args)
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = dict(r)
        d["qa_id"] = str(d["qa_id"])
        out[d["qa_id"]] = d
    return out


async def _stored_source_text(pool, source_id: str | None, snapshot_ref: str | None) -> str:
    """Reassemble a source's full clean text from storage: MinIO snapshot first
    (clean_text_ref / source_snapshot_ref), else the stored chunks in order."""
    ref = snapshot_ref
    if not ref and source_id:
        ref = await pool.fetchval("SELECT clean_text_ref FROM sb_sources WHERE source_id=$1::uuid", source_id)
    if ref:
        try:
            from clients import minio_client
            t = minio_client.get_text(ref) or ""
            if t.strip():
                return t
        except Exception:
            pass
    if source_id:
        try:
            chunks = await pool.fetch(
                "SELECT text FROM sb_source_chunks WHERE source_id=$1::uuid ORDER BY ordinal", source_id)
            return "".join(c["text"] or "" for c in chunks)
        except Exception:
            pass
    return ""


async def _live_fetch_and_archive(pool, qa_id: str, url: str, label: str, timeout: float) -> str:
    """Scrape a node's source_url live (self-hosted Firecrawl) → return the page's clean text, AND
    write it through: archive the page (sb_sources + chunks + MinIO) and backfill the node's source_id.
    So the FIRST reason over a never-archived grow-on-miss node scrapes once; every later one is instant,
    and the brain's broken node→source linkage heals incrementally. Best-effort: returns "" on failure."""
    try:
        from clients import firecrawl
        if not firecrawl.available():
            return ""
        page = await firecrawl.scrape(url, timeout=timeout)
    except Exception:
        return ""
    text = ((page or {}).get("markdown") or (page or {}).get("content") or "").strip()
    if len(text) < 200:                                    # nothing usable
        return ""
    title = (page or {}).get("title") or label or url
    try:                                                   # write-through: archive + backfill source_id
        import growth_audit
        sid = await growth_audit.archive_source(url, title, text, visibility="public", nodes_extracted=0)
        if sid:
            await pool.execute(
                "UPDATE sb_qa_nodes SET source_id=$1::uuid WHERE qa_id=$2::uuid AND source_id IS NULL",
                sid, qa_id)
    except Exception:
        pass                                               # archiving is a bonus; still return the text
    return text


async def _para_context(pool, viewer: Viewer, source_ids: list[str], query: str,
                        per_cap: int, anchors: dict[str, int]) -> dict[str, str]:
    """Paragraph ladder, rungs 1+2 (Page Partitioning): for TILED sources, build the raw context
    from the source's own para nodes ranked by cosine to the query — the ~100-token paragraphs
    that answer, each prefixed with its positional citation tag — instead of the head-truncated
    full page. Rung 2 adds the seq±1 neighbors of the best paragraph (and of the requesting node
    itself when it IS a para — ``anchors`` maps source_id -> that para's seq).

    Returns {source_id: excerpt_text}. A source ABSENT from the result means no adequate
    paragraph coverage (untiled source, embed failure, or top cosine under the floor) — the
    caller escalates to the full page (rung 3). Permission-scoped like the page path: paras the
    viewer can't see never enter the ranking."""
    if not source_ids or not (query or "").strip():
        return {}
    from config import get_settings
    s = get_settings()
    try:
        qvec = await embeddings.embed_query(query.strip())
    except Exception as e:
        logger.warning(f"para-context: query embed failed ({e}) — full-page fallback")
        return {}
    clause, params = sql_clause(viewer, next_param_idx=2)
    rows = await pool.fetch(
        f"""SELECT qa_id::text AS id, source_id::text AS sid, tag_id, seq, answer
            FROM sb_qa_nodes
            WHERE source_id = ANY($1::uuid[]) AND node_kind='para' AND seq IS NOT NULL
              AND status='active' AND {clause}
            ORDER BY source_id, seq""", source_ids, *params)
    if not rows:
        return {}
    vecs = await qdrant_client.retrieve_vectors([r["id"] for r in rows])
    import numpy as np
    qv = np.asarray(qvec, dtype=float)
    qv = qv / (np.linalg.norm(qv) + 1e-9)
    by_src: dict[str, list[tuple[float, dict]]] = {}
    by_seq: dict[str, dict[int, dict]] = {}
    for r in rows:
        d = dict(r)
        by_seq.setdefault(d["sid"], {})[d["seq"]] = d
        v = vecs.get(d["id"])
        if v is None:
            continue
        vv = np.asarray(v, dtype=float)
        cos = float(vv @ qv / (np.linalg.norm(vv) + 1e-9))
        by_src.setdefault(d["sid"], []).append((cos, d))

    out: dict[str, str] = {}
    for sid, scored in by_src.items():
        scored.sort(key=lambda x: -x[0])
        top = scored[0][0]
        anchor_seq = anchors.get(sid)
        if top < s.reason_para_floor and anchor_seq is None:
            continue                                       # rung 3: weak coverage → full page
        keep: dict[int, dict] = {}                         # seq -> para row
        for cos, d in scored[:s.reason_para_max]:
            if cos >= max(s.reason_para_floor, top - s.reason_para_band):
                keep[d["seq"]] = d
        # rung 2 — seq neighbors of the best para (only when it actually cleared the floor) + of
        # the anchor para (the retrieved node itself is always worth its surrounding context)
        centers = ([scored[0][1]["seq"]] if top >= s.reason_para_floor else []) \
                  + ([anchor_seq] if anchor_seq is not None else [])
        for c in centers:
            for n in (c - 1, c, c + 1):
                if n in by_seq.get(sid, {}):
                    keep.setdefault(n, by_seq[sid][n])
        cap = min(per_cap, s.reason_para_chars)            # paragraph-sized, not page-sized
        lines, spent = [], 0
        for seq in sorted(keep):                           # document order — reads like the page
            d = keep[seq]
            line = f"[{d['tag_id']}] {(d['answer'] or '').strip()}"
            if spent + len(line) > cap:
                if not lines:                              # a lone oversized para: clip, don't drop
                    lines.append(line[:cap].rstrip() + "…")
                break
            lines.append(line)
            spent += len(line) + 2
        if lines:
            out[sid] = "\n\n".join(lines)
    return out


async def fetch_source_texts(qa_ids: list[str], viewer: Viewer, per_cap: int,
                             total_budget: int, max_nodes: int, *, live_fetch: bool = True,
                             live_timeout: float = 14.0, query: Optional[str] = None) -> dict[str, str]:
    """RAW source context for a set of nodes (not the terse extracted answer), so reason/
    analyze/chat reason over the real page. Resolution per node:
      0. PARAGRAPH LADDER (when ``query`` given + source tiled): the source's para nodes ranked
         by query relevance, tagged with exact positions + seq-neighbor expansion — same answer,
         ~10-100x fewer prompt chars than the full page. Weak coverage escalates to:
      1. stored FULL text by the node's source_id (FK),
      2. stored text from an sb_sources row matching the node's source_url (the FK is often unset),
      3. if it still has only a LINK (grow-on-miss placeholders have a source_url but the page was
         never archived): scrape it LIVE and write it through (archive + backfill source_id).
    Permission-scoped via the node visibility clause (a node you can't see yields nothing).

    Bounded for prompt safety: at most `max_nodes` nodes get text, each capped at `per_cap` chars, and
    the running sum capped at `total_budget`. `qa_ids` order = priority (anchor/top/cited first).
    Returns {qa_id -> page_text}; nodes with no recoverable source are simply absent."""
    ids = [i for i in (qa_ids or []) if i][:max(0, max_nodes)]
    if not ids or per_cap <= 0 or total_budget <= 0:
        return {}
    pool = await get_pool()
    clause, params = sql_clause(viewer, next_param_idx=2)   # $1 = the id array
    # Permission-scope against sb_qa_nodes ALONE — sb_sources also has tenant_id/visibility, so a JOIN
    # would make the bare clause columns ambiguous. Resolve sources separately.
    rows = await pool.fetch(
        f"""SELECT qa_id::text AS id, source_id::text AS source_id, source_snapshot_ref,
                   source_url, label, node_kind, seq
            FROM sb_qa_nodes
            WHERE qa_id = ANY($1::uuid[]) AND status='active' AND {clause}""", ids, *params)
    meta = {r["id"]: dict(r) for r in rows}
    # Map source_url -> an archived source (handles the brain-wide unset source_id): match url OR
    # canonical_url, prefer rows that actually have stored text.
    urls = list({m["source_url"] for m in meta.values() if m.get("source_url")})
    url_src: dict = {}
    if urls:
        srows = await pool.fetch(
            """SELECT source_id::text AS id, url, canonical_url, clean_text_ref FROM sb_sources
               WHERE url = ANY($1::text[]) OR canonical_url = ANY($1::text[])""", urls)
        for r in srows:
            for key in (r["url"], r["canonical_url"]):
                if key and (key not in url_src or (r["clean_text_ref"] and not url_src[key][1])):
                    url_src[key] = (r["id"], r["clean_text_ref"])
    for m in meta.values():                                # recover unset FKs via the url match
        if not m["source_id"] and m.get("source_url") in url_src:
            sid, ref = url_src[m["source_url"]]
            m["source_id"] = sid
            m["source_snapshot_ref"] = m["source_snapshot_ref"] or ref

    # Phase 0 — paragraph ladder: query-relevant tagged paragraphs for tiled sources. Sources it
    # covers skip the full-page load entirely; the rest fall through to phases 1-2.
    para_ctx: dict[str, str] = {}
    if query:
        anchors = {m["source_id"]: m["seq"] for m in meta.values()
                   if m.get("node_kind") == "para" and m.get("source_id") and m.get("seq") is not None}
        src_ids = sorted({m["source_id"] for m in meta.values() if m.get("source_id")})
        try:
            para_ctx = await _para_context(pool, viewer, src_ids, query, per_cap, anchors)
        except Exception as e:
            logger.warning(f"para-context failed ({e}) — full-page fallback")
            para_ctx = {}

    # Phase 1 — resolve STORED text for every node the ladder didn't cover (fast: MinIO / chunks).
    resolved: dict[str, str] = {}
    for i in ids:
        m = meta.get(i)
        if not m:
            continue
        if m["source_id"] and m["source_id"] in para_ctx:
            resolved[i] = para_ctx[m["source_id"]]
            continue
        t = (await _stored_source_text(pool, m["source_id"], m["source_snapshot_ref"])).strip()
        if t:
            resolved[i] = t

    # Phase 2 — for nodes with only a LINK (no stored text), scrape live IN PARALLEL (bounded), so the
    # worst case is ~one timeout, not N×. Best-effort; blocked/anti-bot pages just fall back to the answer.
    if live_fetch:
        todo = [i for i in ids if i not in resolved
                and meta.get(i) and not meta[i]["source_id"] and meta[i].get("source_url")]
        if todo:
            sem = asyncio.Semaphore(4)
            async def _one(qid):
                async with sem:
                    return qid, await _live_fetch_and_archive(
                        pool, qid, meta[qid]["source_url"], meta[qid].get("label") or "", live_timeout)
            for qid, txt in await asyncio.gather(*[_one(i) for i in todo]):
                if (txt or "").strip():
                    resolved[qid] = txt.strip()

    # Apply the priority order + per-node/total budget. Paragraph excerpts are per-SOURCE, so when
    # several nodes cite the same page only the first carries the excerpt — the tags identify the
    # exact position regardless of which node cites them (a full page, by contrast, is attached per
    # node as before).
    out: dict[str, str] = {}
    spent = 0
    emitted_src: set[str] = set()
    for i in ids:
        if spent >= total_budget:
            break
        text = resolved.get(i)
        if not text:
            continue
        sid = (meta.get(i) or {}).get("source_id")
        if sid and sid in para_ctx:
            if sid in emitted_src:
                continue
            emitted_src.add(sid)
        budget = min(per_cap, total_budget - spent)
        clipped = text[:budget].rstrip()
        if len(text) > len(clipped):
            clipped += "…"
        out[i] = clipped
        spent += len(clipped)
    if para_ctx:
        n_para = sum(1 for i in out if (meta.get(i) or {}).get("source_id") in para_ctx)
        logger.info(f"para-context: {n_para}/{len(out)} nodes served paragraph excerpts "
                    f"({spent} chars total under a {total_budget} budget)")
    return out
