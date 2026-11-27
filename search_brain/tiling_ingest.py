"""
Page Partitioning — the secure tiling PRODUCER (Phase 2, docs/page-partitioning.md).

Turns an ARCHIVED source (upload / crawled page) into ordered, individually-searchable `node_kind='para'`
nodes by running the standalone tiler (tiling.py) over the source's PRISTINE MinIO snapshot (the raw
markdown stored verbatim by archive_source — NOT the fixed-1500-char sb_source_chunks, which are corrupted
for tiling per plan A2). Each quality tile becomes one para node with (page_no, para_no, seq), a positional
tag `{url8}:p{page}.{para}`, para_hash (carry-over identity), and its adopted images/videos.

THREAT MODEL (charter — verified in tests/test_tiling_ingest_security.py):
  T1  scope is read from the SOURCE ROW, never from caller-convenience defaults — a private/tenant source
      can never tile into public paras. The caller's scope args are ignored for the security-relevant
      fields; the row is authoritative.
  T3  within-SOURCE dedup only (para_hash set for THIS source) — never the old global lower(question)
      check, which was tenant-unscoped (cross-tenant existence side-channel).
  T5  hard caps: MAX_PARAS_PER_SOURCE, tiler's own MAX_TILES/MAX_INPUT — a hostile doc can't mint
      unbounded nodes/embeddings.
  T10 (Phase 3 carry-over) match set is same-source only here; cross-generation carry-over is same
      canonical_url AND same scope tuple — implemented in tiling_rescrape (Phase 3).
  T11 embedding cache is public-only (embed_cache enforces it).
Media URLs are http(s)-allowlisted by the tiler; nothing else reaches image_urls/metadata.videos.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional

from loguru import logger

import billing as billing_mod
import tiling as tiler
from database import get_knowledge_pool
from graph.nodes import create_node
from models import CreateNodeRequest, CreatedBy

TILING_DEFAULTS = {
    "enabled": False,             # DARK until an admin flips it (per-surface rollout)
    "max_paras_per_source": 400,  # T5: ceiling on para nodes minted from one source
    "max_per_source_results": 2,  # retrieval flood cap (Phase 4 consumer)
    "sentence_points": False,     # A12: paras skip Qdrant answer-sentence points (cost dial)
    "workers": 3,                 # background worker pool size (Phase 2d)
}


async def cfg() -> dict:
    c = await billing_mod.get_setting("tiling", {})
    return {**TILING_DEFAULTS, **(c or {})}


_cfg_cache: dict = {"at": 0.0, "v": None}


async def cfg_cached(ttl: float = 30.0) -> dict:
    """cfg() with a short TTL — for HOT paths (every hybrid.search reads the flood cap; a
    per-search sb_settings SELECT would tax the 0.15-0.4s latency budget for nothing)."""
    import time as _t
    now = _t.monotonic()
    if _cfg_cache["v"] is None or now - _cfg_cache["at"] > ttl:
        _cfg_cache["v"] = await cfg()
        _cfg_cache["at"] = now
    return _cfg_cache["v"]


async def enabled() -> bool:
    return bool((await cfg()).get("enabled"))


def _url8(canonical_url: str) -> str:
    """Stable tag prefix from the page's URL identity (NOT source_id — source_id changes every
    re-scrape generation, which would dangle every tag; the URL identity persists). I5."""
    return hashlib.sha256((canonical_url or "").encode("utf-8")).hexdigest()[:8]


async def _load_source(source_id: str) -> Optional[dict]:
    """Load the source's AUTHORITATIVE scope + text pointers. Scope comes from THIS row (T1)."""
    kpool = await get_knowledge_pool()
    row = await kpool.fetchrow(
        """SELECT source_id::text AS sid, canonical_url, url, title, clean_text_ref,
                  tenant_id::text AS tenant_id, visibility, allowed_users, source_domain, published_date
           FROM sb_sources WHERE source_id=$1::uuid""", source_id)
    if not row:
        return None
    d = dict(row)
    # FAIL-CLOSED scope normalization (charter: least privilege). A source row with a NULL/blank
    # visibility must NEVER default to 'public' when it carries a tenant_id — that would mint a
    # tenant's text into public paras the moment backfill touches a legacy/partially-written row.
    # No visibility + a tenant → 'company' (tenant-scoped); no visibility + no tenant → genuinely
    # public. All para minting reads this normalized value.
    if not (d.get("visibility") or "").strip():
        d["visibility"] = "company" if d.get("tenant_id") else "public"
    return d


async def _snapshot_text(src: dict) -> str:
    """The pristine raw markdown (MinIO snapshot). Fallback: joined chunks (already archived text)."""
    ref = src.get("clean_text_ref")
    if ref:
        try:
            from clients import minio_client
            txt = minio_client.get_text(ref)
            if txt and txt.strip():
                return txt
        except Exception as e:
            logger.warning(f"tiling: snapshot read failed for {src['sid']}: {e}")
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        "SELECT text FROM sb_source_chunks WHERE source_id=$1::uuid ORDER BY ordinal", src["sid"])
    return "\n\n".join(r["text"] for r in rows if r["text"])


async def _mint_para(src: dict, t, url8: str, kpool, *, origin: str,
                     cb, allowed_roles: Optional[list], modalities: Optional[list],
                     media_model: Optional[str], media_provider: Optional[str]) -> Optional[str]:
    """Create ONE fresh para node from a quality tile. Scope comes from the SOURCE ROW (T1) —
    `src` is always the authoritative _load_source() row, never caller args. Returns the new
    qa_id, or None (skipped / idempotent duplicate). Shared by tile_source (new-generation
    tiling) and retile_in_place (Phase 3b same-source refresh)."""
    visibility = src["visibility"] or "public"
    tenant_id = src["tenant_id"]
    allowed_users = [str(u) for u in (src["allowed_users"] or [])]
    f = tiler_fields(t, src.get("title") or "")
    if not f["question"] or len(f["question"]) < 3:
        return None
    tag_id = f"{url8}:p{t.page_no or 0}.{t.para_no}"
    mods = list(modalities or ["text"])
    if t.images and "image" not in mods:
        mods.append("image")
    if t.videos and "video" not in mods:
        mods.append("video")
    # The source's original publish date (from the page's HTML meta at scrape time) → every para tiled
    # from it carries the SAME authoritative content_date, so the workbench shows a date on every node.
    _pub = src.get("published_date")
    _pub = _pub.isoformat() if hasattr(_pub, "isoformat") else (str(_pub)[:10] if _pub else None)
    req = CreateNodeRequest(
        question=f["question"], answer=f["answer"], origin=origin, visibility=visibility,
        tenant_id=tenant_id, allowed_roles=allowed_roles or [], allowed_users=allowed_users,
        source_id=src["sid"], source_url=(src.get("url") or None), created_by=cb,
        modalities=mods, media_model=media_model, media_provider=media_provider,
        image_urls=[i["url"] for i in t.images] or None,
        gen_model="para", gen_provider="tiling",
        why_created="page-partitioning para (zero-LLM)",
        node_kind="para", page_no=t.page_no, para_no=t.para_no, seq=t.seq,
        tag_id=tag_id, para_hash=t.para_hash, published_date=_pub)
    filled = {"question": f["question"], "answer": f["answer"], "context": f["answer"],
              "label": f["label"], "hover_sentence": f["hover_sentence"], "topic": f["topic"],
              "entities": f["entities"], "llm_completed_fields": []}
    try:
        node = await create_node(req, filled)
        qa = node["qa_id"]
    except Exception as e:
        # A unique-index conflict (source_id, page_no, para_no) means this para already exists
        # for this generation — idempotent re-run, not an error.
        if "idx_sb_qa_para_key" in str(e) or "duplicate key" in str(e).lower():
            return None
        logger.warning(f"_mint_para: create_node failed for {src['sid']} p{t.page_no}.{t.para_no}: {e}")
        return None
    # The node now EXISTS + counts. The metadata write is a best-effort enrichment — a failure here
    # must NOT discard the created node (which would skip promotion/propagation for a single-para
    # source and leave a stale nodes_extracted counter).
    if t.videos or t.heading_path:       # videos ride in metadata (extract-mode convention)
        try:
            await kpool.execute(
                "UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{}'::jsonb) || $2::jsonb "
                "WHERE qa_id=$1::uuid", qa,
                json.dumps({"videos": t.videos, "heading_path": list(t.heading_path)}))
        except Exception as e:
            logger.warning(f"_mint_para: metadata write failed for {qa} (node kept): {e}")
    return qa


async def tile_source(source_id: str, *, allowed_roles: Optional[list] = None,
                      origin: str = "system", created_by: Optional[dict] = None,
                      modalities: Optional[list] = None, media_model: Optional[str] = None,
                      media_provider: Optional[str] = None, conf: Optional[dict] = None) -> int:
    """Tile ONE archived source into ordered para nodes. Returns the count created. Scope is taken
    from the source ROW (T1) — caller scope args are intentionally NOT trusted for visibility/tenant/
    allowed_users. `allowed_roles` is the one scope facet not stored on sb_sources, so it is accepted
    from the caller (the ingest resolver already derived it from the authenticated principal)."""
    conf = conf or await cfg()
    src = await _load_source(source_id)
    if not src:
        logger.warning(f"tile_source: source {source_id} not found")
        return 0

    # ---- T1: authoritative scope from the row, not the caller ----
    visibility = src["visibility"] or "public"
    tenant_id = src["tenant_id"]
    allowed_users = [str(u) for u in (src["allowed_users"] or [])]
    is_public = (visibility == "public" and not tenant_id)
    canonical = src.get("canonical_url") or src.get("url") or ""
    url8 = _url8(canonical)

    text = await _snapshot_text(src)
    if not text.strip():
        return 0
    tiles = tiler.tile(text, src.get("title") or "")
    quality = [t for t in tiles if t.quality][: int(conf["max_paras_per_source"])]   # T5
    if not quality:
        return 0

    cb = None
    if created_by:
        try:
            cb = CreatedBy(**created_by)
        except Exception:
            cb = None

    kpool = await get_knowledge_pool()

    # ---- I2 carry-over (re-scrape): reuse prior-generation paras by para_hash so a changed page only
    # re-embeds the DELTA (adaptive recrawl makes hot pages re-scrape sub-daily — this is the cost fix)
    # AND the qa_id survives (pins/ads/citations don't dangle). T10: carry-over runs for PUBLIC content
    # ONLY (visibility='public' AND tenant_id IS NULL) — the one scope with no ambiguity, so a private
    # para can never be carried into a public generation (or vice-versa). Non-public re-tiling embeds
    # fresh (rare; safe).
    prior: dict[str, str] = {}
    if is_public and canonical:
        try:
            rows = await kpool.fetch(
                """SELECT p.qa_id::text AS id, p.para_hash
                   FROM sb_qa_nodes p JOIN sb_sources s ON s.source_id = p.source_id
                   WHERE s.canonical_url = $1 AND p.node_kind = 'para' AND p.status = 'active'
                     AND p.source_id <> $2::uuid
                     AND p.visibility = 'public' AND p.tenant_id IS NULL""",
                canonical, source_id)
            for r in rows:
                if r["para_hash"]:
                    prior.setdefault(r["para_hash"], r["id"])
        except Exception as e:
            logger.warning(f"tile_source: carry-over lookup failed for {source_id}: {e}")

    seen_hash: set[str] = set()          # T3: within-SOURCE dedup only
    new_ids: list[str] = []
    carried_ids: list[str] = []
    for t in quality:
        if t.para_hash in seen_hash:     # exact-repeat inside this source (tiler already flags dups,
            continue                     # this is belt-and-braces)
        seen_hash.add(t.para_hash)
        # I2: carry a matching prior-generation para forward in place (no re-embed, same qa_id).
        if t.para_hash in prior:
            qa = prior[t.para_hash]
            tag_carry = f"{url8}:p{t.page_no or 0}.{t.para_no}"
            try:
                await kpool.execute(
                    "UPDATE sb_qa_nodes SET source_id=$2::uuid, seq=$3, page_no=$4, para_no=$5, "
                    "tag_id=$6, updated_at=NOW() WHERE qa_id=$1::uuid",
                    qa, source_id, t.seq, t.page_no, t.para_no, tag_carry)
                carried_ids.append(qa)
                new_ids.append(qa)
                continue
            except Exception as e:
                logger.warning(f"tile_source: carry-over update failed for {qa}: {e}")
                # fall through to create fresh
        qa = await _mint_para(src, t, url8, kpool, origin=origin, cb=cb,
                              allowed_roles=allowed_roles, modalities=modalities,
                              media_model=media_model, media_provider=media_provider)
        if qa:
            new_ids.append(qa)

    # I2: prior-generation paras NOT carried forward = content that disappeared on re-scrape → retire
    # them (supersede-by-generation, plan A5). Only public paras were eligible for carry-over, so only
    # those can be retired here — never touches another scope.
    stale = [qa for h, qa in prior.items() if qa not in set(carried_ids)]
    if stale:
        from graph.nodes import set_node_status
        for qa in stale:
            try:
                await set_node_status(qa, "removed")
            except Exception as e:
                logger.warning(f"tile_source: retire stale para {qa} failed: {e}")

    if new_ids:
        try:
            await kpool.execute("UPDATE sb_sources SET nodes_extracted=$2 WHERE source_id=$1::uuid",
                                source_id, len(new_ids))
        except Exception:
            pass
    # Phase 5: promote the source's page anchor (kind flip only, nothing deleted) and copy its
    # ranking signals onto the new paras (paras are excluded from analytics — scores are COPIED).
    if new_ids:
        try:
            await promote_anchor(source_id)
            from graph.analytics import propagate_para_scores
            await propagate_para_scores([source_id])
        except Exception as e:
            logger.warning(f"tile_source: anchor/score propagation failed for {source_id}: {e}")
    logger.info(f"tile_source: {len(new_ids)} para node(s) from source {source_id} "
                f"(public={is_public}, tiles={len(tiles)}, quality={len(quality)}, "
                f"carried={len(carried_ids)}, retired={len(stale)})")
    return len(new_ids)


async def promote_anchor(source_id: str) -> Optional[str]:
    """Phase 5: promote the source's most-used legacy blob node to node_kind='page' — the anchor
    that holds pagerank/edges and donates scores to its paras. PROMOTION ONLY: nothing is deleted,
    no scope changes. SECURITY: the candidate must match the SOURCE ROW's scope tuple, so a
    tenant's private node can never become (or leak through) the anchor of a public source."""
    src = await _load_source(source_id)
    if not src:
        return None
    kpool = await get_knowledge_pool()
    vis, tid = src["visibility"] or "public", src["tenant_id"]
    # Existing-anchor check is SCOPE-FILTERED too — a cross-scope 'page' row on the same source
    # (heterogeneous legacy data) must not satisfy the check and leave the correct-scope anchor
    # unpromoted (which would strand same-scope paras with no score donor).
    existing = await kpool.fetchval(
        "SELECT qa_id::text FROM sb_qa_nodes WHERE source_id=$1::uuid AND node_kind='page' "
        "AND status='active' AND visibility=$2 AND tenant_id IS NOT DISTINCT FROM $3::uuid LIMIT 1",
        source_id, vis, tid)
    if existing:
        return existing
    row = await kpool.fetchrow(
        """SELECT qa_id::text AS id FROM sb_qa_nodes
           WHERE source_id=$1::uuid AND node_kind='node' AND status='active'
             AND visibility = $2 AND tenant_id IS NOT DISTINCT FROM $3::uuid
           ORDER BY COALESCE(usage_count,0) DESC, created_at DESC LIMIT 1""",
        source_id, vis, tid)
    if not row:
        return None
    # Promote to page anchor AND backfill its content_date from the source's publish date if it lacks
    # one (the promoted blob may predate date capture) — so anchors carry a date like their paras do.
    await kpool.execute(
        "UPDATE sb_qa_nodes n SET node_kind='page', "
        "content_date=COALESCE(n.content_date, s.published_date), "
        "content_date_p=COALESCE(n.content_date_p, CASE WHEN s.published_date IS NOT NULL THEN 'day' END) "
        "FROM sb_sources s WHERE n.qa_id=$1::uuid AND s.source_id=$2::uuid", row["id"], source_id)
    try:
        from clients import qdrant_client
        await qdrant_client.set_node_payload(row["id"], {"node_kind": "page"})
    except Exception as e:
        logger.warning(f"promote_anchor: payload update failed for {row['id']}: {e}")
    return row["id"]


async def retile_in_place(source_id: str, new_text: str) -> dict:
    """Phase 3b: refresh_worker re-scrapes IN PLACE (SAME source_id, new content) — different
    semantics than grow's new-generation model. Diff the new tiling against the CURRENT paras of
    THIS source: same para_hash → keep the row (same qa_id — pins/citations survive; NO re-embed),
    repositioned; new paragraph → mint fresh; disappeared → retire (positions nulled so the
    idempotency slot frees up — retired rows must never squat (source_id,page,para)).
    SECURITY: the match set is THIS source_id only (same scope by construction — strictly tighter
    than T10); new paras take scope from the source row (T1); tiler bounds cap hostile content.
    Slot placement is TWO-PHASE (stage at negative para_no, then final) — a position swap between
    two kept paras would otherwise trip the unique index mid-flight."""
    src = await _load_source(source_id)
    if not src or not (new_text or "").strip():
        return {"kept": 0, "created": 0, "retired": 0}
    conf = await cfg()
    canonical = src.get("canonical_url") or src.get("url") or ""
    url8 = _url8(canonical)
    tiles = tiler.tile(new_text, src.get("title") or "")
    quality = [t for t in tiles if t.quality][: int(conf["max_paras_per_source"])]   # T5

    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        "SELECT qa_id::text AS id, para_hash FROM sb_qa_nodes "
        "WHERE source_id=$1::uuid AND node_kind='para' AND status='active'", source_id)
    by_hash: dict[str, str] = {}
    for r in rows:
        if r["para_hash"]:
            by_hash.setdefault(r["para_hash"], r["id"])

    seen: set[str] = set()
    kept: list[tuple[str, object]] = []      # (qa_id, tile) — same content, new position
    fresh: list = []                          # tiles to mint
    for t in quality:
        if t.para_hash in seen:
            continue
        seen.add(t.para_hash)
        qa = by_hash.get(t.para_hash)
        if qa:
            kept.append((qa, t))
        else:
            fresh.append(t)

    kept_ids = {qa for qa, _ in kept}
    gone = [r["id"] for r in rows if r["id"] not in kept_ids]

    # 1. stage kept rows out of the slot namespace (unique index: negative para_no can't collide)
    for i, (qa, _t) in enumerate(kept):
        await kpool.execute(
            "UPDATE sb_qa_nodes SET para_no=$2, page_no=NULL WHERE qa_id=$1::uuid", qa, -(i + 1))
    # 2. retire disappeared paras AND null their positions so their slots free up
    from graph.nodes import set_node_status
    for qa in gone:
        try:
            await set_node_status(qa, "removed")
            await kpool.execute(
                "UPDATE sb_qa_nodes SET page_no=NULL, para_no=NULL, seq=NULL WHERE qa_id=$1::uuid", qa)
        except Exception as e:
            logger.warning(f"retile: retire {qa} failed: {e}")
    # 3. place kept rows at their final new positions (same qa_id, no re-embed). RE-SYNC SCOPE from
    # the current source row (charter): if the source was re-scoped (e.g. public→company) between
    # scrapes, a kept paragraph must move with it — else the paragraph would linger at its old,
    # looser visibility while freshly-minted paras take the new scope (a partial-leak split brain).
    vis, tid = src["visibility"] or "public", src["tenant_id"]
    allowed_users = [str(u) for u in (src["allowed_users"] or [])]
    for qa, t in kept:
        await kpool.execute(
            "UPDATE sb_qa_nodes SET page_no=$2, para_no=$3, seq=$4, tag_id=$5, "
            "visibility=$6, tenant_id=$7::uuid, allowed_users=$8::uuid[], "
            "last_verified_at=NOW(), updated_at=NOW() WHERE qa_id=$1::uuid",
            qa, t.page_no, t.para_no, t.seq, f"{url8}:p{t.page_no or 0}.{t.para_no}",
            vis, tid, allowed_users)
        try:
            from clients import qdrant_client
            await qdrant_client.set_node_payload(qa, {"visibility": vis, "tenant_id": tid})
        except Exception as e:
            logger.warning(f"retile: payload re-sync failed for {qa}: {e}")
    # 4. mint the genuinely new paragraphs (embeds only the delta — the refresh cost fix)
    created = 0
    for t in fresh:
        if await _mint_para(src, t, url8, kpool, origin="system", cb=None,
                            allowed_roles=None, modalities=None,
                            media_model=None, media_provider=None):
            created += 1
    # Promote the anchor + copy its scores onto the (kept + new) paras, same as tile_source — else
    # refresh-minted paragraphs would serve at authority/pagerank/cluster = 0 until an unrelated
    # analytics sweep happened to touch this source.
    if kept or created:
        try:
            await promote_anchor(source_id)
            from graph.analytics import propagate_para_scores
            await propagate_para_scores([source_id])
        except Exception as e:
            logger.warning(f"retile: anchor/score propagation failed for {source_id}: {e}")
    logger.info(f"retile_in_place: {source_id} kept={len(kept)} created={created} retired={len(gone)}")
    return {"kept": len(kept), "created": created, "retired": len(gone)}


async def maybe_retile(source_id: Optional[str], new_text: str) -> None:
    """Flag-gated Phase 3b hook for refresh_worker: no-op while dark; never raises."""
    if not source_id:
        return
    try:
        if not await enabled():
            return
        await retile_in_place(source_id, new_text)
    except Exception as e:
        logger.warning(f"maybe_retile: failed for {source_id}: {e}")


async def backfill(*, batch: int = 20, pause_s: float = 1.0,
                   max_sources: Optional[int] = None) -> dict:
    """Phase 6: all-at-once backfill over existing sources (founder decision — batched/resumable).
    ADMIN-GATED at the route; this function assumes the caller already authorized. Resumable:
    cursor + counters live in sb_settings('tiling_backfill'); a crash or stop resumes where it
    left off. Stop switch: set {"stop": true} on that setting (checked every batch). Cost bounds:
    batches of `batch` sources with `pause_s` sleep between, tile_source's own T5 caps per source,
    and re-runs are ~free (idempotent unique-index skips before any embed). Scope is per-source
    from the row (T1) — public and tenant sources each tile into their own scope."""
    import asyncio as _asyncio
    state = await billing_mod.get_setting("tiling_backfill", {}) or {}
    if state.get("running"):
        return {"error": "backfill already running"}
    state.update({"running": True, "stop": False, "started_at_batch": 0})
    await billing_mod.set_setting("tiling_backfill", state)
    kpool = await get_knowledge_pool()
    cursor = state.get("cursor") or "00000000-0000-0000-0000-000000000000"
    processed = int(state.get("processed") or 0)
    created = int(state.get("created") or 0)
    try:
        while True:
            st = await billing_mod.get_setting("tiling_backfill", {}) or {}
            if st.get("stop"):
                break
            rows = await kpool.fetch(
                "SELECT source_id::text AS id FROM sb_sources WHERE source_id > $1::uuid "
                "ORDER BY source_id LIMIT $2", cursor, int(batch))
            if not rows:
                break
            for r in rows:
                try:
                    created += await tile_source(r["id"])
                except Exception as e:
                    logger.warning(f"backfill: tile_source {r['id']} failed: {e}")
                processed += 1
                cursor = r["id"]
                if max_sources and processed >= max_sources:
                    break
            # Re-read stop before the checkpoint write so a /stop issued DURING this batch is
            # PRESERVED (writing stop:False unconditionally here would clobber the admin's request
            # and the top-of-loop check would then never see it).
            cur = await billing_mod.get_setting("tiling_backfill", {}) or {}
            await billing_mod.set_setting("tiling_backfill", {
                "running": True, "stop": bool(cur.get("stop")), "cursor": cursor,
                "processed": processed, "created": created})
            if max_sources and processed >= max_sources or cur.get("stop"):
                break
            await _asyncio.sleep(max(0.0, pause_s))
    finally:
        await billing_mod.set_setting("tiling_backfill", {
            "running": False, "stop": False, "cursor": cursor,
            "processed": processed, "created": created})
    logger.info(f"tiling backfill: processed={processed} paras_created={created} cursor={cursor}")
    return {"processed": processed, "created": created, "cursor": cursor}


async def maybe_tile(source_id: Optional[str], *, origin: str = "system",
                     allowed_roles: Optional[list] = None, created_by: Optional[dict] = None,
                     modalities: Optional[list] = None, media_model: Optional[str] = None,
                     media_provider: Optional[str] = None) -> None:
    """Flag-gated background hook for the grow/crawl/refresh paths: when tiling is enabled and we have a
    real archived source_id, tile it into ordered para nodes (archive-FIRST — the source is already
    persisted, so paras get the correct source_id, killing the NULL-source_id disease). No-op when the
    flag is off or source_id is missing, so callers stay behavior-identical while dark. Never raises."""
    if not source_id:
        return
    try:
        if not await enabled():
            return
        await tile_source(source_id, allowed_roles=allowed_roles, origin=origin, created_by=created_by,
                          modalities=modalities, media_model=media_model, media_provider=media_provider)
    except Exception as e:
        logger.warning(f"maybe_tile: failed for {source_id}: {e}")


def tiler_fields(t, title: str) -> dict:
    """Build the para node's retrieval key from the tile. I1: key = title › heading path › lead, so
    a bare paragraph gets contextual grounding (measured win in generation/extract.raw_node_fields).
    Reuses raw_node_fields for the cleaned label/hover/entities/topic + focused embed key."""
    from generation.extract import raw_node_fields
    crumb = " › ".join([x for x in t.heading_path if x][:4])
    lead_title = (f"{title} › {crumb}" if crumb else title) if title else crumb
    f = raw_node_fields(t.text, lead_title, node_chars=tiler.HI, embed_chars=400)
    return f
