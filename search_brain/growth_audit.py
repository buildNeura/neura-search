"""
Growth audit + raw-archive layer (the SEPARATE cost-auditing storage, decoupled from the
search index). Two concerns:

1. Cost accounting + per-run audit log → `sb_growth_log` (SHARED DB). Every crawl run records
   trigger/source, provider/model, Tavily/Firecrawl/LLM calls, input/output tokens, USD, nodes
   created, status. Purge/rotate this freely without touching knowledge.
2. Raw-page archive + dedup → `sb_sources` + `sb_source_chunks` (KNOWLEDGE DB). Saves the raw
   page so we can re-extract later without re-crawling, and skips pages already crawled &
   unchanged (content-hash) so we never pay twice.
"""
from __future__ import annotations

import hashlib
import re
from typing import Optional
from urllib.parse import urlparse

from loguru import logger

from database import get_pool, get_knowledge_pool

# Approximate per-call non-LLM costs (USD); overridable via growth config in sb_settings.
DEFAULT_TAVILY_COST = 0.01
DEFAULT_FIRECRAWL_COST = 0.0          # self-hosted Firecrawl = no marginal API cost
DEFAULT_LLM_RATE_PER_MTOK = 0.90      # fallback blended $/1M tokens if not in provider_model_pricing
DEFAULT_RECRAWL_BASE_HOURS = 24       # first re-crawl cadence for a freshly-archived source (refresh_worker then adapts it)


def content_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _chunks(text: str, size: int = 1500) -> list[str]:
    text = (text or "").strip()
    return [text[i:i + size] for i in range(0, len(text), size)] if text else []


async def llm_cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost from provider_model_pricing (SHARED DB); fallback to a blended rate."""
    try:
        pool = await get_pool()
        row = await pool.fetchrow(
            "SELECT input_cost_per_million, output_cost_per_million FROM provider_model_pricing "
            "WHERE provider=$1 AND model_id=$2 ORDER BY last_fetched_at DESC LIMIT 1",
            provider, model)
        if row:
            return (float(row["input_cost_per_million"]) * (input_tokens or 0) / 1_000_000.0
                    + float(row["output_cost_per_million"]) * (output_tokens or 0) / 1_000_000.0)
    except Exception as e:
        logger.warning(f"llm_cost_usd lookup failed ({provider}/{model}): {e}")
    return (int(input_tokens or 0) + int(output_tokens or 0)) / 1_000_000.0 * DEFAULT_LLM_RATE_PER_MTOK


_TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
                    "gclid", "fbclid", "mc_cid", "mc_eid", "ref", "ref_src", "source",
                    "_ga", "igshid", "si", "spm"}


def canonical(url: str) -> str:
    """One page → one key. Folds the variants that made the SAME article look like new pages.

    canonical_url used to be stored as the raw URL, so 'example.com/a', 'www.example.com/a/'
    and the percent-encoded spelling of the same query were three different sources with three
    different node sets. Total: never raises, falls back to the input.
    """
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    try:
        s = urlsplit((url or "").strip())
        host = (s.hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        port = f":{s.port}" if s.port and s.port not in (80, 443) else ""
        path = re.sub(r"/+$", "", s.path or "") or "/"
        query = urlencode([(k, v) for k, v in parse_qsl(s.query, keep_blank_values=True)
                           if k.lower() not in _TRACKING_PARAMS])
        return urlunsplit(("https", host + port, path, query, ""))   # scheme+fragment dropped
    except Exception:
        return (url or "").strip()


async def find_unchanged_source(url: str, chash: str) -> Optional[str]:
    """If this URL was already crawled with the SAME content hash, return its source_id
    (and bump last_seen_at) so the caller can skip re-scrape/extract. Else None.

    Still worth calling — it saves the fetch. But it is an OPTIMISATION now, not the dedup
    guarantee: archive_source is idempotent on canonical_url, so two callers racing the same
    URL converge on one row whether or not either of them checked first.
    """
    if not url:
        return None
    kpool = await get_knowledge_pool()
    row = await kpool.fetchrow(
        "SELECT source_id, content_hash FROM sb_sources WHERE canonical_url=$1 "
        "ORDER BY crawled_at DESC LIMIT 1", canonical(url))
    if row and row["content_hash"] == chash:
        await kpool.execute("UPDATE sb_sources SET last_seen_at=NOW() WHERE source_id=$1", row["source_id"])
        return str(row["source_id"])
    return None


async def archive_source(url: str, title: str, markdown: str, *, tenant_id: Optional[str] = None,
                         visibility: str = "public", nodes_extracted: int = 0,
                         source_kind: str = "web", allowed_users: Optional[list[str]] = None,
                         original_bytes: Optional[bytes] = None, original_filename: Optional[str] = None,
                         content_type: Optional[str] = None, published_date: Optional[str] = None) -> str:
    """Persist the raw page (sb_sources + chunked sb_source_chunks) in the KNOWLEDGE DB. Returns source_id.

    For UPLOADS (source_kind='upload'): keeps the ORIGINAL bytes in MinIO too (a distinct upload layer),
    records the filename/content-type, and carries account-level sharing (allowed_users). Web-grow callers
    pass nothing extra and behave exactly as before."""
    kpool = await get_knowledge_pool()
    domain = ""
    try:
        domain = urlparse(url).netloc
    except Exception:
        pass
    # Normalize the publish date to a real date (YYYY-MM-DD) or None for the DATE column.
    _pub = None
    if published_date:
        try:
            import datetime as _dtp
            _pub = _dtp.date.fromisoformat(str(published_date)[:10])
        except (ValueError, TypeError):
            _pub = None
    # IDEMPOTENT ON CANONICAL URL. This used to INSERT unconditionally, so the same page became
    # a new source row — and therefore a whole new node set under new ids — every time anything
    # re-fetched it. Measured before the fix: 9,202 rows for 8,136 canonical URLs (1,066
    # redundant), one blog post ingested 17 times in a single day, and 5.2% of all live nodes
    # byte-identical duplicates of another node. Callers pre-checked with find_unchanged_source,
    # but a pre-check cannot survive two concurrent grows discovering the same URL — only the
    # constraint can, which is why the guarantee lives in the DB and not in the callers.
    chash = content_hash(markdown)
    canon = canonical(url)
    # Prior hash read BEFORE the upsert: DO UPDATE overwrites content_hash, so a RETURNING
    # comparison would always see the new value and never fire. A race here is benign — the
    # constraint still collapses the rows; only the "did the page change" decision is affected.
    _prev_hash = await kpool.fetchval(
        "SELECT content_hash FROM sb_sources WHERE canonical_url=$1 "
        "AND COALESCE(tenant_id,'00000000-0000-0000-0000-000000000000'::uuid) "
        "  = COALESCE($2::uuid,'00000000-0000-0000-0000-000000000000'::uuid)",
        canon, (tenant_id if tenant_id else None))
    row = await kpool.fetchrow(
        """INSERT INTO sb_sources
             (url, canonical_url, title, source_domain, content_hash, fetched_at, last_seen_at,
              crawled_at, tenant_id, visibility, index_status, nodes_extracted,
              recrawl_interval_hours, next_crawl_at, source_kind, allowed_users,
              original_filename, original_content_type, published_date)
           VALUES ($1,$14,$2,$3,$4,NOW(),NOW(),NOW(),$5,$6,'lazily_indexed',$7,
                   $8::int, NOW() + make_interval(hours => $8::int), $9, $10::uuid[], $11, $12, $13::date)
           ON CONFLICT (canonical_url, (COALESCE(tenant_id, '00000000-0000-0000-0000-000000000000'::uuid)))
           DO UPDATE SET last_seen_at = NOW(),
                         crawled_at   = NOW(),
                         title        = COALESCE(NULLIF(EXCLUDED.title,''), sb_sources.title),
                         content_hash = EXCLUDED.content_hash,
                         published_date = COALESCE(EXCLUDED.published_date, sb_sources.published_date)
           RETURNING source_id, (xmax = 0) AS inserted""",
        url, title, domain, chash,
        (tenant_id if tenant_id else None), visibility, int(nodes_extracted),
        DEFAULT_RECRAWL_BASE_HOURS, source_kind, (allowed_users or []),
        original_filename, content_type, _pub, canon)
    source_id, reused = row["source_id"], not row["inserted"]
    changed = reused and (_prev_hash != chash)
    if reused:
        # Same page again. Its chunks and snapshot are replaced below, so the old ones must go
        # or the source accumulates one full copy of itself per fetch.
        await kpool.execute("DELETE FROM sb_source_chunks WHERE source_id=$1", source_id)
        # If the CONTENT changed, the nodes extracted from the previous version describe text
        # that is no longer on the page — retire them so the re-extraction replaces rather than
        # duplicates. Guarded on a non-trivial body: a truncated or partial re-fetch must never
        # be able to delete a good node set. (A nav-only shell cannot reach here at all now —
        # clients/firecrawl rejects it before archiving.)
        if changed and len(markdown or "") >= 400:
            # SUPERSEDED, not removed. The previous version of a page described what that page
            # said at the time — provenance, trend work and as_of time-travel all need it, and
            # "the page changed" is not "the old text never existed". Marked superseded it stays
            # searchable and citable but ranks below the current version; marked removed it
            # vanished. valid_to is deliberately left NULL: that column is the TTL prune_expired
            # hard-deletes on, so writing it here would destroy the record on the next sweep.
            gone = await kpool.execute(
                "UPDATE sb_qa_nodes SET status='superseded' WHERE source_id=$1 "
                "AND status = 'active'", source_id)
            logger.info(f"archive_source: {url} changed — superseded prior nodes ({gone})")
    chunks = _chunks(markdown)
    for i, ch in enumerate(chunks):
        await kpool.execute(
            "INSERT INTO sb_source_chunks (source_id, ordinal, text) VALUES ($1,$2,$3)",
            source_id, i, ch)
    # MH2: keep a clean-text snapshot in MinIO so a citation resolves even if the live page 404s.
    try:
        from clients import minio_client
        key = f"snapshots/{source_id}.txt"
        minio_client.put_text(key, markdown or "")
        await kpool.execute("UPDATE sb_sources SET clean_text_ref=$2 WHERE source_id=$1", source_id, key)
    except Exception as e:
        logger.warning(f"archive_source: snapshot store failed for {url}: {e}")
    # Uploads: also retain the ORIGINAL file bytes so the uploaded document/media is never lost.
    if original_bytes:
        try:
            from clients import minio_client
            ext = ""
            if original_filename and "." in original_filename:
                ext = "." + original_filename.rsplit(".", 1)[-1].lower()
                # Keep only a clean short alphanumeric extension — a crafted filename can otherwise
                # push '/' or '..' into the object key (inert in S3, but keep keys well-formed).
                import re as _re
                if not _re.fullmatch(r"\.[a-z0-9]{1,8}", ext):
                    ext = ""
            okey = f"uploads/{source_id}/original{ext}"
            minio_client.put_bytes(okey, original_bytes, content_type or "application/octet-stream")
            await kpool.execute("UPDATE sb_sources SET original_ref=$2 WHERE source_id=$1", source_id, okey)
        except Exception as e:
            logger.warning(f"archive_source: original store failed for {original_filename}: {e}")
    return str(source_id)


async def log_run(*, trigger: str, source: str, query: str, provider: str, model: str,
                  tavily_calls: int = 0, tavily_cost: float = 0.0,
                  firecrawl_calls: int = 0, firecrawl_cost: float = 0.0,
                  llm_calls: int = 0, input_tokens: int = 0, output_tokens: int = 0,
                  llm_cost: float = 0.0, sources_found: int = 0, nodes_created: int = 0,
                  status: str = "success", error: Optional[str] = None,
                  duration_ms: Optional[int] = None, tenant_id: Optional[str] = None) -> None:
    """Write one row to the cost-audit log (SHARED DB). Best-effort — never raises."""
    total_cost = float(tavily_cost) + float(firecrawl_cost) + float(llm_cost)
    total_tokens = int(input_tokens or 0) + int(output_tokens or 0)
    try:
        pool = await get_pool()
        await pool.execute(
            """INSERT INTO sb_growth_log
                 (trigger, source, query, tenant_id, provider, model, tavily_calls, tavily_cost,
                  llm_calls, input_tokens, output_tokens, total_tokens, llm_cost, total_cost,
                  sources_found, nodes_created, status, error, duration_ms, finished_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,NOW())""",
            trigger, source, query, (tenant_id if tenant_id else None), provider, model,
            int(tavily_calls), tavily_cost + firecrawl_cost,  # fold firecrawl into the non-LLM cost column
            int(llm_calls), int(input_tokens or 0), int(output_tokens or 0), total_tokens,
            float(llm_cost), total_cost, int(sources_found), int(nodes_created),
            status, error, duration_ms)
    except Exception as e:
        logger.warning(f"growth log_run failed: {e}")
