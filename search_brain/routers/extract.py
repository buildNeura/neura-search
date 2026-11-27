"""
Extract mode — zero-LLM structured page extraction, streamed as SSE.

GET /brain/graph/extract_page?url=&node=  → one EventSource stream that scrapes the
page, extracts EVERY record it declares (products, reviews, thread posts, jobs, …
via analysis/page_extract), persists each as a PUBLIC graph node (images + videos +
price/rating in metadata), and follows pagination automatically — items stream
one-by-one as each is persisted, page after page, until the catalog ends or the
safety cap. FREE for everyone (no LLM anywhere: cost = scrape + one embedding per
item), guarded by the same daily caps as grow. Sector-agnostic: kinds/verbs come
from the page's own schema.org types.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Optional
from urllib.parse import urlsplit

_ITEM_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]{1,}")


_PRICE_TOKEN_RE = re.compile(r"\$?[\d,]+\+?\Z")


def _is_chrome_item(item: dict) -> bool:
    """True when a page-record extractor captured page CHROME as if it were a product/listing — the
    stuff that surrounds the real content on a category/listing page: nav links ('Bottoms', 'Tops'),
    category tiles ('Casual Socks', 'Hoodies & Sweatshirts', 'Athletic & Walking Shoes'), footer
    links ('Contact Us', 'Gift Cards', 'Order Status'), price-range filter widgets ('$100', '$500'
    parsed with a bogus price), and form labels ('If your average balance is').

    Principle (verified against a full e-commerce page's extraction): a REAL item proves itself with
    at least one concrete signal — a product IMAGE, a substantive TEXT body (description/address), a
    RATING/review, an author/date, or a genuine PRICE whose name isn't itself a price token. Chrome
    has none: just a bare label (sometimes with a fake parsed price). Sector-agnostic — signal
    presence only, no vocabulary list. Order: accept on any real signal first, so a real item is
    never dropped; only bare labels and price-token names fall through to True."""
    if item.get("images"):                                    # a product image → real
        return False
    if len((item.get("text") or "").strip()) >= 40:           # description / address / body → real
        return False
    if any(item.get(k) is not None for k in ("rating", "review_count", "author", "date")):
        return False
    name = (item.get("name") or "").strip()
    if _PRICE_TOKEN_RE.match(name):                           # "$100", "$1000+" — a price-filter widget
        return True
    if item.get("price") is not None:                         # real priced product (name isn't a price)
        return False
    return True                                               # bare label: nav / category / footer link

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from loguru import logger

import billing as billing_mod
import growth_audit
import ingest_guard
from analysis import page_extract
from auth import Principal, current_principal
from clients import firecrawl
from config import get_settings
from database import get_knowledge_pool
from generation.extract import clean_key
from graph import edges as edges_mod
from graph.nodes import create_node
from models import CreateNodeRequest
from routers.graph_view import _client_ip

router = APIRouter(prefix="/brain", tags=["extract"])
_settings = get_settings()

EXTRACT_DEFAULTS = {"enabled": True, "max_items": 60, "max_pages": 30, "concurrency": 6}

# Strong refs for fire-and-forget tasks (asyncio only weak-refs create_task results —
# same GC gotcha/pattern as graphs/web_growth_graph._spawn).
_BG_TASKS: set = set()


def _spawn(coro) -> None:
    t = asyncio.create_task(coro)
    _BG_TASKS.add(t)
    t.add_done_callback(_BG_TASKS.discard)


async def _extract_cfg() -> dict:
    try:
        cfg = await billing_mod.get_setting("extract", EXTRACT_DEFAULTS)
        return {**EXTRACT_DEFAULTS, **(cfg or {})}
    except Exception:
        return dict(EXTRACT_DEFAULTS)


def _compose_answer(item: dict) -> str:
    """Verbatim, self-describing sentence from the item's own fields — no inference."""
    bits = [item["name"]]
    if item.get("price") is not None:
        cur = item.get("currency") or ""
        bits.append(f"listed at {item['price']:g} {cur}".strip())
    if item.get("rating") is not None:
        r = f"rated {item['rating']:g}/5"
        if item.get("review_count"):
            r += f" ({item['review_count']} reviews)"
        bits.append(r)
    if item.get("author"):
        bits.append(f"by {item['author']}")
    if item.get("date"):
        bits.append(f"({item['date']})")
    head = " — ".join([bits[0], ", ".join(bits[1:])]) if len(bits) > 1 else bits[0]
    text = (item.get("text") or "").strip()
    return f"{head}. {text}".strip()[:4000]


def _item_metadata(item: dict, page_url: str, page_no: int, extracted_at: str) -> dict:
    return {
        "extract_kind": item["kind"],
        "item_key": (item.get("url") or item["name"]).strip().lower(),
        "item_url": item.get("url") or None,
        "price": item.get("price"),
        "currency": item.get("currency"),
        "rating": item.get("rating"),
        "review_count": item.get("review_count"),
        "author": item.get("author"),
        "date": item.get("date"),
        "videos": item.get("videos") or [],
        "attrs": item.get("attrs") or {},
        "page_url": page_url,
        "page_no": page_no,
        "extracted_at": extracted_at,
    }


async def _existing_items(page_url: str) -> dict[str, dict]:
    """Previously extracted nodes for this page url, keyed by item_url|name — the
    upsert map that keeps re-extraction from duplicating (and refreshes prices)."""
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        """SELECT qa_id, question, metadata FROM sb_qa_nodes
           WHERE source_url = $1 AND status = 'active' AND metadata ? 'extract_kind'""",
        page_url)
    out: dict[str, dict] = {}
    for r in rows:
        meta = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else (r["metadata"] or {})
        # item_key = the exact upsert key _persist_item used (URL-less items key by NAME —
        # matching on question alone never hit, so every re-extraction duplicated them)
        key = (meta.get("item_key") or meta.get("item_url") or r["question"] or "").strip().lower()
        if key:
            out[key] = {"qa_id": str(r["qa_id"]), "metadata": meta}
    return out


async def _persist_item(item: dict, *, page_url: str, page_title: str, page_no: int,
                        source_id: Optional[str], existing: dict[str, dict],
                        extracted_at: str) -> Optional[dict]:
    """Upsert ONE extracted item as a public node → viewer card dict (or None)."""
    if _is_chrome_item(item):
        return None   # nav/footer link, not a product/listing — never persist (root-cause guard)
    key = (item.get("url") or item["name"]).strip().lower()
    meta = _item_metadata(item, page_url, page_no, extracted_at)
    kpool = await get_knowledge_pool()
    prev = existing.get(key)
    answer = _compose_answer(item)
    if prev:
        merged = {**prev["metadata"], **{k: v for k, v in meta.items() if v not in (None, [], {})}}
        await kpool.execute(
            """UPDATE sb_qa_nodes SET metadata = $2::jsonb, answer = $3, context = $3,
                      image_urls = $4, updated_at = NOW() WHERE qa_id = $1""",
            prev["qa_id"], json.dumps(merged), answer, item.get("images") or [])
        qa_id = prev["qa_id"]
    else:
        entities = [e for e in (item["name"], item.get("author"),
                                (item.get("attrs") or {}).get("brand")) if e][:6]
        creq = CreateNodeRequest(
            origin="system", visibility="public",
            source_url=page_url, source_id=source_id,
            citation={"url": item.get("url") or page_url, "title": page_title or item["name"]},
            image_urls=item.get("images") or None,
            modalities=(["text", "image"] + (["video"] if item.get("videos") else []))
            if item.get("images") or item.get("videos") else None,
            gen_model="extract", gen_provider="extract",
            why_created="extract",
        )
        filled = {
            "question": f"{item['name']}. {page_title}".strip(". "),   # embedding key
            "answer": answer,
            "context": answer,
            "label": clean_key(item["name"])[:40] or item["name"][:40],
            "hover_sentence": answer[:240],
            "topic": page_title[:80] or None,
            "entities": entities,
            "llm_completed_fields": [],
        }
        node = await create_node(creq, filled)
        qa_id = node["qa_id"]
        await kpool.execute("UPDATE sb_qa_nodes SET metadata = $2::jsonb WHERE qa_id = $1",
                            qa_id, json.dumps(meta))
        existing[key] = {"qa_id": qa_id, "metadata": meta}
    return {
        "id": qa_id,
        "label": item["name"][:80],
        "snippet": answer,
        "source_url": page_url,
        "item_url": item.get("url") or page_url,
        "lead_image": (item.get("images") or [None])[0],
        "image_urls": item.get("images") or None,
        "videos": item.get("videos") or [],
        "price": item.get("price"),
        "currency": item.get("currency"),
        "rating": item.get("rating"),
        "review_count": item.get("review_count"),
        "author": item.get("author"),
        "date": item.get("date"),
        "kind": item["kind"],
        "match": "extracted",
        "score": 1.0,
        "new": not bool(prev),
    }


def _item_key(item: dict) -> str:
    return (item.get("url") or item["name"]).strip().lower()


def _signal_count(res: dict) -> int:
    """How many items carry a real record signal (image | price | rating) — the measure of a
    genuine extraction vs a nav/footer shell. Used to decide whether a full render beat the direct fetch."""
    return sum(1 for it in (res.get("items") or [])
               if it.get("images") or it.get("price") is not None or it.get("rating") is not None)


def _preview_card(item: dict, page_url: str, page_no: int) -> dict:
    """The viewer card built straight from the EXTRACTED item — no DB, no embedding — so records
    render the instant the page is parsed. `id` is null until persistence binds it (item_bound)."""
    return {
        "id": None,
        "key": _item_key(item),
        "label": item["name"][:80],
        "snippet": _compose_answer(item),
        "source_url": page_url,
        "item_url": item.get("url") or page_url,
        "lead_image": (item.get("images") or [None])[0],
        "image_urls": item.get("images") or None,
        "videos": item.get("videos") or [],
        "price": item.get("price"),
        "currency": item.get("currency"),
        "rating": item.get("rating"),
        "review_count": item.get("review_count"),
        "author": item.get("author"),
        "date": item.get("date"),
        "kind": item["kind"],
        "match": "extracted",
        "score": 1.0,
        "pending": True,
    }


async def _link_items(ids: list[str], launch_node_id: Optional[str]) -> None:
    """Star same_source edges (first item ↔ rest, + launch node), then semantic edges."""
    if not ids:
        return
    kpool = await get_knowledge_pool()
    hub = ids[0]
    pairs = [(hub, other) for other in ids[1:]]
    if launch_node_id:
        pairs.append((launch_node_id, hub))
    for a, b in pairs:
        try:
            await kpool.execute(
                """INSERT INTO sb_edges (from_node, to_node, edge_type, score)
                   VALUES ($1,$2,'same_source',1.0)
                   ON CONFLICT (from_node, to_node, edge_type) DO NOTHING""", a, b)
        except Exception:
            pass
    try:
        await edges_mod.build_edges_for(ids)
    except Exception as e:
        logger.warning(f"extract: semantic edges failed: {e}")


async def _teach_verb(launch_node_id: str, kind: str, verb: str) -> None:
    """Persist the detected verb on the launching node so its button reads
    'Start shopping'/'Extract reviews'/… on future renders (data-driven label)."""
    try:
        kpool = await get_knowledge_pool()
        await kpool.execute(
            """UPDATE sb_qa_nodes
               SET metadata = COALESCE(metadata, '{}'::jsonb) || $2::jsonb WHERE qa_id = $1""",
            launch_node_id, json.dumps({"page_kind": kind, "page_verb": verb}))
    except Exception:
        pass


def _same_site(a: str, b: str) -> bool:
    try:
        return urlsplit(a).netloc.lower() == urlsplit(b).netloc.lower()
    except Exception:
        return False


@router.get("/graph/extract_page")
async def graph_extract_page(
    request: Request,
    url: str = Query(..., description="page to extract structured records from"),
    node: str = Query("", description="optional launching node id — linked to the extracted items"),
    principal: Principal = Depends(current_principal),
) -> StreamingResponse:
    """Zero-LLM structured extraction of a whole listing — every page of it — streamed
    item-by-item as SSE. Free for all users (same cost guards as grow)."""
    cfg = await _extract_cfg()
    if not cfg.get("enabled", True):
        raise HTTPException(status_code=503, detail="Extract mode is disabled.")
    if not (url or "").lower().startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="A full http(s) page URL is required.")
    # SSRF guard: this URL is fetched server-side by Firecrawl. Reject non-public targets (cloud
    # metadata, loopback, RFC1918/link-local, internal docker service names) — same guard as ingest.
    safe = ingest_guard.sanitize_source_url(url)
    if not safe:
        raise HTTPException(status_code=400, detail="That URL can't be extracted.")
    url = safe
    tid = principal.viewer.tenant_id
    if not principal.is_anonymous and tid:
        if await billing_mod.growth_count_today(tid) >= _settings.sb_growth_daily_cap:
            raise HTTPException(status_code=429, detail="Daily extraction limit reached for this account.")
        await billing_mod.log_growth(tid, f"extract:{url}")
    else:
        ip = _client_ip(request)
        if not await billing_mod.anon_grow_allow(ip):
            raise HTTPException(status_code=429, detail="Too many extractions today — please try again tomorrow.")

    max_pages = max(1, int(cfg.get("max_pages") or 30))
    max_items = max(1, int(cfg.get("max_items") or 60))
    concurrency = max(1, int(cfg.get("concurrency") or 6))
    launch_node = (node or "").strip() or None

    async def gen():
        from datetime import datetime, timezone
        yield "data: " + json.dumps({"type": "start", "url": url}) + "\n\n"
        all_ids: list[str] = []
        seen_keys: set[str] = set()
        seen_hashes: set[str] = set()
        seen_urls: set[str] = {url}
        page_url: Optional[str] = url
        page_no, kind, verb, title = 0, "item", page_extract.KIND_VERBS["item"], ""
        existing: dict[str, dict] = {}
        prefer_render = False   # once a page needed the browser render, the site's later pages go straight to it
        try:
            while page_url and page_no < max_pages:
                page_no += 1
                # Show skeleton cards immediately — the fetch below can be a slow browser render
                # (client-rendered catalogs, ~10-20s). Without this the user stares at an empty
                # grid; the skeletons clear as real cards arrive.
                yield "data: " + json.dumps({"type": "rendering", "text": (
                    "Fetching the page…" if page_no == 1 else f"Fetching page {page_no}…")}) + "\n\n"
                page = await firecrawl.scrape_structured(page_url, prefer_render=prefer_render)
                if not page:
                    yield "data: " + json.dumps({"type": "note", "text": (
                        "The page couldn't be fetched (the site's robots.txt asks crawlers not to, "
                        "it refused, or it is empty)." if page_no == 1
                        else f"Page {page_no} couldn't be fetched — stopping here.")}) + "\n\n"
                    break
                said_no = firecrawl.answer_was_no(page)
                if said_no:
                    yield "data: " + json.dumps({"type": "note", "text": (
                        ("This site refuses automated reading, so its pages are left alone."
                         if said_no == "refused" else
                         "That page asks search engines not to keep it, so it is left alone."
                         if said_no == "noindex" else "That page no longer exists.")
                        if page_no == 1 else f"Page {page_no} couldn't be fetched — stopping here.")}) + "\n\n"
                    break
                if page.get("via") == "render" and not prefer_render:
                    prefer_render = True   # this site builds its pages in the browser
                chash = growth_audit.content_hash(page.get("markdown") or page.get("raw_html") or "")
                if chash in seen_hashes:
                    break                                     # site loops the last page — done
                seen_hashes.add(chash)
                res = page_extract.extract_from_page(page, max_items=max_items)
                # Client-rendered catalogs serve an empty shell (or footer furniture) to a plain
                # fetch — the records only exist after JS runs. When the cheap direct fetch
                # yields nothing extractable, retry ONCE with the full browser render before
                # giving up (marks.com PLPs: 0 real items direct → 24 products rendered).
                if page.get("via") == "direct" and page_extract.weak_extraction(res):
                    yield "data: " + json.dumps({"type": "rendering", "text": (
                        "Loading the full catalog — this page builds its products in the browser, "
                        "so give it a few seconds…")}) + "\n\n"
                    rendered = await firecrawl.scrape_structured(page_url, prefer_render=True)
                    if rendered:
                        res2 = page_extract.extract_from_page(rendered, max_items=max_items)
                        # adopt the render when it's genuinely better — real records, or simply more
                        # record-signal than the direct shell (never just "more rows", which rewards nav)
                        if not page_extract.weak_extraction(res2) or (
                                _signal_count(res2) > _signal_count(res)):
                            page, res = rendered, res2
                            prefer_render = True
                            chash = growth_audit.content_hash(
                                page.get("markdown") or page.get("raw_html") or "")
                            seen_hashes.add(chash)
                # REFUSE to stream a nav/footer shell: if the best we have is still weak AND looks
                # like site chrome (the render failed or was too slow to load products), show nothing
                # rather than dumping "Order Status / Careers / Privacy Policy" as if they were records.
                if page_extract.weak_extraction(res) and page_extract.looks_like_nav(res["items"], page["url"]):
                    yield "data: " + json.dumps({"type": "note", "text": (
                        "This page’s products didn’t finish loading (it renders them in the browser). "
                        "Please try Extract again in a moment." if page_no == 1
                        else f"Page {page_no}’s content didn’t load — stopping here.")}) + "\n\n"
                    break
                items = [it for it in res["items"]
                         if ((it.get("url") or it["name"]).strip().lower()) not in seen_keys
                         and not _is_chrome_item(it)]   # drop nav/footer links captured as items
                if page_no == 1:
                    kind, verb, title = res["kind"], res["verb"], page.get("title") or ""
                    yield "data: " + json.dumps({"type": "kind", "kind": kind, "verb": verb,
                                                 "title": title, "tier": res["tier"]}) + "\n\n"
                    if launch_node and items:
                        await _teach_verb(launch_node, kind, verb)
                if not items:
                    if page_no == 1:
                        md = page.get("markdown") or ""
                        raw = page.get("raw_html") or ""
                        blocked = (len(md) < 200 and len(raw) < 3000)   # anti-bot wall (e.g. Yelp) → tiny body
                        yield "data: " + json.dumps({"type": "note", "text": (
                            "This site blocks automated extraction, so its listings can’t be read here — "
                            "open it directly to browse them." if blocked else
                            "No structured records found on this page — it may be an article "
                            "rather than a listing.")}) + "\n\n"
                    break
                if res["tier"] in ("dom", "markdown") and page_no == 1:
                    yield "data: " + json.dumps({"type": "note", "text": (
                        f"No structured markup — extracted {len(items)} records from repeated "
                        "page blocks (fields may be partial).")}) + "\n\n"
                for it in items:
                    seen_keys.add((it.get("url") or it["name"]).strip().lower())

                # STREAM CARDS FIRST — before ANY DB work — so the first product paints the instant
                # the page is parsed. Archiving + the existing-items lookup (both slow) happen AFTER,
                # gating only the background persistence, never the render.
                for it in items:
                    yield "data: " + json.dumps({"type": "item",
                                                 "item": _preview_card(it, page["url"], page_no),
                                                 "page": page_no}) + "\n\n"
                    await asyncio.sleep(0)

                # archive once per page (skip when content is unchanged from a prior run)
                source_id = await growth_audit.find_unchanged_source(page["url"], chash)
                if not source_id:
                    try:
                        source_id = await growth_audit.archive_source(
                            page["url"], page.get("title") or "", page.get("markdown") or "",
                            visibility="public", nodes_extracted=len(items))
                    except Exception as e:
                        logger.warning(f"extract: archive failed for {page['url']}: {e}")
                        source_id = None
                existing = await _existing_items(page["url"])
                extracted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

                # persist concurrently (embedding latency hidden), bind each id as it completes
                sem = asyncio.Semaphore(concurrency)

                async def _one(it: dict):
                    key = _item_key(it)
                    async with sem:
                        try:
                            card = await _persist_item(
                                it, page_url=page["url"], page_title=page.get("title") or title,
                                page_no=page_no, source_id=source_id, existing=existing,
                                extracted_at=extracted_at)
                            return key, card
                        except Exception as e:
                            logger.warning(f"extract: persist failed for {it.get('name')}: {e}")
                            return key, None

                page_ids: list[str] = []
                for fut in asyncio.as_completed([_one(it) for it in items]):
                    key, card = await fut
                    if not card:
                        yield "data: " + json.dumps({"type": "item_fail", "key": key}) + "\n\n"
                        continue
                    page_ids.append(card["id"])
                    yield "data: " + json.dumps({"type": "item_bound", "key": key,
                                                 "id": card["id"], "new": card["new"]}) + "\n\n"
                    await asyncio.sleep(0.01)                 # flush bind-by-bind
                all_ids.extend(page_ids)
                _spawn(_link_items(page_ids, launch_node if page_no == 1 else None))

                pagination = res.get("pagination")
                next_url = (pagination or {}).get("next_url")
                if next_url and _same_site(next_url, url) and next_url not in seen_urls:
                    seen_urls.add(next_url)
                    page_url = next_url
                    yield "data: " + json.dumps({
                        "type": "page", "page": page_no,
                        "of_estimate": (pagination or {}).get("pages_estimate"),
                        "next": True}) + "\n\n"
                else:
                    page_url = None
        except Exception as e:
            # Detail to the server log only — the raw exception text can carry internal paths / DSN
            # fragments / query strings, so the client gets a generic message (no info disclosure).
            logger.warning(f"extract: stream failed for {url}: {e}")
            yield "data: " + json.dumps({"type": "error",
                                         "message": "Extraction failed unexpectedly. Please try again."}) + "\n\n"
        yield "data: " + json.dumps({"type": "done", "count": len(all_ids), "pages": page_no,
                                     "kind": kind, "verb": verb, "ids": all_ids}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                                      "Connection": "keep-alive"})
