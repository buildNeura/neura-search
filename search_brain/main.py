"""
Search Brain — FastAPI service (M0).

Q&A-primary retrieval over an own index. Reuses the existing stack:
Postgres+pgvector (nodes), Qdrant (dense question vectors), Voyage (embeddings),
Anthropic/AtlasCloud/DeepInfra (generation), Redis + MinIO (later milestones).
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from config import get_settings
from database import init_db, close_db
from clients import qdrant_client, minio_client
from routers import search as search_router
from routers import bot_info as bot_info_router
from routers import crawl as crawl_router
from routers import nodes as nodes_router
from routers import graph_view as graph_router
from routers import ingest as ingest_router
from routers import billing as billing_router
from routers import analytics as analytics_router
from routers import sources as sources_router
from routers import saved as saved_router
from routers import chat as chat_router
from routers import analyze as analyze_router
from routers import geo as geo_router
from routers import extract as extract_router
from routers import workbench as workbench_router
from routers import mcp as mcp_router
from routers import oauth as oauth_router
from routers import mcp_spy as mcp_spy_router
from routers import dev_api as dev_api_router
from routers import auth_session as auth_session_router
from routers import people as people_router
from routers import skills as skills_router
from routers import connectors as connectors_router
from routers import posts as posts_router
from routers import forum as forum_router
from routers import embed as embed_router
from routers import tickets as tickets_router
from routers import console as console_router

settings = get_settings()

logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level=settings.log_level,
    # Never print variable VALUES in tracebacks: they can hold tool arguments, keys or tokens.
    diagnose=False,
    backtrace=False,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🧠 Starting Search Brain service")
    # Outside development this raises, so an unsafe install never serves a request.
    from config import validate_startup
    for problem in validate_startup(settings):
        logger.warning(f"⚠️ development mode, unsafe setting: {problem}")
    await init_db()
    import schema_migrations
    await schema_migrations.apply_pending()    # sql/NNN_*.sql, once each (no try: a broken schema must not serve)
    import accounts
    await accounts.ensure_schema()             # users, companies, members (no try: sign-in needs it)
    # The index must match the embedding model, or every search compares unlike vectors.
    from clients import embeddings as _embeddings
    await _embeddings.check_index_model()      # raises when the model changed under an existing index
    try:
        await qdrant_client.ensure_collections()
        logger.info("✅ Qdrant collections ready")
    except qdrant_client.IndexMismatch:
        raise
    except Exception as e:
        logger.error(f"⚠️ Qdrant bootstrap failed (will retry on use): {e}")
    try:
        from retrieval import sentence_index
        await sentence_index.ensure_schema()   # answer-highlight step 2 (idempotent; covers prod)
    except Exception as e:
        logger.warning(f"⚠️ sb_qa_sentences bootstrap skipped: {e}")
    try:
        from graph import nodes as _nodes
        await _nodes.ensure_schema()           # internal-only model-provenance columns (idempotent; covers prod)
    except Exception as e:
        logger.warning(f"⚠️ sb_qa_nodes gen_model bootstrap skipped: {e}")
    try:
        import chat_store
        await chat_store.ensure_schema()        # brain-chat conversations/messages (idempotent)
    except Exception as e:
        logger.warning(f"⚠️ sb_chat bootstrap skipped: {e}")
    try:
        import refresh_worker
        await refresh_worker.ensure_schema()    # adaptive re-crawl scheduling columns (idempotent; covers prod)
    except Exception as e:
        logger.warning(f"⚠️ sb_sources recrawl bootstrap skipped: {e}")
    try:
        import feed_worker
        await feed_worker.ensure_schema()       # push-signal feeds table (idempotent; covers prod)
    except Exception as e:
        logger.warning(f"⚠️ sb_feeds bootstrap skipped: {e}")
    try:
        import insight_worker
        await insight_worker.ensure_schema()    # insights_extracted marker (idempotent; covers prod)
    except Exception as e:
        logger.warning(f"⚠️ insight worker bootstrap skipped: {e}")
    try:
        from dev_api import schema as dev_api_schema
        await dev_api_schema.ensure_schema()    # developer API: sb_api_clients/usage + dev tier ladder
    except Exception as e:
        logger.warning(f"⚠️ dev_api schema bootstrap skipped: {e}")
    try:
        import skills as _skills
        await _skills.ensure_schema()           # sb_skills — compiled executable procedures (idempotent)
    except Exception as e:
        logger.warning(f"⚠️ sb_skills bootstrap skipped: {e}")
    try:
        import connectors_store
        await connectors_store.ensure_schema()  # sb_connectors — standing external syncs (idempotent)
    except Exception as e:
        logger.warning(f"⚠️ sb_connectors bootstrap skipped: {e}")
    try:
        import social_store
        await social_store.ensure_schema()      # sb_node_comments/reactions (idempotent)
    except Exception as e:
        logger.warning(f"⚠️ social schema bootstrap skipped: {e}")
    try:
        import forum_store
        await forum_store.ensure_schema()       # sb_forum_categories + forum thread index (idempotent)
    except Exception as e:
        logger.warning(f"⚠️ forum schema bootstrap skipped: {e}")
    try:
        import embed_store
        await embed_store.ensure_schema()       # sb_embed_keys — website search-bar keys (idempotent)
    except Exception as e:
        logger.warning(f"⚠️ embed keys bootstrap skipped: {e}")
    try:
        minio_client.ensure_bucket()
    except Exception as e:
        logger.warning(f"⚠️ MinIO bucket bootstrap skipped: {e}")
    # Auto-growth crawler: the loop starts but stays PAUSED until the admin flips
    # growth.enabled (Start/Pause) — it polls the flag and does zero work while paused.
    import crawl_clock
    crawl_clock.get()                          # a CRAWL_CLOCK value we cannot use stops startup here
    try:
        import crawler
        crawler.start_in_service()  # the bots in this service (service_bots; 0 = none); seeds give them work
    except Exception as e:
        logger.warning(f"⚠️ crawler bots not started: {e}")
    try:
        import growth_worker
        growth_worker.start()
    except Exception as e:
        logger.warning(f"⚠️ auto-growth crawler not started: {e}")
    try:
        import link_health
        link_health.start()        # paused until admin enables linkcheck (MH2)
    except Exception as e:
        logger.warning(f"⚠️ link-health checker not started: {e}")
    try:
        import refresh_worker
        refresh_worker.start()     # paused until admin enables refresh (adaptive re-extract)
    except Exception as e:
        logger.warning(f"⚠️ refresh worker not started: {e}")
    try:
        import feed_worker
        feed_worker.start()        # paused until admin enables feeds (push-signal near-real-time freshness)
    except Exception as e:
        logger.warning(f"⚠️ feed worker not started: {e}")
    try:
        import analytics_worker
        analytics_worker.start()   # paused until admin enables analytics (keeps PageRank/clusters/LOD macro fresh)
    except Exception as e:
        logger.warning(f"⚠️ analytics-rebuild worker not started: {e}")
    try:
        import insight_worker
        insight_worker.start()     # paused until admin enables insights (zero-LLM page→insight segmenter)
    except Exception as e:
        logger.warning(f"⚠️ insight worker not started: {e}")
    try:
        import warmup_worker
        warmup_worker.start()      # paused until admin enables warmup (keeps serverless routes warm → no cold start)
    except Exception as e:
        logger.warning(f"⚠️ keep-warm worker not started: {e}")
    try:
        import prune_worker
        prune_worker.start()       # ENABLED by default — reclaims TTL-expired time-sensitive nodes (graph hygiene)
    except Exception as e:
        logger.warning(f"⚠️ TTL-prune worker not started: {e}")
    try:
        import connector_worker
        connector_worker.start()   # paused until admin enables 'connectors' (standing Gmail/... sync)
    except Exception as e:
        logger.warning(f"⚠️ connector worker not started: {e}")
    yield
    try:
        import crawler
        await crawler.stop_in_service()
        import crawl_frontier
        await crawl_frontier.close()
    except Exception:
        pass
    try:
        import growth_worker
        await growth_worker.stop()
    except Exception:
        pass
    try:
        import link_health
        await link_health.stop()
    except Exception:
        pass
    try:
        import refresh_worker
        await refresh_worker.stop()
    except Exception:
        pass
    try:
        import feed_worker
        await feed_worker.stop()
    except Exception:
        pass
    try:
        import insight_worker
        await insight_worker.stop()
    except Exception:
        pass
    try:
        import analytics_worker
        await analytics_worker.stop()
    except Exception:
        pass
    try:
        import connector_worker
        await connector_worker.stop()
    except Exception:
        pass
    try:
        import prune_worker
        await prune_worker.stop()
    except Exception:
        pass
    try:
        import warmup_worker
        await warmup_worker.stop()
    except Exception:
        pass
    try:
        from graphs import checkpointer as cp_mod
        await cp_mod.close()
    except Exception:
        pass
    await close_db()
    logger.info("👋 Shutting down Search Brain service")


app = FastAPI(
    title="Search Brain API",
    description="Q&A-primary knowledge graph + own-index search (M0)",
    version="0.1.0",
    lifespan=lifespan,
)

# The service serves its own pages, so production needs no cross-site requests with credentials
# (the website search widget sets its own CORS headers per key). Development allows local tools.
if settings.is_development:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://localhost:8000", "http://127.0.0.1:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# The Neura mark used by the pages (the name and logo are trademarks; see README).
from fastapi.staticfiles import StaticFiles  # noqa: E402
import pathlib as _pathlib  # noqa: E402
app.mount("/brand", StaticFiles(directory=_pathlib.Path(__file__).parent / "static" / "brand"), name="brand")

app.include_router(search_router.router)
app.include_router(nodes_router.router)
app.include_router(graph_router.router)
app.include_router(ingest_router.router)
app.include_router(billing_router.router)
app.include_router(analytics_router.router)
app.include_router(sources_router.router)
app.include_router(saved_router.router)
app.include_router(chat_router.router)
app.include_router(analyze_router.router)
app.include_router(geo_router.router)
app.include_router(extract_router.router)
app.include_router(workbench_router.router)
app.include_router(mcp_router.router)              # POST /brain/mcp (OAuth-gated JSON-RPC)
app.include_router(oauth_router.router)            # /brain/oauth/* token, registration, consent
app.include_router(oauth_router.well_known)        # RFC 8414 / RFC 9728 metadata documents
app.include_router(mcp_spy_router.router)          # POST /brain/spy/mcp (fast-lookup connector)
app.include_router(dev_api_router.router)          # /brain/v1/* REST + API keys + admin card
app.include_router(auth_session_router.router)     # /brain/auth/* sign-in, sign-out, set-password
app.include_router(people_router.router)           # /brain/people/* company people admin
app.include_router(bot_info_router.router)         # /bot — what our crawler is and how to stop it
app.include_router(crawl_router.router)            # /brain/crawl/* — the operator's crawler controls
app.include_router(skills_router.router)           # /brain/skills* — executable-procedure layer
app.include_router(connectors_router.router)       # /brain/connectors* — standing external syncs
app.include_router(posts_router.router)            # /brain/posts + comments/reactions (social layer)
app.include_router(forum_router.router)            # /brain/forum/* — categories, threads, answers, votes
app.include_router(embed_router.router)            # /brain/embed/* — website search-bar widget (public, key+origin gated)
app.include_router(tickets_router.router)          # POST /brain/ingest/tickets — helpdesk export import
app.include_router(console_router.router)          # /brain/console/* — skills, feed, forum, data sources, admin pages


@app.get("/health", tags=["Health"])
@app.get("/brain/health", tags=["Health"])  # alias so it's reachable via the nginx /brain route
async def health_check():
    return {"status": "healthy", "service": settings.service_name, "version": "0.1.0"}


@app.get("/", tags=["Health"])
@app.get("/brain", tags=["Health"])
@app.get("/brain/", tags=["Health"])
async def root():
    return {
        "service": "Search Brain API",
        "status": "running",
        "version": "0.1.0",
        "endpoints": {
            "GET /brain/health": "health check",
            "POST /brain/search": "Q&A-primary search — body: {query, depth, tenant_id, viewer_roles}",
            "POST /brain/nodes": "create a node (community/accredited); LLM fills missing fields",
            "GET /brain/nodes/{qa_id}": "fetch a node (permission-checked)",
            "POST /brain/admin/seed_samples": "load built-in demo nodes",
            "GET /brain/graph/view": "interactive knowledge-graph UI (open in a browser)",
            "GET /brain/graph": "graph as JSON (nodes + edges)",
            "POST /brain/admin/build_edges": "(re)compute edges between nodes",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8003, reload=True, log_level="info")
