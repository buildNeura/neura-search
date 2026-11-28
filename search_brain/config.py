"""
Configuration for the Search service (Pydantic Settings, read from the environment or .env).

Outside development, `validate_startup()` refuses to start with default or weak secrets,
default database/storage passwords, or no public URL. See docs/design/accounts-and-access.md.
"""
import hashlib
import hmac
from urllib.parse import urlsplit

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # --- Postgres: accounts, settings, audit and (in single-DB mode) the knowledge index ---
    # Accept either POSTGRES_URL or DATABASE_URL.
    postgres_url: str = "postgresql://search@postgres:5432/search"
    database_url: str = ""  # optional alias; falls back to postgres_url
    # --- Postgres (DEDICATED KNOWLEDGE DB: sb_qa_nodes/sources/source_chunks/edges/clusters) ---
    # Falls back to the shared DSN when unset (single-DB mode) so this is backward-compatible.
    brain_database_url: str = ""

    # --- Qdrant (dense question embeddings) ---
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str = ""
    qa_collection: str = "sb_qa_questions"
    chunk_collection: str = "sb_source_chunks"

    # --- Redis (hot state / growth queue) ---
    redis_url: str = "redis://redis:6379"

    # --- MinIO (source snapshots) ---
    minio_endpoint: str = "minio:9000"
    minio_access_key: str = ""
    minio_secret_key: str = ""
    minio_bucket_sources: str = "sb-sources"
    minio_secure: bool = False

    # --- Embeddings (Voyage) ---
    # --- Embedding model: any server speaking the OpenAI embeddings API (see docs/models.md) ---
    embed_url: str = ""             # base URL, e.g. http://embed:80/v1, http://ollama:11434/v1, https://api.openai.com/v1
    embed_api_key: str = ""         # if the server needs one
    embedding_model: str = ""       # the model name the server expects; blank → Qwen/Qwen3-Embedding-8B / voyage-4
    embedding_dim: int = 1024       # the model's vector size; the index is built to it
    embed_query_prefix: str = ""    # for models trained with prefixes, e.g. "query: " (e5)
    embed_document_prefix: str = ""  # e.g. "passage: " (e5)
    # Appended to every text, query or document. Qwen3-Embedding reads its vector from the
    # end-of-text token, which some servers (Ollama, llama.cpp) do not add: "<|endoftext|>".
    embed_text_suffix: str = ""
    embed_batch: int = 32           # texts per request
    # Models trained so their vectors can be cut short (Matryoshka: Qwen3-Embedding, OpenAI
    # text-embedding-3, nomic-embed v1.5, jina v3...): keep the first EMBEDDING_DIM numbers of each
    # vector. Smaller vectors make the index smaller and faster, at some cost in accuracy.
    embed_truncate: bool = False
    # --- Reranker (optional): TEI's /rerank or the Cohere-style /rerank (Cohere, Jina, Voyage...) ---
    rerank_url: str = ""            # e.g. http://your-reranker:80 (TEI), https://api.cohere.com/v2, or DeepInfra (filled in from DEEPINFRA_API_KEY)
    rerank_api_key: str = ""
    rerank_model: str = ""          # needed by Cohere-style servers, e.g. rerank-v3.5
    rerank_format: str = "tei"      # tei | cohere | deepinfra
    # --- Speech to text (optional): any server speaking the OpenAI audio API (docs/models.md) ---
    stt_url: str = ""               # base URL, e.g. https://api.openai.com/v1, http://stt:8000/v1
    stt_api_key: str = ""
    stt_model: str = "whisper-1"    # the model name the server expects
    stt_max_mb: int = 25            # larger files are skipped (most servers cap uploads at 25 MB)
    # --- Hosted alternative for embeddings and reranking (used only when the URLs are empty) ---
    voyage_api_key: str = ""

    # --- LLM: your own model server (recommended for an in-house install) ---
    # Any OpenAI-compatible endpoint: vLLM (http://vllm:8000/v1), Ollama (http://ollama:11434/v1),
    # LM Studio, llama.cpp server... When set it is the default for every AI feature.
    llm_base_url: str = ""
    llm_api_key: str = ""          # most local servers need none
    llm_model: str = ""            # e.g. Qwen/Qwen3-30B-A3B-Instruct-2507, or qwen3:30b on Ollama
    llm_fast_model: str = ""       # optional smaller model for query understanding; blank → llm_model

    # --- LLM: hosted providers (optional, used when no local server is set) ---
    sb_gen_provider: str = ""               # deepinfra | atlascloud | anthropic; blank → whichever key is set
    sb_gen_model: str = ""                  # blank → DeepSeek V4 Pro (Claude Haiku on Anthropic)
    anthropic_api_key: str = ""
    atlascloud_api_key: str = ""
    deepinfra_api_key: str = ""

    # --- Retrieval tuning ---
    rrf_k: int = 60
    vector_weight: float = 0.6
    keyword_weight: float = 0.4
    # Answer-content channels (a node is also retrievable by its ANSWER body, not just its question):
    # answer-sentence dense vectors + FTS over the answer. Weighted below the question channels so a
    # direct question match still wins, but a single multi-topic page surfaces for any facet in its text.
    answer_vector_weight: float = 0.35
    answer_keyword_weight: float = 0.25
    # /brain/search confidence gate. Dense cosine of the top match; below this -> honest
    # no-match (which then offers grow-from-web) rather than a confidently-wrong answer.
    # Real topical matches sit ~0.6-0.73; cross-domain common-word noise lands ~0.30-0.47
    # (e.g. a mangrove-credits query matching a tax-accounting node at 0.32). 0.30 let that
    # noise through as "matched". 0.45 cleanly separates real hits from noise and matches the
    # viewer's /graph/search floor (viewer_relevance_threshold) so both surfaces agree.
    confidence_threshold: float = 0.45
    # Lazy fallback (I2) semantic gate: source chunks match by lexical FTS, which yields
    # off-topic hits for out-of-domain queries (common words overlap). Require the best chunk
    # to clear this dense cosine vs the query before we synthesise — else honest miss, no LLM.
    fallback_relevance_threshold: float = 0.45
    # Viewer /graph/search relevance floor: query→answer/context cosines for generic word overlap
    # ("application", "guide", "compliance guide") land ~0.30-0.32 even when topically unrelated,
    # while real matches sit ~0.6-0.73 — so 0.30 (the Q&A question-match line) is too low here.
    # 0.45 cleanly separates genuine hits from common-word noise. Override per-call via min_score.
    # When too FEW nodes clear it, the viewer grows from the web instead (see graph_view doGlobal).
    viewer_relevance_threshold: float = 0.45
    # Precision gate: when the query phrase exists in the brain, a node WITHOUT the contiguous phrase
    # must clear this higher cosine to show (else near-neighbours like 'grocery assistant' leak into an
    # 'assistant manager' search). Phrase matches always use the normal floor.
    viewer_phrase_strict_floor: float = 0.55
    # Missing-facet gate (honesty): a multi-term query whose candidates cover SOME terms while
    # another informative term appears in NO candidate at all is matching stored knowledge about a
    # DIFFERENT specific thing that shares vocabulary ("hyderabad to ottawa flights" retrieving
    # stored ottawa→sri-lanka nodes at ~0.60 on the strength of "ottawa cheap flights"). Such
    # candidates must clear this higher cosine or drop — the no-result path then grows fresh.
    # True paraphrases ("refund policy" → the returns node) sit ~0.7+, so they survive.
    # 0.62 → 0.72 (2026-07-15): near-identical TEMPLATE pages defeat 0.62 — hyderabad→ottawa flight
    # pages scored 0.64-0.69 against "ottawa to chennai flights october" (route pages differ only by
    # the city token), so the whole wrong-route flood survived the demotion. With a facet KNOWN to be
    # missing from every candidate, staying in the results should take near-paraphrase confidence;
    # everything below routes to the no-result grow path, which fetches the REAL thing — the graceful
    # failure mode by design. Gate still only applies when missing/scarce terms are detected.
    missing_term_floor: float = 0.72
    # Kill switch: user file uploads (viewer "Upload file", /brain/ingest/view drop zone, and
    # POST /brain/ingest/file — the endpoint the dashboard /upload page also calls). Re-enabled
    # after hardening (size cap, docx-bomb guard, extension allow-list, source_url scheme+SSRF
    # sanitization). Set env FILE_UPLOADS_ENABLED=false to kill again.
    file_uploads_enabled: bool = True
    # Max accepted upload size (whole file read into memory, then archived + parsed). Bounds the
    # memory-DoS surface; downstream media models already cap ~20-25MB, so 32MB covers real docs +
    # images/short clips. Enforced app-side (Content-Length pre-check + post-read length) on top of
    # the nginx client_max_body_size. Raise via env MAX_UPLOAD_MB if large media ingest is needed.
    max_upload_mb: int = 32
    fetch_k: int = 15
    # --- Reasoning scout (dynamic, cluster-aware candidate selection) ---
    reason_pool_k: int = 24        # wide candidate pool the LLM scout chooses from (was a hard 8)
    reason_max_select: int = 14    # hard ceiling on what the scout may keep (bounds the reason prompt)
    reason_cluster_pull: int = 6   # max extra members fetched per cluster the scout expands into
    # --- Raw source content fed to reason/analyze/chat ---
    # Referenced nodes carry their FULL source-page text (not just the terse extracted answer) so the
    # LLM reasons over the real page. Bounded so prompts stay sane: per-node char cap, total char
    # budget across all attached pages, and the max number of nodes that get full text (top/anchor first).
    reason_raw_per_node: int = 8000     # max chars of source page text attached per node
    reason_raw_total: int = 40000       # total char budget for raw page text across all nodes in one call
    reason_raw_nodes: int = 8           # max number of nodes that get full source text (others use answer)
    # Many nodes (grow-on-miss placeholders) have a source_url but the page was never archived. When a
    # referenced node has a link but no stored page text, scrape it live (Firecrawl) and write-through
    # archive it (sb_sources + chunks + MinIO) + backfill node.source_id — so the feature works AND the
    # brain self-heals: the first reason over a node scrapes, every later one is instant.
    reason_raw_live_fetch: bool = True
    reason_raw_live_timeout: float = 14.0   # per-page live scrape timeout (parallel, bounded)
    # Paragraph ladder (Page Partitioning): when a referenced node's source is TILED, feed the
    # query-relevant para nodes (tagged ~100-token paragraphs) instead of the head-truncated full
    # page — same answer, far fewer prompt tokens. Escalation: para excerpts → seq neighbors →
    # FULL page whenever coverage is weak (top cosine < floor) or the source is untiled.
    reason_para_floor: float = 0.30     # min top-paragraph cosine to trust paragraph coverage
    reason_para_band: float = 0.15      # keep paras within this cosine band of the top one
    reason_para_max: int = 6            # max paragraphs per source (before seq-neighbor expansion)
    reason_para_chars: int = 2600       # char cap per source excerpt (~650 tok) — the token win vs
                                        # the 8k full-page cap; escalation still serves full pages
    # --- Multi-node analysis coverage (Analyze/Reason/Chat/Compare over an explicit selection) ---
    # How many SELECTED nodes one LLM call covers (label+answer for all; full raw page text only for the
    # top reason_raw_nodes). A 60-node selection of answers is ~10-15k tokens — fits a normal context.
    # Selections LARGER than this switch to map-reduce (batch→summarise→synthesise) so coverage scales
    # to hundreds/thousands without blowing context. 0 in the map-reduce path = no batching.
    reason_select_max: int = 60     # max selected nodes fed to ONE Analyze/Reason call (above → map-reduce)
    chat_scope_max: int = 60        # max selected nodes fed to ONE Chat/Compare call (above → map-reduce)
    chat_grow_results: int = 10     # web-grow fallback: nodes to create when chat misses (same pipeline as search; RAW snippet-first so it streams fast). 0 disables the fallback.
    chat_relevance_floor: float = 0.45   # whole-brain chat: a top match below this cosine = a real miss (brain has nothing relevant) → web-grow fallback. Mirrors the search result floor.
    chat_confident_floor: float = 0.62   # whole-brain chat: top match at/above this = the brain confidently covers it (trust it, don't grow). Between the two floors = WEAK coverage (some related nodes but they may not actually answer) → grow the web to supplement instead of returning a dead-end.
    # --- Deep research (iterative targeted web-grow: reformulate → multi-pass grow → grade → retry → answer) ---
    deep_research_subqueries: int = 3        # PAID: how many targeted sub-queries the LLM reformulates the question into
    deep_research_grow_results: int = 6      # nodes grown per sub-query (kept modest — several sub-queries run)
    deep_research_max_rounds: int = 2        # PAID: total grow rounds (initial + up to N-1 graded retries)
    deep_research_free_subqueries: int = 2   # FREE (zero-LLM): fewer rule-based sub-queries → tighter cost
    deep_research_free_max_rounds: int = 1   # FREE: single pass, no retry (cost guard; rate-limited too)
    analysis_mapreduce_batch: int = 40   # nodes per map batch when a selection exceeds the single-call max

    # --- Geolocation (region-aware serving) ---
    geo_enabled: bool = True
    geo_db_path: str = "/app/data/geo/dbip-city-lite.mmdb"   # cached DB-IP City Lite (free, no key); lazily downloaded
    geo_db_url: str = ""                                     # explicit mmdb(.gz) URL override; blank → auto current-month DB-IP
    geo_nominatim_url: str = "https://nominatim.openstreetmap.org/reverse"
    geo_nominatim_search_url: str = ""                       # forward-geocode endpoint; blank → derived from geo_nominatim_url (/reverse → /search)
    # OpenStreetMap's usage policy requires a User-Agent that identifies YOUR install and a contact.
    # Blank → geocoding by place name is skipped (IP-based region still works offline).
    geo_nominatim_ua: str = ""

    # --- Service ---
    # Anything other than "development" is treated as production: validate_startup() then refuses
    # weak settings. Production is the default so a forgotten variable fails safe.
    environment: str = "production"
    log_level: str = "INFO"
    service_name: str = "search-brain"

    # The address people use to reach this install, e.g. https://search.example.com (no path).
    # OAuth issuer, MCP resource URIs, connector callbacks and login Origin checks derive from it.
    public_url: str = ""
    # Client IPs feed rate limits. Request headers are ignored unless you name the one your own
    # proxy sets: "" (none, use the socket address), "x-forwarded-for", "x-real-ip" or
    # "cf-connecting-ip". Only name a header your proxy overwrites; otherwise anyone can forge it.
    trusted_proxy_header: str = ""

    # --- Security ---
    # Master secret, 32+ characters. Each purpose (sessions, API tokens, key hashing, OAuth state)
    # gets its own key derived from it, so one leaked purpose key does not unlock the others.
    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    session_ttl_hours: int = 168     # a session cookie lives at most this long (7 days)
    # Fernet key (32 url-safe base64 bytes) that encrypts stored connector tokens. Blank → connectors
    # stay off (fail closed). Generate: python -c "from cryptography.fernet import Fernet;print(Fernet.generate_key().decode())"
    byom_encryption_key: str = ""

    # --- Connectors (standing external-knowledge sync; config-gated like LinkedIn auth) ---
    # Google OAuth app for the Gmail connector (scope gmail.readonly only). Blank => the
    # connector endpoints return 503 and nothing changes. Redirect must match the Google console.
    google_client_id: str = ""
    google_client_secret: str = ""
    google_connector_redirect_uri: str = ""   # blank → {public_url}/brain/connectors/gmail/callback

    # --- Developer API / MCP (OAuth 2.1) ---
    # Blank → derived from public_url: issuer {public_url}/brain, MCP resource {public_url}/brain/mcp.
    brain_resource_uri: str = ""
    api_issuer: str = ""
    api_token_secret: str = ""      # blank → derived from jwt_secret_key for purpose "api-token"
    api_key_pepper: str = ""        # blank → derived from jwt_secret_key for purpose "key-pepper"
    api_token_ttl: int = 3600       # dev access-token lifetime (seconds)

    # --- Web growth (M-E): query-driven discovery + scrape-on-miss ---
    sb_search_provider: str = "searxng"   # env default; runtime provider is the admin sb_settings("grow").search_provider
    tavily_api_key: str = ""
    # Serper.dev — real Google SERP via API (~$1/1k queries, no scraping/CAPTCHA, gl= country
    # targeting for every country). When set, google results come from here and the searxng
    # proxied-google scrape is skipped; empty → scrape fallback stays active.
    serper_api_key: str = ""
    # SearXNG (self-hosted metasearch) — free link discovery (no per-search fee). Returns links+snippets
    # only (no raw page content), so page text comes from Firecrawl. Base URL of the instance, e.g.
    # http://searxng:8080 . Empty → SearXNG unavailable (falls back to Tavily). Admin-overridable via grow cfg.
    searxng_url: str = ""
    sb_growth_daily_cap: int = 2000  # max web-growth/extract runs per tenant per day (cost/abuse guard,
                                     # MH6). Raised from 50 — it was throttling active use/testing and
                                     # made capped extracts look like the SITE was "blocked"/not saving.
    # Grow-from-web is free for ALL users (the core asset). Anonymous callers have no tenant, so the
    # cost guard (Tavily ~$0.01/grow) is a per-IP daily cap instead — generous enough that real users
    # never hit it; it only stops one IP from running up the bill. 0 = unlimited.
    sb_anon_growth_daily_cap: int = 500
    # Free-tier (no active subscription) daily INGEST cap — file uploads + text paste per user per day.
    # Free users have unlimited media quota (0 = no cap), so without this a free account could loop
    # uploads to exhaust MinIO/CPU and pollute the public brain. Generous (real free use never hits it);
    # purely an abuse/cost guard. Paid seats are governed by their plan's media quota instead. 0 = off.
    sb_free_ingest_daily_cap: int = 40
    # Website-embed widget (public, unauthenticated, hostile-input surface). Per-minute burst is
    # per key+IP; daily caps are per key and per IP across keys. All zero-LLM serving, so these are
    # abuse/cost guards on retrieval compute, not spend guards. 0 = off.
    sb_embed_per_minute: int = 30
    sb_embed_daily_cap_per_key: int = 20000
    sb_embed_daily_cap_per_ip: int = 2000
    # Honesty floor for embed results: drop candidates below this dense cosine unless they also
    # matched lexically; empty results beat fabricated-looking ones on a customer-facing widget.
    sb_embed_relevance_floor: float = 0.30
    # More cosine cutoffs that depend on the embedding model (see docs/models.md):
    rescue_dense_floor: float = 0.30          # viewer: a dense-only hit must clear this to be rescued
    edge_similarity_threshold: float = 0.50   # graph: minimum cosine to draw a related-node edge
    highlight_min_similarity: float = 0.30    # answer highlight: below this, no sentence is marked
    sb_growth_max_results: int = 5   # sources scraped per background-crawler growth run
    sb_grow_results: int = 12        # links the viewer's grow-from-web turns into nodes per query
    sb_grow_enrich: bool = True      # after streaming fast page-nodes, deepen each into rich Q&A nodes
                                     # in the background (reuses fetched content; supersedes the shallow node)
    # Enriched-results mode: each grow result is enriched by its OWN single fast LLM call on the page's
    # Tavily raw_content, all in PARALLEL, streamed as each lands (~one call-latency total). This is how
    # many results we enrich+show per search (kept small so the parallel burst stays fast & cheap).
    sb_grow_enriched_results: int = 30   # target results per grow; RAW snippet-first → cards stream fast, deepen in bg
    # Minimum candidates discover() aims to return before a grow gives up on top-ups: when the free
    # engines (serper+searxng p1) land under this, pull searxng page 2 (free) then Tavily (paid) so a
    # thin query still yields ~15+ cards after the junk/dead-link gates trim a few. Web-limited: a
    # query with genuinely few real results returns fewer, honestly, rather than padding with junk.
    sb_grow_result_floor: int = 20
    # --- Source-authority filter (applied at discovery, BEFORE any URL becomes a node) ---
    # Sector-agnostic + admin-tunable: trims low-quality/spam sources so the brain isn't
    # populated from junk. NOT sector rules — pure source hygiene.
    sb_discover_min_score: float = 0.0     # drop discovered URLs below this provider relevance score (0 = off)
    sb_discover_max_per_domain: int = 2    # cap results from any single host so one site can't dominate a topic (0 = off)
    # Social/image hosts can't yield article text for a knowledge brain (login walls, JS, no prose)
    # and always fail to scrape — drop them at discovery so those slots go to scrapeable article sources.
    # Sector-agnostic source-TYPE hygiene (not sector rules); admin-tunable.
    # YouTube is deliberately NOT here: video results deepen via the caption track
    # (clients/youtube.py), so they yield real transcript text instead of a JS shell.
    sb_discover_denylist: str = "facebook.com,instagram.com,tiktok.com,twitter.com,x.com,pinterest.com"

    # --- neura-media (self-hosted free media tier: faster-whisper + Tesseract + Florence-2) ---
    # When set + reachable, free-tier uploads transcribe/OCR/caption here at ~zero marginal cost;
    # paid seats use the DeepInfra Whisper/Qwen-VL path. Blank/unreachable → fall back to paid path.
    neura_media_url: str = "http://neura-media:8500"

    # --- Firecrawl (the crawler's scraper: full raw page -> markdown for archival + Q&A) ---
    firecrawl_api_url: str = "http://firecrawl-api:3002"
    firecrawl_api_key: str = ""      # self-hosted needs none; set for hosted firecrawl.dev
    # NOTE: scraping is self-hosted Firecrawl ONLY — completely free / in-house.

    # --- The bot (crawl_policy.py, docs/crawler.md) ---
    # At most one request to any one site per this many seconds; a site's robots.txt Crawl-delay
    # makes it longer, never shorter.
    crawl_min_interval_seconds: float = 1.0
    # How a site owner reaches whoever runs this install (an email address or a web page), shown
    # on the /bot page the User-Agent links to. Blank: the page says the operator gave none.
    crawler_contact: str = ""
    # Where the per-site clock lives (crawl_clock.py): auto | local | redis | postgres. Every
    # process that fetches pages for this install must use the same shared store.
    crawl_clock: str = "auto"
    # Bots in THIS process. Unset: the operator's setting (bots inside the search service, or
    # bots per crawler process), which can be changed while running. Set: fixed for this process.
    crawl_bots: int | None = None
    # How many page reads this process sends to Firecrawl at once, and how many of those may be
    # browser renders. Raise them only together with Firecrawl's own capacity (docker-compose.yml).
    fetch_max_in_flight: int = 8
    render_max_in_flight: int = 3

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"   # tolerate unrelated keys in a shared .env

    # ---- derived values --------------------------------------------------------------------

    @property
    def is_development(self) -> bool:
        return (self.environment or "").strip().lower() == "development"

    def gen_model_for(self, provider: str) -> str:
        """The chat model when SB_GEN_MODEL is blank: DeepSeek V4 Pro, or Claude Haiku on Anthropic."""
        if self.sb_gen_model:
            return self.sb_gen_model
        return "claude-haiku-4-5" if (provider or "").lower() == "anthropic" else "deepseek-ai/DeepSeek-V4-Pro"

    @property
    def active_embedding_model(self) -> str:
        """The model whose vectors the index holds (recorded with cached vectors, so a change of
        model never serves the old model's vectors)."""
        return self.embedding_model or ("Qwen/Qwen3-Embedding-8B" if self.embed_url else "voyage-4")

    @property
    def public_base(self) -> str:
        return (self.public_url or "").strip().rstrip("/")

    @property
    def issuer_url(self) -> str:
        return (self.api_issuer or "").rstrip("/") or (self.public_base + "/brain")

    @property
    def mcp_resource_url(self) -> str:
        return (self.brain_resource_uri or "").rstrip("/") or (self.public_base + "/brain/mcp")

    @property
    def gmail_redirect_url(self) -> str:
        return self.google_connector_redirect_uri or (self.public_base + "/brain/connectors/gmail/callback")

    def derive_key(self, purpose: str) -> str:
        """A per-purpose key from the master secret (HMAC-SHA256). Purposes in use: "session",
        "api-token", "key-pepper", "oauth-state", "account-token"."""
        if not self.jwt_secret_key:
            raise RuntimeError("JWT_SECRET_KEY is not set")
        return hmac.new(self.jwt_secret_key.encode(), b"neura-search/" + purpose.encode(),
                        hashlib.sha256).hexdigest()

    @property
    def pg_dsn(self) -> str:
        """Plain postgresql:// DSN for asyncpg (no +asyncpg driver suffix) — SHARED DB."""
        url = self.database_url or self.postgres_url
        return url.replace("postgresql+asyncpg://", "postgresql://")

    @property
    def brain_pg_dsn(self) -> str:
        """DSN for the DEDICATED knowledge DB; falls back to the shared DSN when unset."""
        url = self.brain_database_url or self.database_url or self.postgres_url
        return url.replace("postgresql+asyncpg://", "postgresql://")

    @property
    def pg_async_url(self) -> str:
        """SQLAlchemy async URL (postgresql+asyncpg://)."""
        url = self.database_url or self.postgres_url
        if url.startswith("postgresql://"):
            return url.replace("postgresql://", "postgresql+asyncpg://")
        return url


DEEPINFRA_OPENAI = "https://api.deepinfra.com/v1/openai"
DEEPINFRA_INFERENCE = "https://api.deepinfra.com/v1/inference"
# Vector sizes of the Qwen3 embedding models; they are trained so their vectors can be cut shorter.
QWEN3_EMBED_DIMS = {"Qwen/Qwen3-Embedding-0.6B": 1024, "Qwen/Qwen3-Embedding-4B": 2560, "Qwen/Qwen3-Embedding-8B": 4096}


def apply_deepinfra_defaults(s: Settings) -> Settings:
    """One DeepInfra key is enough. With no embedding server or reranker named (and no Voyage key), use
    Qwen3-Embedding-8B, cut to EMBEDDING_DIM numbers, and Qwen3-Reranker-8B, both on DeepInfra."""
    key = s.deepinfra_api_key
    if not key or s.voyage_api_key:
        return s
    if not s.embed_url:
        s.embed_url = DEEPINFRA_OPENAI
        s.embed_api_key = s.embed_api_key or key
        s.embedding_model = s.embedding_model or "Qwen/Qwen3-Embedding-8B"
    native = QWEN3_EMBED_DIMS.get(s.embedding_model)
    if s.embed_url.rstrip("/") == DEEPINFRA_OPENAI and native and int(s.embedding_dim) < native:
        s.embed_truncate = True
    if not s.rerank_url:
        s.rerank_url = DEEPINFRA_INFERENCE
        s.rerank_format = "deepinfra"
        s.rerank_model = s.rerank_model or "Qwen/Qwen3-Reranker-8B"
        s.rerank_api_key = s.rerank_api_key or key
    return s


@lru_cache()
def get_settings() -> Settings:
    return apply_deepinfra_defaults(Settings())


# Values that ship in examples or older defaults. A secret equal to one of these is no secret.
_KNOWN_WEAK = {
    "", "changeme", "changeme123", "change-me", "password", "secret", "admin", "minioadmin",
    "postgres", "search", "your-secret-key-min-32-chars-change-in-production",
}


def _dsn_password(dsn: str) -> str:
    try:
        return urlsplit(dsn).password or ""
    except ValueError:
        return ""


_WEAK_WORDS = ("password", "passwd", "secret", "changeme", "admin", "minio", "postgres", "qwerty",
               "letmein", "123456", "example")


def _weak(value: str, min_len: int) -> bool:
    """Too short, a known default, built on a common word, or too few distinct characters to be
    random (e.g. "a"*32 or "passwordpassword")."""
    v = value or ""
    low = v.lower()
    return (len(v) < min_len or low in _KNOWN_WEAK or any(w in low for w in _WEAK_WORDS)
            or len(set(v)) < min(12, min_len // 2))


def startup_problems(s: Settings) -> list[str]:
    """Every reason this configuration is unsafe to serve real users. Empty list = fine.
    Names the setting, never its value."""
    problems: list[str] = []
    if _weak(s.jwt_secret_key, 32):
        problems.append("JWT_SECRET_KEY must be a random value of at least 32 characters")
    for name in ("api_token_secret", "api_key_pepper"):
        v = getattr(s, name) or ""
        if v and _weak(v, 32):
            problems.append(f"{name.upper()} is set but weak; remove it or use 32+ random characters")
    for label, dsn in (("POSTGRES_URL", s.pg_dsn), ("BRAIN_DATABASE_URL", s.brain_pg_dsn)):
        if _weak(_dsn_password(dsn), 16):
            problems.append(f"{label} needs a database password of at least 16 random characters")
    if _weak(s.minio_secret_key, 16):
        problems.append("MINIO_SECRET_KEY must be at least 16 random characters")
    if (s.minio_access_key or "").lower() in ("", "admin", "minioadmin", "root", "minio"):
        problems.append("MINIO_ACCESS_KEY must be set to a non-default name")
    base = s.public_base
    try:
        parts = urlsplit(base) if base else None
        _ = parts.port if parts else None
    except ValueError:
        parts = None
    if (not parts or parts.scheme not in ("https", "http") or not parts.netloc or parts.path not in ("", "/")
            or parts.query or parts.fragment or parts.username or parts.password):
        problems.append("PUBLIC_URL must be the install's address, e.g. https://search.example.com "
                        "(no path, query or fragment)")
    elif parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1"):
        problems.append("PUBLIC_URL must use https (http is only allowed for localhost)")
    if (s.crawl_clock or "auto").strip().lower() not in ("auto", "local", "redis", "postgres"):
        problems.append("CRAWL_CLOCK must be auto, local, redis or postgres")
    if s.crawl_bots is not None and not 0 <= s.crawl_bots <= 256:
        problems.append("CRAWL_BOTS must be between 0 and 256")
    if (s.trusted_proxy_header or "").lower() not in ("", "x-forwarded-for", "x-real-ip", "cf-connecting-ip"):
        problems.append("TRUSTED_PROXY_HEADER must be empty, x-forwarded-for, x-real-ip or cf-connecting-ip")
    return problems


def validate_startup(s: Settings | None = None) -> list[str]:
    """Raise outside development when the configuration is unsafe; in development, return the
    problems so the caller can log them as warnings."""
    s = s or get_settings()
    problems = startup_problems(s)
    if problems and not s.is_development:
        raise RuntimeError("refusing to start, unsafe configuration:\n  - " + "\n  - ".join(problems))
    return problems
