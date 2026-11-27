-- 001: the knowledge index and the shared tables it needs on a fresh database:
-- Q&A nodes, sentences, archived sources and chunks, the graph's edges and clusters, the embedding
-- cache, events, settings, growth log and saved searches, plus monthly usage.
-- Generated from Search's own migrations (the knowledge-database set, then the shared tables) on
-- an empty pgvector database. Applied once by schema_migrations.py (tracked in sb_schema_version).
-- Needs the pgvector extension; managed Postgres services usually let you enable it per database.

CREATE EXTENSION IF NOT EXISTS vector;

-- (extension comment omitted)
-- COMMENT ON EXTENSION vector IS 'vector data type and ivfflat and hnsw access methods';

CREATE OR REPLACE FUNCTION public.sb_touch_updated_at() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

CREATE TABLE public.sb_clusters (
    cluster_id uuid DEFAULT gen_random_uuid() NOT NULL,
    label character varying(200),
    summary text,
    level smallint DEFAULT 0,
    parent_cluster_id uuid,
    member_count integer DEFAULT 0,
    related_clusters jsonb DEFAULT '[]'::jsonb,
    tenant_id uuid,
    labeled_at timestamp with time zone,
    labeled_member_count integer DEFAULT 0,
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.sb_edges (
    edge_id uuid DEFAULT gen_random_uuid() NOT NULL,
    from_node uuid NOT NULL,
    to_node uuid NOT NULL,
    edge_type character varying(40) DEFAULT 'related'::character varying NOT NULL,
    score double precision DEFAULT 0.0,
    direction character varying(10) DEFAULT 'undirected'::character varying,
    created_at timestamp with time zone DEFAULT now(),
    metadata jsonb DEFAULT '{}'::jsonb
);

CREATE TABLE public.sb_embed_cache (
    text_sha256 character(64) NOT NULL,
    vector real[] NOT NULL,
    created_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.sb_events (
    event_id uuid DEFAULT gen_random_uuid() NOT NULL,
    event_type character varying(30) NOT NULL,
    qa_id uuid,
    query text,
    tenant_id uuid,
    payload jsonb DEFAULT '{}'::jsonb,
    cost_usd numeric(12,6) DEFAULT 0,
    created_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.sb_growth_log (
    log_id uuid DEFAULT gen_random_uuid() NOT NULL,
    trigger character varying(16) DEFAULT 'auto'::character varying NOT NULL,
    source character varying(20),
    query text,
    tenant_id uuid,
    provider character varying(40),
    model character varying(300),
    tavily_calls integer DEFAULT 0,
    tavily_cost numeric(12,6) DEFAULT 0,
    llm_calls integer DEFAULT 0,
    input_tokens bigint DEFAULT 0,
    output_tokens bigint DEFAULT 0,
    total_tokens bigint DEFAULT 0,
    llm_cost numeric(12,6) DEFAULT 0,
    total_cost numeric(12,6) DEFAULT 0,
    sources_found integer DEFAULT 0,
    nodes_created integer DEFAULT 0,
    status character varying(16) DEFAULT 'success'::character varying,
    error text,
    duration_ms integer,
    started_at timestamp with time zone DEFAULT now(),
    finished_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.sb_qa_nodes (
    qa_id uuid DEFAULT gen_random_uuid() NOT NULL,
    question text NOT NULL,
    answer text NOT NULL,
    context text,
    label character varying(120),
    hover_sentence text,
    entities text[] DEFAULT '{}'::text[],
    topic character varying(200),
    source_id uuid,
    source_url text,
    source_snapshot_ref text,
    origin character varying(20) DEFAULT 'system'::character varying NOT NULL,
    author_type character varying(40),
    created_by jsonb DEFAULT '{}'::jsonb,
    why_created text,
    theme_source character varying(10) DEFAULT 'llm'::character varying,
    llm_completed_fields text[] DEFAULT '{}'::text[],
    authority_tier smallint DEFAULT 2,
    citation jsonb,
    coverage_origin character varying(20) DEFAULT 'ingested'::character varying,
    tenant_id uuid,
    visibility character varying(12) DEFAULT 'company'::character varying NOT NULL,
    allowed_roles text[] DEFAULT '{}'::text[],
    allowed_users uuid[] DEFAULT '{}'::uuid[],
    authority_score double precision DEFAULT 0.5,
    quality_score double precision,
    validation_score double precision,
    confidence double precision,
    canonical boolean DEFAULT false,
    endorsed_by text[] DEFAULT '{}'::text[],
    superseded_by uuid,
    flags jsonb DEFAULT '[]'::jsonb,
    usage_count integer DEFAULT 0,
    modalities text[] DEFAULT '{text}'::text[],
    image_urls text[] DEFAULT '{}'::text[],
    status character varying(12) DEFAULT 'active'::character varying,
    cluster_id uuid,
    cluster_path text,
    graph_centrality double precision DEFAULT 0.0,
    pagerank_score double precision DEFAULT 0.0,
    valid_from timestamp with time zone DEFAULT now(),
    valid_to timestamp with time zone,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now(),
    last_verified_at timestamp with time zone DEFAULT now(),
    metadata jsonb DEFAULT '{}'::jsonb,
    provenance jsonb,
    gen_model text,
    gen_provider text,
    media_model text,
    media_provider text,
    node_kind character varying(12) DEFAULT 'node'::character varying,
    page_no integer,
    para_no integer,
    seq integer,
    tag_id text,
    para_hash text
);

CREATE TABLE public.sb_qa_sentences (
    qa_id uuid NOT NULL,
    ordinal integer NOT NULL,
    text text NOT NULL,
    vector real[] NOT NULL,
    created_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.sb_saved_searches (
    saved_id uuid DEFAULT gen_random_uuid() NOT NULL,
    user_id text NOT NULL,
    tenant_id uuid,
    query text NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    last_checked_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.sb_settings (
    key text NOT NULL,
    value jsonb DEFAULT '{}'::jsonb NOT NULL,
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.sb_source_chunks (
    chunk_id uuid DEFAULT gen_random_uuid() NOT NULL,
    source_id uuid,
    ordinal integer,
    text text,
    heading_path text,
    created_at timestamp with time zone DEFAULT now(),
    para_start integer,
    para_end integer,
    page_number integer
);

CREATE TABLE public.sb_sources (
    source_id uuid DEFAULT gen_random_uuid() NOT NULL,
    url text,
    canonical_url text,
    title text,
    clean_text_ref text,
    source_domain character varying(255),
    author text,
    published_at timestamp with time zone,
    authority_score double precision DEFAULT 0.5,
    quality_score double precision,
    simhash bigint,
    index_status character varying(16) DEFAULT 'cold'::character varying,
    tenant_id uuid,
    visibility character varying(12) DEFAULT 'company'::character varying,
    allowed_users uuid[] DEFAULT '{}'::uuid[],
    source_kind character varying(12) DEFAULT 'web'::character varying,
    original_ref text,
    original_filename text,
    original_content_type text,
    crawled_at timestamp with time zone DEFAULT now(),
    last_seen_at timestamp with time zone DEFAULT now(),
    content_hash text,
    fetched_at timestamp with time zone,
    nodes_extracted integer DEFAULT 0,
    recrawl_interval_hours double precision,
    next_crawl_at timestamp with time zone,
    check_count integer DEFAULT 0,
    change_count integer DEFAULT 0,
    metadata jsonb DEFAULT '{}'::jsonb
);

ALTER TABLE ONLY public.sb_clusters
    ADD CONSTRAINT sb_clusters_pkey PRIMARY KEY (cluster_id);

ALTER TABLE ONLY public.sb_edges
    ADD CONSTRAINT sb_edges_from_node_to_node_edge_type_key UNIQUE (from_node, to_node, edge_type);

ALTER TABLE ONLY public.sb_edges
    ADD CONSTRAINT sb_edges_pkey PRIMARY KEY (edge_id);

ALTER TABLE ONLY public.sb_embed_cache
    ADD CONSTRAINT sb_embed_cache_pkey PRIMARY KEY (text_sha256);

ALTER TABLE ONLY public.sb_events
    ADD CONSTRAINT sb_events_pkey PRIMARY KEY (event_id);

ALTER TABLE ONLY public.sb_growth_log
    ADD CONSTRAINT sb_growth_log_pkey PRIMARY KEY (log_id);

ALTER TABLE ONLY public.sb_qa_nodes
    ADD CONSTRAINT sb_qa_nodes_pkey PRIMARY KEY (qa_id);

ALTER TABLE ONLY public.sb_qa_sentences
    ADD CONSTRAINT sb_qa_sentences_pkey PRIMARY KEY (qa_id, ordinal);

ALTER TABLE ONLY public.sb_saved_searches
    ADD CONSTRAINT sb_saved_searches_pkey PRIMARY KEY (saved_id);

ALTER TABLE ONLY public.sb_settings
    ADD CONSTRAINT sb_settings_pkey PRIMARY KEY (key);

ALTER TABLE ONLY public.sb_source_chunks
    ADD CONSTRAINT sb_source_chunks_pkey PRIMARY KEY (chunk_id);

ALTER TABLE ONLY public.sb_sources
    ADD CONSTRAINT sb_sources_pkey PRIMARY KEY (source_id);

CREATE INDEX idx_sb_chunks_fts ON public.sb_source_chunks USING gin (to_tsvector('english'::regconfig, text));

CREATE INDEX idx_sb_chunks_source ON public.sb_source_chunks USING btree (source_id);

CREATE INDEX idx_sb_clusters_level ON public.sb_clusters USING btree (level);

CREATE INDEX idx_sb_clusters_parent ON public.sb_clusters USING btree (parent_cluster_id);

CREATE INDEX idx_sb_edges_from ON public.sb_edges USING btree (from_node);

CREATE INDEX idx_sb_edges_score ON public.sb_edges USING btree (score DESC);

CREATE INDEX idx_sb_edges_to ON public.sb_edges USING btree (to_node);

CREATE INDEX idx_sb_events_type ON public.sb_events USING btree (event_type, created_at DESC);

CREATE INDEX idx_sb_growth_log_started ON public.sb_growth_log USING btree (started_at DESC);

CREATE INDEX idx_sb_growth_log_trigger ON public.sb_growth_log USING btree (trigger);

CREATE INDEX idx_sb_qa_cluster ON public.sb_qa_nodes USING btree (cluster_id);

CREATE INDEX idx_sb_qa_created ON public.sb_qa_nodes USING btree (created_at DESC);

CREATE INDEX idx_sb_qa_origin ON public.sb_qa_nodes USING btree (origin);

CREATE INDEX idx_sb_qa_page_order ON public.sb_qa_nodes USING btree (source_id, seq) WHERE ((source_id IS NOT NULL) AND ((node_kind)::text = 'para'::text));

CREATE INDEX idx_sb_qa_pagerank ON public.sb_qa_nodes USING btree (pagerank_score DESC NULLS LAST);

CREATE INDEX idx_sb_qa_para_hash ON public.sb_qa_nodes USING btree (source_id, para_hash) WHERE ((para_hash IS NOT NULL) AND ((node_kind)::text = 'para'::text));

CREATE UNIQUE INDEX idx_sb_qa_para_key ON public.sb_qa_nodes USING btree (source_id, COALESCE(page_no, 0), para_no) WHERE ((node_kind)::text = 'para'::text);

CREATE INDEX idx_sb_qa_question_fts ON public.sb_qa_nodes USING gin (to_tsvector('english'::regconfig, question));

CREATE INDEX idx_sb_qa_sentences_qa ON public.sb_qa_sentences USING btree (qa_id);

CREATE INDEX idx_sb_qa_tag ON public.sb_qa_nodes USING btree (tag_id) WHERE (tag_id IS NOT NULL);

CREATE INDEX idx_sb_qa_tenant_vis ON public.sb_qa_nodes USING btree (tenant_id, visibility, status);

CREATE INDEX idx_sb_saved_user ON public.sb_saved_searches USING btree (user_id);

CREATE INDEX idx_sb_sources_canonical ON public.sb_sources USING btree (canonical_url);

CREATE INDEX idx_sb_sources_hash ON public.sb_sources USING btree (content_hash);

CREATE INDEX idx_sb_sources_next_crawl ON public.sb_sources USING btree (next_crawl_at);

CREATE INDEX idx_sb_sources_tenant ON public.sb_sources USING btree (tenant_id, visibility);

CREATE TRIGGER trg_sb_qa_updated BEFORE UPDATE ON public.sb_qa_nodes FOR EACH ROW EXECUTE FUNCTION public.sb_touch_updated_at();

ALTER TABLE ONLY public.sb_edges
    ADD CONSTRAINT sb_edges_from_node_fkey FOREIGN KEY (from_node) REFERENCES public.sb_qa_nodes(qa_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.sb_edges
    ADD CONSTRAINT sb_edges_to_node_fkey FOREIGN KEY (to_node) REFERENCES public.sb_qa_nodes(qa_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.sb_qa_nodes
    ADD CONSTRAINT sb_qa_nodes_cluster_id_fkey FOREIGN KEY (cluster_id) REFERENCES public.sb_clusters(cluster_id) ON DELETE SET NULL;

ALTER TABLE ONLY public.sb_qa_nodes
    ADD CONSTRAINT sb_qa_nodes_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.sb_sources(source_id) ON DELETE SET NULL;

ALTER TABLE ONLY public.sb_qa_sentences
    ADD CONSTRAINT sb_qa_sentences_qa_id_fkey FOREIGN KEY (qa_id) REFERENCES public.sb_qa_nodes(qa_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.sb_source_chunks
    ADD CONSTRAINT sb_source_chunks_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.sb_sources(source_id) ON DELETE CASCADE;

-- Monthly usage per company: AI tokens, requests, media minutes and stored bytes (limits read it).
CREATE TABLE public.sb_usage (
    tenant_id      uuid NOT NULL,
    period_year    integer NOT NULL,
    period_month   integer NOT NULL,
    total_tokens   bigint NOT NULL DEFAULT 0,
    request_count  bigint NOT NULL DEFAULT 0,
    media_minutes  integer NOT NULL DEFAULT 0,
    bytes_stored   bigint NOT NULL DEFAULT 0,
    updated_at     timestamp with time zone NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, period_year, period_month)
);
