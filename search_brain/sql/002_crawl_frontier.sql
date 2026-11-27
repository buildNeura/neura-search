-- The bots' shared to-do list (crawl_frontier.py, crawler.py, docs/crawler.md).
--
-- An operator gives the bots where to start (a seed: links, or text with links in it) and how
-- far to go. Every page a bot finds within that reach is one row of sb_crawl_frontier, unique
-- by address, so no two bots fetch the same page. sb_crawl_hosts schedules the sites: a bot takes
-- the site whose turn is oldest, one page per site at a time, so one big site cannot starve the
-- others and no site has two of our requests in flight.

CREATE TABLE sb_crawl_seeds (
    seed_id      bigserial PRIMARY KEY,
    label        text NOT NULL DEFAULT '' CHECK (length(label) <= 200),
    scope        text NOT NULL CHECK (scope IN ('page', 'section', 'site', 'web')),
    max_depth    integer NOT NULL CHECK (max_depth BETWEEN 0 AND 50),
    max_pages    integer NOT NULL CHECK (max_pages BETWEEN 1 AND 100000000),
    focus        text[] NOT NULL DEFAULT '{}',          -- words a page must mention to be kept
    reach        text[] NOT NULL DEFAULT '{}',          -- sites or sections the scope stays within
    pages_queued integer NOT NULL DEFAULT 0,            -- counted against max_pages
    paused       boolean NOT NULL DEFAULT false,
    added_by     uuid,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE sb_crawl_hosts (
    host    text PRIMARY KEY,
    next_at timestamptz NOT NULL DEFAULT now(),         -- when a bot may next take a page of it
    queued  integer NOT NULL DEFAULT 0
);
CREATE INDEX sb_crawl_hosts_ready ON sb_crawl_hosts (next_at) WHERE queued > 0;

CREATE TABLE sb_crawl_frontier (
    page_id     bigserial PRIMARY KEY,
    url         text NOT NULL UNIQUE CHECK (length(url) <= 2048),
    host        text NOT NULL,
    seed_id     bigint NOT NULL REFERENCES sb_crawl_seeds (seed_id) ON DELETE CASCADE,
    depth       integer NOT NULL CHECK (depth >= 0),
    kind        text NOT NULL DEFAULT 'page' CHECK (kind IN ('page', 'list')),   -- list: a sitemap or feed
    state       text NOT NULL DEFAULT 'queued'
                CHECK (state IN ('queued', 'held', 'taken', 'done', 'gone', 'refused', 'skipped', 'failed')),
    attempts    integer NOT NULL DEFAULT 0,
    turn        integer NOT NULL DEFAULT 0,           -- times it was put back unread (pace): goes behind
    lease_until timestamptz,
    last_status integer,
    note        text CHECK (length(note) <= 300),
    added_at    timestamptz NOT NULL DEFAULT now(),
    done_at     timestamptz
);
CREATE INDEX sb_crawl_frontier_next ON sb_crawl_frontier (host, depth, turn, page_id) WHERE state = 'queued';
CREATE INDEX sb_crawl_frontier_lease ON sb_crawl_frontier (lease_until) WHERE state = 'taken';
CREATE INDEX sb_crawl_frontier_taken ON sb_crawl_frontier (host) WHERE state = 'taken';
CREATE INDEX sb_crawl_frontier_seed ON sb_crawl_frontier (seed_id, state);
CREATE INDEX sb_crawl_frontier_done ON sb_crawl_frontier (done_at) WHERE done_at IS NOT NULL;

-- One row per running crawler process (a search service or a dedicated crawler), so the
-- operator sees how many bots run and where.
CREATE TABLE sb_crawl_workers (
    worker_id  text PRIMARY KEY CHECK (length(worker_id) <= 100),
    machine    text NOT NULL CHECK (length(machine) <= 200),
    role       text NOT NULL CHECK (role IN ('service', 'crawler')),
    clock      text NOT NULL DEFAULT '' CHECK (length(clock) <= 20),   -- where its per-site clock lives
    bots       integer NOT NULL,
    busy       integer NOT NULL DEFAULT 0,
    pages      bigint NOT NULL DEFAULT 0,
    started_at timestamptz DEFAULT now() NOT NULL,
    seen_at    timestamptz NOT NULL DEFAULT now()
);

-- The per-site clock when CRAWL_CLOCK=postgres (crawl_clock.py).
CREATE TABLE sb_crawl_clock (
    host       text PRIMARY KEY,
    next_at    timestamptz NOT NULL,
    hold_until timestamptz,                        -- a 429/503 back-off: nothing before this
    strikes    integer NOT NULL DEFAULT 0
);
