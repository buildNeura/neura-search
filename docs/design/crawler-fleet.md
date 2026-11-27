# Design: seeds, the shared to-do list and the per-site clock

How the operator starts the bots and decides how many run, and what keeps any number of bots on
any number of machines polite. Behaviour for site owners and operators is in
[../crawler.md](../crawler.md); this page is the design and its threat model.

## What it is

- **Seeds** (`crawl_frontier.add_seed`): the operator's starting points (links, sitemaps, feeds,
  or any text with links in it) with a reach (`page`, `section`, `site`, `web`), link hops, a page
  budget and optional focus words. Operator only: the Crawler page, `crawl_cli`, and
  `/brain/crawl/*` with an operator session.
- **The to-do list** (`sb_crawl_frontier`, Postgres): one row per page, unique by normalised
  address. `sb_crawl_hosts` schedules sites: a bot takes the site whose turn came longest ago, one
  page per site at a time (`FOR UPDATE SKIP LOCKED`), and taking it pushes the site's next turn out
  by the pace interval. A page is leased for 15 minutes; a lease that runs out puts it back, and
  three tries mark it failed.
- **The bots** (`crawler.py`): a `Runner` per process, `service` inside the search service or
  `crawler` in its own process. The number of bots comes from the `crawl` setting (re-read every
  few seconds) or the process's `CRAWL_BOTS`.
- **The per-site clock** (`crawl_clock.py`): `local`, `redis` (an atomic Lua script on Redis's
  `TIME`) or `postgres` (one upsert under the row lock, on `clock_timestamp()`), chosen with
  `CRAWL_CLOCK`. Every request any part of Search makes goes through `crawl_policy.admit`, which
  asks the clock. Back-off (429/503) is written to the same clock.

Two layers, on purpose: the to-do list only schedules, so bots do not pile onto one site; the
clock decides whether a request may go out, for the bots and for everything else that fetches
(searches that read pages, refresh, feeds, link checks).

## Threat model

People who might misuse it: a visitor with no account; a member or a company owner or admin who
is not the operator; an app or API key; the owner of a website the bots visit, who controls its
pages, links, robots.txt, sitemaps and redirects; anyone who can make the operator's browser send
a request. Out of scope: a hostile operator, and the operator's own machines and networks.

| # | Abuse | What stops it | Proved by |
|---|---|---|---|
| C1 | Someone other than the operator adds seeds or changes the bots | Every `/brain/crawl` route needs the operator (`require_admin`, which only the command line grants); API keys and apps never hold `brain:admin`, so there is no MCP or `/v1` route to it | `test_only_the_operator_reaches_the_controls` |
| C2 | A site the operator visits makes their browser add a seed | Writes refuse a foreign `Origin`; bodies are JSON only; the session cookie is SameSite=Lax | `test_the_operator_starts_and_steers_the_bots` |
| C3 | A seed, link, sitemap entry or redirect points the bots at an internal address | Only http(s) without user:password@ gets on the list; every fetch checks the address is public at fetch time (and Firecrawl's egress guard) | `test_normalize_refuses_*`, the Step 1 SSRF tests |
| C4 | A hostile site keeps the bots busy forever (endless calendars, session links) | Per-seed page budget counted when a page joins the list (sitemap and feed rows count too); link hops at most 50; addresses at most 2,048 characters; at most 500 links per page and 50,000 entries per sitemap | `test_the_page_budget_and_duplicates`, `test_links_are_capped_per_page` |
| C5 | A hostile page uses the bots against a third site (thousands of links to it, or a sitemap or robots.txt `Sitemap:` line naming it) | Scopes other than `web` stay on the seed's sites, for links, sitemaps and the sitemaps they name; a sitemap's entries must be on its own site; on any scope the third site gets one request per interval from the whole install and its robots.txt is obeyed; the budget bounds the total | `test_reach_of_each_scope`, `test_two_processes_of_bots_keep_one_pace_per_site` |
| C6 | A sitemap bomb (a gzip that expands to gigabytes) | At most 20 MB read off the wire and 50 MB after decompressing | `test_a_gzip_bomb_stops_at_the_limit` |
| C7 | Hostile HTML or XML makes a parser hang | Scans bounded to 2 MB of HTML; patterns without nested repetition | review |
| C8 | Many bots on many machines exceed one request per site per interval | One shared clock; slot reserved in one atomic step on the store's own time; the next turn counted from the previous answer (so a queue in Firecrawl cannot bunch requests); robots.txt requests take turns too; the to-do list hands out one page per site, and only for sites with nothing in flight | `test_redis_clock_*`, `test_postgres_clock_*`, `test_two_processes_*`, `test_one_claim_never_hands_out_two_pages_of_a_site`, `test_robots_txt_waits_its_turn_too` |
| C17 | A link written with `..` or `%2e%2e` gets past robots.txt or a section's reach | Addresses normalised as they will be sent (RFC 3986 dot segments, unreserved escapes, backslashes read as slashes, plain host characters only); robots.txt checked against that path | review probes (dot segments) |
| C18 | A compressed answer expands into gigabytes in memory | Only gzip and deflate are asked for; the size limit is counted on the wire and decompression stops at the same limit; any other encoding is refused | review probes (bombs) |
| C19 | A page or sitemap stalls the service with input built to make a parser backtrack | Every scanner takes time in proportion to its input (one-pass tag, attribute and sitemap readers; robots.txt wildcards matched piece by piece); page scans run off the event loop | review probes (parsers) |
| C9 | Machines with different clocks disagree about whose turn it is | The shared clocks use Redis `TIME` or Postgres `clock_timestamp()`, never the machine's time | review |
| C10 | The shared clock is down, and bots fetch anyway | No answer within 2 seconds (connecting included) means no request (`CLOCK_NO`), robots.txt included; the page goes back on the list without using a try | `test_an_unreachable_*_clock_means_no_fetch`, `test_refusals_are_booked_*` |
| C11 | A site's "slow down" reaches one process and not the others, or requests already waiting go out anyway | Back-off is written to the shared clock as a hold that a waiting request checks again before it goes | `test_backoff_on_a_shared_clock_reaches_the_other_processes` |
| C12 | A page says noindex or nofollow and is kept or followed anyway | `<meta name="robots">` and `NeuraSearchBot` directives, `rel="nofollow"`, on the page reader and the structured reader; what was kept before is withdrawn when the page turns noindex; a wall that also says noindex still counts as a wall | `test_robots_meta`, `test_reader_returns_links_and_a_noindex_page_*`, `test_depth_focus_noindex_and_nofollow` |
| C13 | Crawled text (addresses, notes, labels) runs as script on the Crawler page | Every value is set with `textContent`; the page holds no data and has a strict CSP | `test_the_crawler_page_holds_no_data_*`, `test_inline_scripts_parse[crawler]` |
| C14 | Crawl bookkeeping starves sign-ins and searches of database connections | The to-do list and the Postgres clock use their own pool of at most 6 connections | review |
| C15 | A crashed bot loses its page, two bots read the same one, or a site's count of waiting pages drifts and strands pages | Leases and the sweep (a paused seed's pages go back held); claims lock each page and read its seed after the lock; removing a seed subtracts exactly what it deleted; counts are recounted every ten minutes | `test_two_processes_never_take_the_same_page`, `test_a_page_whose_bot_died_*`, review probes (races) |
| C16 | Turning crawling off, or a daily limit, does not reach every process | Every process reads the setting every few seconds; off means no bots even where `CRAWL_BOTS` is set | `test_bot_numbers_follow_the_operator` |

**Accepted, and why.**

- The pace is per host name, as in RFC 9309 and Crawl-delay. A site that serves many subdomains
  from one server gets one interval per subdomain. With `site` or `web` scope and a site that links
  thousands of its own subdomains, that server sees more than one request per interval. The page
  budget bounds the total.
- Bots on one install are at-least-once: a page whose lease ran out while its bot was still
  working can be read twice. The lease (15 minutes) is far longer than a page read.
- A page that redirects off its seed's sites is kept (it was fetched under the rules); its links
  are followed only within reach.
- The to-do list keeps one row per page seen; at hundreds of millions of pages it needs splitting
  ([../scaling.md](../scaling.md)).
- Firecrawl follows redirects and resolves names itself: a name that changes what it points at
  between Search's public-address check and Firecrawl's request is not caught by Search (Firecrawl
  sits on its own network, away from the data stores). Firecrawl also passes on no response
  headers, so `X-Robots-Tag` and `Retry-After` on pages read through it are not seen.
- A process configured with a different clock than the rest does not share their pace; the
  Crawler page shows when the running processes disagree.

## Review (2026-11-27)

An independent reviewer was asked to break each row above and proved 16 problems with probes
(runnable tests that fail on the code as it was). All were fixed and each is pinned by a test in
`tests/test_crawl_fleet.py` or `tests/test_crawl_policy.py`; the reviewer's probes were then run
again against the fixed code.

| Severity | Finding | Fix |
|---|---|---|
| High | Hostile HTML, sitemaps or robots.txt wildcards made the parsers backtrack: one 12 KB tag froze the whole service for seconds, a 1 KB sitemap for 25 s | One-pass scanners for tags, attributes and sitemaps; robots.txt wildcards matched piece by piece; page scans off the event loop (C19) |
| High | `/public/../admin` and `%2e%2e` got past robots.txt and a section's reach, because the check saw the raw path and the request sent the resolved one | Addresses normalised as sent; robots.txt checked on that path (C17) |
| High | An 8 KB compressed answer (zstd) grew the process by about 500 MB before the size limit was looked at | Wire-counted limit, bounded decompression, only gzip and deflate accepted (C18) |
| Medium | The page reader did not check the address was public at request time (only when robots.txt was first read) | Checked on every request (C3); DNS rebinding inside Firecrawl recorded under Accepted |
| Medium | Sitemap indexes and robots.txt `Sitemap:` lines ignored the seed's reach | Reach and the sitemap's own site applied to every list (C5) |
| Medium | Firecrawl's queue could bunch two requests to one site; the to-do list could have two pages of a site in flight | Next turn counted from the answer; one request per site in flight per process; one page per site in flight in the to-do list (C8) |
| Medium | A JavaScript page on a site with a long Crawl-delay was fetched every cycle and never read | The bots wait up to two minutes for a site's turn; a refusal after a real request uses a try; a page put back goes behind the site's others |
| Medium | Removing a seed while a bot claimed could strand another seed's pages | Removal subtracts exactly the rows it deleted; claims lock pages; counts recounted every ten minutes (C15) |
| Medium | noindex pages could still be kept through the structured reader, and pages that turned noindex stayed | Structured reader obeys noindex; withdrawn on the next read (C12) |
| Medium | A bot wall that also said noindex no longer struck the site | Wall checked before noindex |
| Medium | A 10,000-address seed or a big reach froze the service for tens of seconds | Reach lookups by set and sorted prefixes |
| Low | Requests already waiting their turn still went out after a 429; robots.txt requests skipped the clock; pausing leaked pages in flight; a claim racing a re-seed used the old seed's settings; focus words skipped sitemap pages | Back-off holds re-checked after waiting; robots.txt takes turns; paused pages come back held; seed read after the page lock; sitemap pages count as one hop |

One more was found while fixing these: under some query plans a single claim handed out every
page of a site at once (the page-picking subquery was re-run per updated row). Claims now pick
and take in two statements (`test_one_claim_never_hands_out_two_pages_of_a_site`).

Two probes could not be re-run as written, because they staged their race inside the statements
the fixes removed (a seed-removal race keyed on the old query; a re-seed racing a claim, which
now waits on the claim's lock). Both properties are covered by new tests. Two measured memory
inside httpx's in-memory test responses, which decode in advance; the replacement test streams
the body as a server does.
