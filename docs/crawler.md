# The crawler: NeuraSearchBot

Every Neura Search install fetches public web pages with its own crawler, NeuraSearchBot. This
page covers how it behaves, for site owners who see it in their logs and for operators who run
an install. It also covers how operators tell the bots where to start and decide how many run.
Each install also serves a short version at `https://your.domain/bot`, which is the address the
crawler's User-Agent links to.

## How it behaves

- **It names itself.** Every request carries
  `Mozilla/5.0 (compatible; NeuraSearchBot/1.0; +https://your.domain/bot)`, including pages it
  renders in a headless browser (there, `navigator.userAgent` says the same).
- **It reads robots.txt first and obeys it**, following
  [RFC 9309](https://www.rfc-editor.org/rfc/rfc9309):
  - It uses the group for `NeuraSearchBot` if there is one, otherwise the `*` group.
  - The longest matching rule wins, and a tie goes to Allow. `*` and a trailing `$` work as in
    the RFC, and the query string is part of the path.
  - It re-reads robots.txt at least once every 24 hours.
  - A robots.txt that answers 4xx means there are no rules. One that answers 5xx or 429, or
    cannot be reached, means nothing is fetched from the site until it is asked again 15 minutes
    later.
  - Redirects are checked against the robots.txt of the site they lead to. For its own fetches it
    checks every hop before following it. For pages read through Firecrawl, which follows
    redirects itself, it checks the page it lands on and drops it if that page is disallowed.
- **It obeys the page's own robots tags.** A page with `<meta name="robots" content="noindex">`
  (or `none`, or the same for `NeuraSearchBot`) is not kept, and what was kept from it before is
  withdrawn the next time it is read. A page with `nofollow` has none of its links followed, and
  a link marked `rel="nofollow"` is not followed.
- **It checks what it really asks for.** Addresses are read the way the request will send them,
  so `/public/../admin` is checked against robots.txt as `/admin`.
- **It keeps a pace.** At most one request per site every `CRAWL_MIN_INTERVAL_SECONDS` (default
  1 second, and never less than 1), or slower when robots.txt sets `Crawl-delay`. The next
  request to a site waits a full interval after the previous answer arrived, robots.txt requests
  included, and the bots have at most one page of a site in flight. This holds however many bots
  run, on however many machines (see below), give or take the few milliseconds the shared clock
  takes to answer.
- **It backs off.** A 429 or 503 answer stops requests to the site for as long as `Retry-After`
  says, up to an hour. Without that header the wait doubles from one minute up to one hour. Every
  bot of the install sees the same back-off, including requests that were already waiting for
  their turn.
- **It takes no for an answer.**
  - A page that answers 401, 403, 429 or 503, or shows an anti-bot wall, is left alone. It is not
    retried another way.
  - A site that shows a wall twice is left alone for a day.
  - It does not disguise itself as a browser, use other people's internet connections (no
    residential or mobile proxies), or solve CAPTCHAs.
- **It renders JavaScript only when a page needs it.** It first makes a plain fetch. A browser
  render follows only when that fetch returns a page that builds itself with JavaScript, under
  the same name and the same rules. While rendering, the browser loads the page's own scripts
  and styles as any browser would. Images and media are not loaded. Those loads are not checked
  against robots.txt one by one.

Known limits:

- Pages read through Firecrawl: Firecrawl does not pass on response headers, so an
  `X-Robots-Tag: noindex` header and a `Retry-After` on those pages are not seen (the page's
  `<meta name="robots">` and its 429 or 503 status are).
- Firecrawl follows redirects and looks up addresses itself. Search checks that an address is
  public before every request and drops a page that landed somewhere robots.txt disallows, but
  a name that changes what it points at between Search's check and Firecrawl's request is not
  caught there. Firecrawl runs on its own network, away from the databases.
- Each crawler process reads a site's robots.txt for itself (at most once a day each).

These rules cover every request Search makes to a web page: the bots, the page reader, the bots
that refresh pages, follow feeds and check links, site cards, YouTube captions and media links.
The code is in [search_brain/crawl_policy.py](../search_brain/crawl_policy.py), with tests in
[tests/test_crawl_policy.py](../search_brain/tests/test_crawl_policy.py) and
[tests/test_crawl_fleet.py](../search_brain/tests/test_crawl_fleet.py). A test also fails if any
module opens its own connection to the web outside this policy.

One part of the system is not this crawler: web discovery through SearXNG. To find pages on a
topic, Search asks your SearXNG, and SearXNG queries search engines under their own terms. The
pages it finds are then fetched by NeuraSearchBot under the rules above.

## For site owners

To keep NeuraSearchBot off your site, add this to your robots.txt:

    User-agent: NeuraSearchBot
    Disallow: /

To slow it down rather than stop it:

    User-agent: NeuraSearchBot
    Crawl-delay: 10

Each install is run by its own operator, and the people who wrote the software do not run or
control the installs. The `/bot` page of the install in your logs shows its operator's contact,
if they gave one.

## For operators: starting the bots

![The Crawler page: bot numbers, where the bots start, and a seed waiting.](images/crawler.webp)

The bots crawl only where you send them. Give them a **seed**: some links, or any text with links
in it (a list, a document, an email), and say how far to go. Three ways to do it, all for the
operator of the install only:

- The **Crawler page**, at `https://your.domain/brain/crawl/manage`.
- The **command line**, inside the search container:

      docker compose exec search python -m crawl_cli add https://www.example.com/ --scope site
      docker compose exec search python -m crawl_cli add --file links.txt --scope page
      docker compose exec search python -m crawl_cli seeds
      docker compose exec search python -m crawl_cli status

- The **API**: `POST /brain/crawl/seeds` with your signed-in session (see the routes listed at
  the top of [routers/crawl.py](../search_brain/routers/crawl.py)).

Each seed has a reach:

| Scope | The bots read |
|---|---|
| `page` | Only the pages you gave, and the pages their sitemaps or feeds list |
| `section` | Pages under the folder of each link, on the same site (`/docs/` and below) |
| `site` | Pages anywhere on each link's site and its subdomains, plus each site's sitemaps |
| `web` | Links anywhere, as far as the link hops allow |

And three limits you set per seed:

- **Link hops** (`max_depth`): how many links away from a starting page the bots go. The default
  is 10 for `section` and `site`, 3 for `web`; always 0 for `page`.
- **Most pages** (`max_pages`, default 10,000): the most pages this seed may put on the to-do
  list. This is what keeps a `web` seed from running forever.
- **Focus** (optional): words or phrases. A page the bots reach by following links is kept, and
  its links followed, only when it mentions one of them. Your starting pages are always kept.

Sitemap and feed addresses (`.xml`, `.xml.gz`, `.rss`, `.atom`, `/feed`) are read as lists of
pages rather than as pages. A seed can be paused (its waiting pages are held), resumed, or
removed. Removing a seed forgets its to-do list; pages already kept stay in the index.

Every page a bot reads is kept like any other page this install reads: deduplicated, archived,
split into passages and indexed. The Crawler page shows what happened to the latest pages, and
why a page was left alone.

## For operators: how many bots, and where

You decide the infrastructure. The bots fetch many different sites at once; each site still gets
at most one request per interval, so more bots means more sites in parallel, never more requests
to one site.

**Where the bots run:**

- **Inside the search service.** It runs `service_bots` bots (default 4) next to the searches
  people make. Set it to 0 to keep the search service for searches only.
- **In crawler processes of their own.** On the same machine:

      docker compose --profile crawler up -d --scale crawler=3

  Each runs `crawler_bots` bots (default 16). On another machine, run the same image with the
  same `.env`, point `POSTGRES_URL`, `REDIS_URL`, `QDRANT_URL`, `MINIO_ENDPOINT`, `EMBED_URL` and
  `FIRECRAWL_API_URL` at addresses that machine can reach over your private network (never the
  public internet), and start `python crawler.py`. Giving each crawler machine its own Firecrawl
  is how fetching capacity grows.

**How many bots:** set `service_bots` and `crawler_bots` on the Crawler page or with
`crawl_cli bots --service 4 --crawler 16`. Running bots pick up a change within seconds, with no
restart. A process with `CRAWL_BOTS` in its environment runs that many and ignores the setting
(for a bigger or smaller machine). Turning crawling off stops every bot everywhere. You can also
cap pages per 24 hours across all processes.

**Capacity on each machine:** bots wait for Firecrawl, so size it first.
`FETCH_MAX_IN_FLIGHT` and `RENDER_MAX_IN_FLIGHT` limit how many page reads one process sends to
Firecrawl at once (defaults 8 and 3 for the search service, 16 and 4 for crawler processes).
Firecrawl's own capacity is set in `docker-compose.yml` (`FIRECRAWL_WORKERS`,
`FIRECRAWL_MAX_CONCURRENT_JOBS`, `FIRECRAWL_BROWSER_POOL`, `FIRECRAWL_BROWSER_PAGES`). More bots
than Firecrawl can serve only wait in its queue.

**Where the per-site clock lives** (`CRAWL_CLOCK` in `.env`):

| Value | The clock is kept | Use it when |
|---|---|---|
| `auto` (default) | in Redis when `REDIS_URL` is set, otherwise in Postgres | almost always |
| `redis` | in Redis, shared by every process using the same Redis | many processes; the fastest shared clock |
| `postgres` | in Postgres, shared by every process using the same database | many processes and no shared Redis |
| `local` | inside each process | one process and nothing else fetching; never with crawler processes |

The shared clocks use the store's own time, so machines whose clocks disagree still keep one
pace. If the store cannot be reached, nothing is fetched until it can. Every process that fetches
for one install must use the same store.

**How the bots share the work:** the to-do list is in Postgres, one row per page, so no two bots
read the same page. A bot takes the site whose turn came longest ago, one page per site at a
time, so one big site cannot crowd out the others. A page whose bot stops halfway (a crashed
process, a restarted machine) goes back on the list after 15 minutes, and is marked failed after
three tries.

## For operators: the rest

- Set `CRAWLER_CONTACT` in `.env` (an email address or a web page), so site owners can reach you.
  `install.sh` asks for it.
- `CRAWL_MIN_INTERVAL_SECONDS` sets the pace per site. Raise it if you crawl small sites heavily.
  Values below 1 count as 1.
- Pages the crawler is refused are simply missing from your index. That is the same deal every
  well-behaved crawler accepts.
- The to-do list keeps one row per page it has seen, so it grows with the crawl. Past tens of
  millions of pages, plan for it in your database sizing ([scaling.md](scaling.md)).
