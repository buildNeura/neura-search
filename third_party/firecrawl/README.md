# Firecrawl (scraper)

Search uses [Firecrawl](https://github.com/firecrawl/firecrawl) (AGPL-3.0) to turn web pages into
text. The install builds it from upstream at a pinned commit:

    a45a11d55203fc99a0e09eb2ac06ca825d1b9c2e   (upstream main, 2026-01-06)

with two changes of ours, published here under the AGPL as Firecrawl's licence requires:

- `ssrf-egress-guard.patch`: the headless browser refuses every request, redirect or sub-resource
  aimed at a loopback, private, link-local (cloud metadata), carrier-grade NAT, IPv6 unique-local
  or multicast address. A page Search is asked to read cannot use the browser to reach the
  machine it runs on or the network around it.
- `bot-user-agent.patch`: the browser presents the crawler's own name (`BOT_USER_AGENT`, set in
  `docker-compose.yml`) instead of a randomly chosen real browser's, and refuses to start without
  it. See [docs/crawler.md](../../docs/crawler.md).

To move to a newer Firecrawl, change the commit in `docker-compose.yml` and
`deploy/firecrawl-playwright/Dockerfile`, check both patches still apply in order (`git apply --check`), and
run the scraper tests.
