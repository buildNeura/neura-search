# Firecrawl (scraper)

Search uses [Firecrawl](https://github.com/firecrawl/firecrawl) (AGPL-3.0) to turn web pages into
text. The install builds it from upstream at a pinned commit:

    a45a11d55203fc99a0e09eb2ac06ca825d1b9c2e   (upstream main, 2026-01-06)

with one change of ours, `ssrf-egress-guard.patch`: the headless browser refuses every request,
redirect or sub-resource aimed at a loopback, private, link-local (cloud metadata), carrier-grade
NAT, IPv6 unique-local or multicast address. A page Search is asked to read cannot use the
browser to reach the machine it runs on or the network around it. The patch is published here
under the AGPL, as Firecrawl's licence requires.

To move to a newer Firecrawl, change the commit in `docker-compose.yml` and
`deploy/firecrawl-playwright/Dockerfile`, check the patch still applies (`git apply --check`), and
run the scraper tests.
