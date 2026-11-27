# The crawler: NeuraSearchBot

Every Neura Search install fetches public web pages with its own crawler, NeuraSearchBot. This
page describes how it behaves, for site owners who see it in their logs and for operators who run
an install. Each install also serves a short version at `https://your.domain/bot`, which is the
address the crawler's User-Agent links to.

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
- **It keeps a pace.** At most one request per site every `CRAWL_MIN_INTERVAL_SECONDS` (default
  1 second), or slower when robots.txt sets `Crawl-delay`.
- **It backs off.** A 429 or 503 answer pushes the site's next request out, for as long as
  `Retry-After` says. Without that header the wait doubles from one minute up to one hour.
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

These rules cover every request Search makes to a web page: the page reader, the bots that refresh
pages, follow feeds and check links, site cards, YouTube captions and media links. The code is in
[search_brain/crawl_policy.py](../search_brain/crawl_policy.py), with tests in
[tests/test_crawl_policy.py](../search_brain/tests/test_crawl_policy.py). A test also fails if
any module opens its own connection to the web outside this policy.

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

## For operators

- Set `CRAWLER_CONTACT` in `.env` (an email address or a web page), so site owners can reach you.
  `install.sh` asks for it.
- `CRAWL_MIN_INTERVAL_SECONDS` sets the pace per site. Raise it if you crawl small sites heavily.
  Never lower it below 1.
- Pacing is kept inside the search service, which is right for the single service in
  `docker-compose.yml`. When you run several fetch workers ([scaling.md](scaling.md)), keep the
  per-site clock in a shared store so the workers together still make one request per interval.
- Pages the crawler is refused are simply missing from your index. That is the same deal every
  well-behaved crawler accepts.
