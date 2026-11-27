"""
GET /bot — the page our User-Agent links to. A site owner who finds NeuraSearchBot in their logs
learns here what it is, how it behaves, how to stop it, and who runs this install.
"""
from __future__ import annotations

import html

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

import crawl_policy
from config import get_settings

router = APIRouter()

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{token}</title>
<style>
  :root {{ color-scheme: light dark; --ink:#1d1d1f; --mute:#5f6368; --line:#d9d9de; --code:#f3f3f5; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --ink:#ececf0; --mute:#a3a3ab; --line:#3a3a40; --code:#242428; }} }}
  body {{ font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink);
         max-width: 42rem; margin: 3rem auto; padding: 0 1.25rem; }}
  h1 {{ font-size: 1.6rem; margin: 0 0 .25rem; }}
  h2 {{ font-size: 1.05rem; margin: 2rem 0 .5rem; }}
  p, li {{ color: var(--ink); }}
  .sub {{ color: var(--mute); margin: 0; }}
  ul {{ padding-left: 1.2rem; }}
  li {{ margin: .3rem 0; }}
  pre, code {{ font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--code); }}
  pre {{ padding: .8rem 1rem; border-radius: 8px; border: 1px solid var(--line); overflow-x: auto; }}
  code {{ padding: .1rem .3rem; border-radius: 4px; }}
  a {{ color: inherit; }}
</style></head>
<body>
<h1>{token}</h1>
<p class="sub">The web crawler of the Neura Search install at {host}</p>

<p>Neura Search is open-source software that companies run on their own machines to search the
web and their own knowledge. This crawler fetches public pages for this install: the sites its
operator chose to index, pages that people using it search for, and those pages again later for
changes.</p>

<h2>How it behaves</h2>
<ul>
  <li>It reads your <code>robots.txt</code> before anything else on your site and obeys it
      (<a href="https://www.rfc-editor.org/rfc/rfc9309">RFC 9309</a>). Rules for
      <code>{token}</code> apply to it; without those, the rules for <code>*</code> do.</li>
  <li>It always names itself: <code>{ua}</code></li>
  <li>It makes at most one request to your site every {interval}, however many of its bots are
      running, and waits longer when your robots.txt sets a <code>Crawl-delay</code>.</li>
  <li>It obeys <code>&lt;meta name="robots"&gt;</code>: a <code>noindex</code> page is not kept,
      and the links of a <code>nofollow</code> page, or a <code>rel="nofollow"</code> link, are
      not followed.</li>
  <li>When your site answers 429 or 503 it backs off, for as long as <code>Retry-After</code>
      says if you send one.</li>
  <li>It does not disguise itself as a browser, use other people's internet connections, or
      solve CAPTCHAs. When your site refuses it, it leaves the page alone.</li>
</ul>

<h2>To stop it</h2>
<p>Add this to your robots.txt. It reads robots.txt again at least once a day, so the change
takes effect within 24 hours.</p>
<pre>User-agent: {token}
Disallow: /</pre>

<h2>Who runs it</h2>
<p>{contact}</p>
<p class="sub">Each Neura Search install is run by its own operator. The people who wrote the
software do not run or control the installs.</p>
</body></html>
"""


def _contact_html(contact: str) -> str:
    c = (contact or "").strip()
    if not c:
        return "The operator of this install has not published a contact."
    if c.lower().startswith("https://") and " " not in c:
        safe = html.escape(c, quote=True)
        return f'The operator of this install: <a href="{safe}" rel="nofollow">{safe}</a>'
    return f"The operator of this install: {html.escape(c)}"


def _interval(seconds: float) -> str:
    s = float(seconds)
    if s == 1:
        return "second"
    return f"{s:g} seconds"


@router.get("/bot", response_class=HTMLResponse, include_in_schema=False)
async def bot_page() -> HTMLResponse:
    s = get_settings()
    host = html.escape(s.public_base.split("://", 1)[-1] or "this address")
    body = _PAGE.format(token=crawl_policy.BOT_TOKEN, host=host,
                        ua=html.escape(crawl_policy.user_agent()),
                        interval=_interval(s.crawl_min_interval_seconds),
                        contact=_contact_html(s.crawler_contact))
    return HTMLResponse(body, headers={
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
                                   "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        "Cache-Control": "public, max-age=3600",
        "X-Content-Type-Options": "nosniff",
    })
