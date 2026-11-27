"""
Adversarial security verification for the pasted-link path (retrieval/site_lookup.py).

This module takes a URL straight from an untrusted caller, fetches it SERVER-SIDE, and hands what
it finds to a browser. That is three attack surfaces at once, so each is proven here rather than
asserted:

  P1  Scheme/target discipline: only public http(s) sites are ever accepted. javascript:/data:/
      file:, IP literals, loopback + metadata addresses, single-label docker service names,
      userinfo spoofs ("real.com@evil.tld") and explicit ports are refused at the ONE entry point.
  P2  No injection reaches a client: every link plucked out of hostile HTML is re-validated to
      http(s), and every text field is tag-stripped — a `javascript:` href on the fetched page can
      never become a link in ours.
  P3  Bounded work: hostile HTML (huge, deeply nested, pathological anchors) is truncated and
      every regex completes in linear-ish time — no ReDoS, no unbounded output.
  P4  Same-site discipline: only the site's OWN pages are listed as its pages; a third-party or
      protocol-relative link on the page can't smuggle another host into the card.
  P5  Purity of the parse layer: detection + plucking do no I/O (network access happens only in
      profile(), behind the resolve-first + SSRF gates).
  P6  Contract: seed_sources never emits a source the grow stream would silently drop.

Runnable standalone (no pytest needed):  python3 tests/test_site_lookup_security.py
"""
from __future__ import annotations

import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# site_lookup imports clients.firecrawl for the fetch it performs INSIDE profile(); the parse layer
# under test here needs none of it, so stub the module rather than dragging in the scrape stack.
if "clients.firecrawl" not in sys.modules:
    _fc = types.ModuleType("clients.firecrawl")

    async def _unavailable(*_a, **_kw):
        raise AssertionError("the parse layer must not perform I/O")

    _fc.scrape = _unavailable
    _fc.scrape_structured = _unavailable
    _clients = sys.modules.get("clients") or types.ModuleType("clients")
    # Keep the package's __path__ real. A bare ModuleType has none, so once this stub lands in
    # sys.modules EVERY other `from clients import <x>` in the run dies with "unknown location"
    # — the stub silently breaks sibling test modules that need the genuine submodules.
    if not hasattr(_clients, "__path__"):
        _clients.__path__ = [str(Path(__file__).resolve().parent.parent / "clients")]
    _clients.firecrawl = _fc
    sys.modules["clients"], sys.modules["clients.firecrawl"] = _clients, _fc

from retrieval import site_lookup as S  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if cond:
        PASS += 1
    else:
        raise SystemExit(f"SECURITY PROPERTY FAILED: {name} {detail}")


# --- P1: only public http(s) sites are accepted ---------------------------------------------------

REJECT = [
    ("javascript:alert(1)", "js scheme"),
    ("JaVaScRiPt://example.com/%0aalert(1)", "js scheme, mixed case + newline payload"),
    ("data:text/html,<script>alert(1)</script>", "data URI"),
    ("file:///etc/passwd", "file scheme"),
    ("ftp://example.com/x", "non-web scheme"),
    ("//evil.com/x", "protocol-relative"),
    ("http://127.0.0.1/admin", "loopback literal"),
    ("http://127.0.0.1:8080/admin", "loopback + port"),
    ("http://169.254.169.254/latest/meta-data/", "cloud metadata"),
    ("http://[::1]/", "IPv6 loopback"),
    ("http://10.0.0.5/", "RFC1918"),
    ("1.2.3.4", "bare IP literal"),
    ("http://localhost", "single-label host"),
    ("http://minio/bucket", "docker service name"),
    ("http://real-bank.com@evil.tld/", "userinfo spoof"),
    ("http://user:pass@evil.tld/", "credentials"),
    ("http://example.com:22/", "explicit port"),
    ("https://example.com/\nHost: evil", "CRLF injection"),
    ("https://example.com/\r\nX: y", "CRLF injection 2"),
    ("https://exam\tple.com/", "embedded control char"),
    ("what is teacherscafeteria.ca", "ordinary text query"),
    ("notes.md", "filename"),
    ("main.py", "filename"),
    ("3.14", "number"),
    ("", "empty"),
    ("a" * 4000 + ".com", "over-long"),
]

ACCEPT = [
    ("http://teacherscafeteria.ca", "http://teacherscafeteria.ca/"),
    ("https://example.com/about", "https://example.com/about"),
    ("www.example.com", "https://www.example.com/"),
    ("example.com/menu?x=1", "https://example.com/menu?x=1"),
    ("sub.example.co.uk/p", "https://sub.example.co.uk/p"),
    ("HTTPS://EXAMPLE.COM/Path", "https://example.com/Path"),
]


def p1_targets():
    print("\nP1 — scheme / target discipline (the SSRF + XSS entry point)")
    for q, why in REJECT:
        check(f"reject {why}", S.parse_url_query(q) is None, repr(q[:44]))
    for q, want in ACCEPT:
        got = S.parse_url_query(q)
        check(f"accept {q[:38]}", got == want, f"got {got!r}")
    # profile() has exactly ONE entry point — no "it already starts with http" bypass.
    src = (Path(__file__).resolve().parent.parent / "retrieval" / "site_lookup.py").read_text()
    body = src[src.index("async def profile("):]
    check("profile() gates on parse_url_query only",
          "target = parse_url_query(url)" in body and "startswith((\"http://\"" not in body)
    check("profile() resolves before fetching",
          body.index("await resolve(") < body.index("firecrawl.scrape"))
    check("profile() passes the shared SSRF guard", "ingest_guard.sanitize_source_url" in body)


# --- P2: nothing injectable survives the pluck ----------------------------------------------------

HOSTILE_HTML = """
<html><head><title>Real Site <script>alert(1)</script></title>
<meta property="og:title" content='X" onload="alert(1)'>
<meta name="description" content="&lt;script&gt;alert(2)&lt;/script&gt;">
<link rel="icon" href="javascript:alert(3)">
</head><body>
<a href="javascript:alert(4)">Menu</a>
<a href="JaVaScRiPt:alert(5)">About</a>
<a href="java&#09;script:alert(6)">Contact</a>
<a href="&#106;avascript:alert(8)">Entity-encoded</a>
<a href=" JAVASCRIPT&#58;alert(9)">Leading space + entity colon</a>
<a href="data:text/html,<script>alert(7)</script>">Docs</a>
<a href="vbscript:msgbox(1)">Legacy</a>
<a href="/real-page">Real page</a>
<a href="https://www.youtube.com/@real">YouTube</a>
<a href="https://facebook.com/sharer/sharer.php?u=x">Share</a>
<a href="https://instagram.com/">Instagram badge</a>
</body></html>
"""


def p2_no_injection():
    print("\nP2 — hostile page content cannot become a link or markup in ours")
    base = "https://real.example/"
    pages = S._pluck_pages(base, HOSTILE_HTML)
    socials = S._pluck_socials(base, HOSTILE_HTML)
    urls = [p["url"] for p in pages] + [s["url"] for s in socials]
    check("no non-http(s) URL survives", all(u.startswith(("http://", "https://")) for u in urls),
          str(urls))
    check("javascript: hrefs dropped", not any("javascript" in u.lower() for u in urls))
    check("tab-obfuscated javascript dropped",
          S._safe_link(base, "java\tscript:alert(1)") == "")
    check("entity-obfuscated javascript dropped",
          all(S._safe_link(base, s) == "" for s in
              ("java&#09;script:alert(1)", "&#106;avascript:alert(1)",
               " JAVASCRIPT&#58;alert(1)", "&#74;avascript&colon;alert(1)")),
          repr([S._safe_link(base, s) for s in
                ("java&#09;script:alert(1)", "&#106;avascript:alert(1)",
                 " JAVASCRIPT&#58;alert(1)", "&#74;avascript&colon;alert(1)")]))
    check("data:/vbscript:/blob: dropped",
          all(S._safe_link(base, s) == "" for s in
              ("data:text/html,x", "vbscript:x", "blob:https://x/y", "about:blank")))
    check("fragment-only href dropped", S._safe_link(base, "#top") == "")
    check("real page kept", any(u.endswith("/real-page") for u in urls), str(urls))
    check("share widget is not a social profile",
          not any("sharer" in u for u in [s["url"] for s in socials]))
    check("bare network root is not a social profile",
          not any(u.rstrip("/") in ("https://instagram.com", "https://facebook.com")
                  for u in [s["url"] for s in socials]))
    check("labels are tag-stripped",
          all("<" not in p["title"] and ">" not in p["title"] for p in pages))
    check("_clean_text strips markup + control chars",
          S._clean_text("<b>a</b>\x00<script>x</script>\r\nb", 100) == "a x b",
          repr(S._clean_text("<b>a</b>\x00<script>x</script>\r\nb", 100)))


# --- P3: bounded work on hostile input -------------------------------------------------------------

def p3_bounded():
    print("\nP3 — bounded work (no ReDoS, no unbounded output)")
    base = "https://real.example/"
    budget = 3.0
    storms = [
        ('<a href="' + "a" * 50_000 + '">x</a>' * 40, "over-long hrefs"),
        ('<a href="/p">' + "<" * 60_000 + "</a>", "unclosed-tag wall"),
        ("<a " + 'x="y" ' * 40_000 + 'href="/p">t</a>', "attribute storm"),
        ('<meta property="og:title" content="' + "a" * 200_000, "unterminated meta"),
        ("<title>" + "a" * 300_000, "unterminated title"),
        ('<a href="/p">' + "a" * 300_000 + "</a>", "giant anchor text"),
    ]
    for html_in, why in storms:
        t0 = time.monotonic()
        S._meta_map(html_in[: S._HTML_CAP])
        S._pluck_pages(base, html_in[: S._HTML_CAP])
        S._pluck_socials(base, html_in[: S._HTML_CAP])
        dt = time.monotonic() - t0
        check(f"linear-ish on {why}", dt < budget, f"{dt:.2f}s")
    many = "".join(f'<a href="/p{i}">page {i}</a>' for i in range(5_000))
    pages = S._pluck_pages(base, many)
    check("page count capped", len(pages) <= S._MAX_PAGES, str(len(pages)))
    socials = S._pluck_socials(
        base, "".join(f'<a href="https://www.youtube.com/@a{i}">y</a>' for i in range(5_000)))
    check("social count capped", len(socials) <= S._MAX_SOCIALS, str(len(socials)))
    check("labels length-capped",
          all(len(p["title"]) <= 80 for p in S._pluck_pages(
              base, '<a href="/p">' + "x" * 5_000 + "</a>")))
    check("HTML cap is bounded", 0 < S._HTML_CAP <= 1_000_000, str(S._HTML_CAP))


# --- P4: only the site's own pages are its pages ----------------------------------------------------

def p4_same_site():
    print("\nP4 — same-site discipline")
    base = "https://shop.example.co.uk/"
    html_in = """
      <a href="/a">own</a>
      <a href="https://other.example.co.uk/b">own sibling</a>
      <a href="https://evil.tld/c">third party</a>
      <a href="//evil.tld/d">protocol-relative third party</a>
      <a href="https://example.co.uk.evil.tld/e">suffix-confusion host</a>
      <a href="/img.png">asset</a>
      <a href="/">root</a>
    """
    urls = [p["url"] for p in S._pluck_pages(base, html_in)]
    check("third-party links excluded", not any("evil.tld" in u for u in urls), str(urls))
    check("suffix-confusion host excluded",
          not any("example.co.uk.evil.tld" in u for u in urls), str(urls))
    check("own + sibling subdomain kept", len(urls) == 2, str(urls))
    check("assets excluded", not any(u.endswith(".png") for u in urls))
    check("root excluded (it IS the site)", not any(u.rstrip("/").endswith(".uk") for u in urls))
    check("registrable() handles 2-label suffixes",
          S.registrable("shop.example.co.uk") == "example.co.uk"
          and S.registrable("www.example.com") == "example.com")
    # The sitemap fallback reads a file the SITE controls — same discipline applies to every <loc>.
    hostile_map = """<?xml version="1.0"?><urlset>
      <loc>https://x.example/about-us</loc>
      <loc>https://evil.tld/steal</loc>
      <loc>javascript:alert(1)</loc>
      <loc>https://x.example.evil.tld/nope</loc>
      <loc>https://x.example/logo.png</loc>
      <loc>https://x.example/</loc>
    </urlset>"""
    smp = [p["url"] for p in S._locs_to_pages("https://x.example/", hostile_map)]
    check("sitemap: only same-site http(s) pages survive",
          smp == ["https://x.example/about-us"], str(smp))
    check("sitemap: entry count capped",
          len(S._locs_to_pages("https://x.example/", "".join(
              f"<loc>https://x.example/p{i}</loc>" for i in range(2_000)))) <= S._MAX_PAGES)
    check("sitemap: read size is capped", S._SITEMAP_BYTES <= 1_000_000, str(S._SITEMAP_BYTES))


# --- P5: the parse layer performs no I/O -------------------------------------------------------------

def p5_purity():
    print("\nP5 — parse layer purity")
    import socket as _socket
    orig = _socket.socket

    def _boom(*_a, **_kw):
        raise AssertionError("the parse layer opened a socket")

    _socket.socket = _boom
    try:
        for q, _ in ACCEPT:
            S.parse_url_query(q)
        S._pluck_pages("https://x.example/", HOSTILE_HTML)
        S._pluck_socials("https://x.example/", HOSTILE_HTML)
        S._meta_map(HOSTILE_HTML)
        check("detection + plucking open no sockets", True)
    finally:
        _socket.socket = orig


# --- P6: seed_sources honours the grow stream's contract ---------------------------------------------

def p6_seed_contract():
    print("\nP6 — seed contract")
    prof = {"reachable": True, "url": "https://x.example/", "host": "x.example", "title": "X",
            "description": "", "pages": [{"url": "https://x.example/a", "title": "A"},
                                         {"url": "https://x.example/b", "title": ""}]}
    seeds = S.seed_sources(prof)
    check("every seed carries non-empty content (the stream drops empty ones)",
          all((s.get("content") or "").strip() for s in seeds), str(seeds))
    check("the site itself leads with the top score",
          seeds[0]["url"] == "https://x.example/" and seeds[0]["score"] == 1.0)
    check("own pages rank above any web result", all(s["score"] >= 0.70 for s in seeds))
    check("unreachable site seeds nothing",
          S.seed_sources({"reachable": False, "host": "x.example"}) == [])
    check("empty profile seeds nothing", S.seed_sources({}) == [])


if __name__ == "__main__":
    p1_targets()
    p2_no_injection()
    p3_bounded()
    p4_same_site()
    p5_purity()
    p6_seed_contract()
    print(f"\nALL SECURITY PROPERTIES HOLD ({PASS} checks passed)")
