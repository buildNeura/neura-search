"""
Adversarial security verification for Page Partitioning Phase 0 (tiling.py + scripts/tile_preview.py).

The tiler runs SERVER-SIDE on attacker-controlled page content; the preview harness renders that
content into HTML a human opens. Properties proven here (charter: demonstrated, not asserted):

  P1  No ReDoS: every regex path completes in linear-ish time on pathological inputs.
  P2  Bounded output: no tile ever exceeds _TILE_HARD; tile count never exceeds MAX_TILES;
      oversized input is truncated at MAX_INPUT and FLAGGED (fail bounded, never unbounded).
  P3  No XSS: hostile page text / headings / quality reasons cannot escape html-escaping in the
      preview report (script tags, event handlers, attribute breakouts, </pre> breakouts).
  P4  Quality-gate hardening: base64/data-URI blobs and unbroken-token walls are junk, never
      "quality" para-node candidates.
  P5  Purity: the tiler performs no I/O — no network, no filesystem, no subprocess (its only
      attack surface is CPU/memory, which P1/P2 bound).

Runnable standalone (no pytest needed):  python3 tests/test_tiling_security.py
"""
from __future__ import annotations

import html
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import tiling  # noqa: E402
from tiling import HI, MAX_INPUT, MAX_TILES, _TILE_HARD, tile  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if cond:
        PASS += 1
    else:
        raise SystemExit(f"SECURITY PROPERTY FAILED: {name} {detail}")


BUDGET = 3.0  # recalibrated to the host in main() — the property is LINEARITY, not wall-clock


def _calibrate() -> float:
    """Budgets must scale to the machine (the prod container CPU measures ~4.5x slower than the
    dev laptop; a fixed 3s budget false-failed honest linear corpora there). Baseline = tiling a
    plain 2MB linear page on THIS host; budget = max(3s, 4x baseline). The worst honest linear
    corpus measures ~1.4x baseline; the pre-fix quadratic attack measured ~65x — the margin holds
    on any hardware."""
    t0 = time.monotonic()
    tile("word " * 400_000)
    return max(3.0, 4 * (time.monotonic() - t0))


def timed(name: str, text: str, budget: float | None = None):
    t0 = time.monotonic()
    tiles = tile(text)
    dt = time.monotonic() - t0
    limit = budget or BUDGET
    check(f"P1 {name}", dt < limit,
          f"{dt:.2f}s (budget {limit:.1f}s) for {len(text):,} chars -> {len(tiles)} tiles")
    return tiles


def p1_redos():
    print("P1 — ReDoS / pathological-input timing (budget 3s each):")
    timed("unclosed md links", "[" * 200_000)
    timed("link-syntax storm", "[a](" * 60_000 + ")" * 60_000)
    timed("image-syntax storm", "![x](y)" * 50_000)
    timed("heading wall", ("#" * 6 + " h\n") * 120_000)
    timed("setext bait", ("word\n" + "=" * 500 + "\n") * 30_000)
    timed("table wall", ("|" + "a|" * 200 + "\n") * 5_000)
    timed("list shatter", "- x\n\n" * 150_000)
    timed("pipe/bullet soup", "| • · » \\ " * 100_000)
    timed("chrome-word repeat", "cookie privacy policy sign in subscribe " * 40_000)
    timed("no-punctuation blob", "word " * 400_000)
    timed("one giant line", "a" * (MAX_INPUT + 500_000))
    timed("form-feed storm", "\f" * 100_000)
    timed("blank-line storm", "a\n\n" * 300_000)
    timed("unicode soup", "​ �\U0001f600" * 100_000)


def p1_bracket_storms():
    # 2026-07-09 audit finding: space-broken bracket walls evade the \S{200,} run gate (every run
    # stays under 200 chars) yet each '[' makes the link regex scan to end-of-tile — O(n^2)
    # grading, measured 46.5s on this exact 2MB input before the _bracket_cost shield.
    print("P1b — bracket storms that evade the unbroken-run gate (audit 2026-07-09):")
    storm = "\n\n".join([" ".join(["[" * 199] * 60)] * 160)
    ts = timed("space-broken bracket storm", storm)
    check("P1b storm tiles never quality", all(not t.quality for t in ts))
    check("P1b storm tiles carry no media", all(not t.images and not t.videos for t in ts))
    timed("balanced bracket wall", "\n\n".join([("[" * 1400 + "]" * 1400 + " ")] * 700))
    timed("space-broken image storm", "\n\n".join([" ".join(["![" * 99] * 60)] * 160))
    # false-positive guard: heavily-linked REAL prose (every noun linked) must stay quality
    wiki = ("The [light reactions](https://en.wikipedia.org/wiki/Light-dependent_reactions) of "
            "[photosynthesis](https://en.wikipedia.org/wiki/Photosynthesis) convert solar energy "
            "into the chemical bonds of [ATP](https://en.wikipedia.org/wiki/Adenosine_triphosphate) "
            "and NADPH, which the Calvin cycle then uses to fix carbon dioxide into sugars over "
            "many enzymatic steps in the stroma of the chloroplast.")
    ok, why = tiling._grade("prose", wiki)
    check("P1b linked real prose still quality", ok, f"reasons={why}")


def p2_bounds():
    print("P2 — bounded output:")
    cases = {
        "giant heading line": "# " + "h" * 3_000_000,
        "no-punct 3MB prose": "lorem " * 500_000,
        "single 3MB line": "x" * 3_000_000,
        "monster list item": "- " + "y" * 500_000,
        "heading pool": ("# " + "t" * 120 + "\n\n") * 50_000,
        "short-prose pool": ("tiny.\n\n") * 400_000,
    }
    for name, text in cases.items():
        tiles = tile(text)
        biggest = max((len(t.text) for t in tiles), default=0)
        check(f"P2 tile-size invariant [{name}]", biggest <= _TILE_HARD,
              f"max tile {biggest} <= {_TILE_HARD}, {len(tiles)} tiles")
        check(f"P2 tile-count ceiling [{name}]", len(tiles) <= MAX_TILES)
    big = tile("z. " * 2_000_000)  # 6MB
    flagged = any("truncated" in r for t in big for r in t.reasons)
    check("P2 MAX_INPUT truncation is flagged", flagged, f"{len(big)} tiles")


XSS_PAGE = """# <script>alert('h1')</script>

Intro paragraph with <img src=x onerror=alert(1)> inline and a "quote breakout" attempt: "><svg/onload=alert(2)>
plus enough length to be a quality paragraph so it definitely lands in a para-node card in the report,
javascript:alert(3) links [click](javascript:alert(4)) and closing tricks below.

</pre></div><script>alert('breakout')</script>

## onmouseover="alert(5)" heading

Another long paragraph to carry the heading breadcrumb containing the event-handler payload above into
the crumb line of the report card, which is a distinct render path from the tile body text itself.
"""


def p3_xss():
    print("P3 — XSS: hostile content through the preview renderer:")
    import tile_preview  # noqa: E402
    tmp = Path(__file__).parent / "_xss_payload_page.md"
    tmp.write_text(XSS_PAGE)
    try:
        out = tile_preview.render([str(tmp)])
    finally:
        tmp.unlink(missing_ok=True)
    import re as _re
    check("P3 no live <script>", "<script>" not in out and "<script " not in out.lower().replace(
        "</style>", ""))
    # The word "onerror=" legitimately appears as ESCAPED text inside &lt;img ...&gt; — harmless.
    # The real property: no event handler inside a LIVE (unescaped) tag anywhere in the report.
    live_handler = _re.search(r"<\w+[^>]*\bon\w+\s*=", out)
    check("P3 no live event handler", live_handler is None,
          f"match: {live_handler.group(0)[:60]!r}" if live_handler else "handlers only in escaped text")
    check("P3 no raw payload tags", "<img" not in out and "<svg" not in out)
    check("P3 payloads present but escaped", "&lt;script&gt;" in out and "&lt;img" in out,
          "content preserved, defanged")
    check("P3 no <pre> breakout", "</pre></div><script>" not in out)
    check("P3 filename escaped path exists", html.escape("_xss_payload_page.md") in out)


def p4_quality_gate():
    print("P4 — quality-gate bypass attempts:")
    import base64
    blob = "![x](data:image/svg+xml;base64," + base64.b64encode(b"A" * 6000).decode() + ")"
    tiles = tile(blob)
    check("P4 base64 data-URI never quality", all(not t.quality for t in tiles))
    wall = tile("A1b2" * 2000)  # alnum-heavy unbroken token wall
    check("P4 unbroken token wall never quality", all(not t.quality for t in wall))
    # media extraction scheme allowlist: hostile image/video URLs must never survive into tile media
    hostile = ("A real paragraph of sufficient length to be a quality tile, discussing something. "
               "It has an image ![evil](javascript:alert(1)) and another ![d](data:text/html,<script>) "
               "and a fake video javascript://youtube.com/watch?v=x plus a good one "
               "![ok](https://example.com/photo.jpg) to prove extraction still works.")
    ts = tile(hostile)
    urls = [i["url"] for t in ts for i in t.images] + [v for t in ts for v in t.videos]
    check("P4 media scheme allowlist", all(u.lower().startswith(("http://", "https://")) for u in urls)
          and not any("javascript" in u.lower() or u.lower().startswith("data:") for u in urls),
          f"kept: {urls}")


def p5_purity():
    print("P5 — purity (no I/O capability in the tiler):")
    src = Path(tiling.__file__).read_text()
    banned = ["import os", "import socket", "import subprocess", "import requests",
              "import urllib", "open(", "eval(", "exec(", "__import__", "pickle"]
    hits = [b for b in banned if b in src]
    check("P5 tiling.py has no I/O/exec primitives", not hits, f"banned hits: {hits}")


def regression():
    print("Regression — saved real pages still tile losslessly after hardening:")
    pages = Path(os.environ.get("TILING_REGRESSION_PAGES", ""))
    if not os.environ.get("TILING_REGRESSION_PAGES") or not pages.exists():
        print("  [SKIP] set TILING_REGRESSION_PAGES to a folder of saved .md pages to run this")
        return
    from tiling import reconstruct
    al = lambda s: sum(c.isalnum() for c in s)  # noqa: E731
    for f in sorted(pages.glob("*.md")):
        raw = f.read_text(errors="replace")
        ts = tile(raw)
        cov = al(reconstruct(ts)) / max(1, al(raw)) * 100
        biggest = max((len(t.text) for t in ts), default=0)
        check(f"lossless {f.stem}", cov >= 99.99 and biggest <= _TILE_HARD,
              f"cov {cov:.2f}%, max tile {biggest}")


if __name__ == "__main__":
    BUDGET = _calibrate()
    print(f"host-calibrated P1 budget: {BUDGET:.1f}s")
    p1_redos()
    p1_bracket_storms()
    p2_bounds()
    p3_xss()
    p4_quality_gate()
    p5_purity()
    regression()
    print(f"\nALL SECURITY PROPERTIES HOLD ({PASS} checks passed)")
