"""
Page Partitioning — structure-aware paragraph tiler (Phase 0 standalone).

Partitions a scraped page's markdown into ORDERED tiles at the document's own seams
(headings / blank lines / list groups / tables / code fences / PDF page breaks), the way
`docs/page-partitioning.md` specifies:

- LOSSLESS: every character of input lands in exactly one tile, in order — the tiles ARE the page
  (this layer becomes the paragraph-aligned `sb_source_chunks`; reconstruction = join by seq).
- Each tile carries (page_no, para_no, seq), a heading breadcrumb (`heading_path` — the I1 contextual
  embed-key input), `para_hash` (sha256 of raw text — the I2 carry-over key), and a `quality` flag
  (chrome/junk tiles stay in the lossless layer but do NOT become searchable para nodes).
- Splitter heuristics (settled in plan v2 C2): headings attach to the following paragraph;
  consecutive list items group up to HI chars; tables/code kept whole; prose < LO merges into its
  neighbor (lossless direction); prose > HI sentence-packs into <=HI windows.

Standalone by design: stdlib only, no DB/LLM/embedding imports, so it can be reviewed and run on real
archived pages BEFORE any wiring (plan v3 Phase 0). The cleaning regexes mirror the semantics of
`generation.extract._denav` without importing it (that module pulls runtime deps); at Phase-2
integration the node-body path keeps using `generation.extract` cleaning as today.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

# Same bounds as the live segmenter (insight_worker.INSIGHT_DEFAULTS) so Phase-0 review reflects
# what production would produce.
LO = 140     # a paragraph must be at least this substantial to stand alone
HI = 1500    # cap a single tile's length; longer prose is sentence-packed

# Hostile-input bounds (this code runs on attacker-controlled page content — fail bounded, not open):
MAX_INPUT = 2_000_000   # chars; matches the ingest text cap (routers/ingest.py IngestRequest max_length)
MAX_TILES = 5_000       # hard ceiling per call — a page can't mint unbounded nodes/embeddings
_TILE_HARD = 2 * HI     # no tile may exceed this, whatever the structure claims

_SENT = re.compile(r"(?<=[.!?…])\s+")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_SETEXT = re.compile(r"^\s*(={3,}|-{3,})\s*$")   # underline style (Firecrawl markdown uses these)
_LIST_ITEM = re.compile(r"^\s{0,8}(?:[-*+•]|\d{1,3}[.)])\s+")
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$|^\s*\|?[-: ]+\|[-|: ]+\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_QUOTE = re.compile(r"^\s*>")

# --- lightweight chrome detection (mirrors _denav semantics; detection-only, text stays verbatim) ---
_MD_IMAGE = re.compile(r"!\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^)]*)\)")   # group(1) = alt text (may nest [..]) — VISIBLE content, kept
_MD_LINK = re.compile(r"\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^)]*)\)")
_BARE_URL = re.compile(r"https?://\S+")
_VIDEO_URL = re.compile(
    r"https?://(?:www\.)?(?:youtube\.com/(?:watch\?[^)\s\"']*|embed/[\w-]+)|youtu\.be/[\w-]+|"
    r"vimeo\.com/\d+|\S+\.(?:mp4|webm|m3u8|mov)(?:\?\S*)?)", re.I)
_TRACKING_IMG = re.compile(r"(?:^|[/._-])(?:pixel|1x1|spacer|beacon|blank|sprite|favicon)(?:[/._-]|$)", re.I)
_CHROME_WORDS = re.compile(
    r"\b(menu|log\s?in|sign\s?(in|up)|skip to (main )?content|cookie(s)?|privacy policy|"
    r"terms of (use|service)|subscribe|newsletter|share|reply|upvote|downvote|permalink|"
    r"show (more|full)|read more|next page|previous|copyright|all rights reserved|"
    r"advertisement|sponsored)\b", re.I)
# Consent-wall detection (OneTrust/GDPR banner). These paras read as grammatical prose ("Your
# Privacy: When you visit any website, it may store or retrieve information…") so the prose/link
# gates pass them — but they're pure UI chrome and, worse, they spuriously satisfy term-coverage
# for queries containing "store"/"privacy"/etc. Two tiers so an ARTICLE about cookie law survives:
# _CONSENT_PHRASE = verbatim banner strings that never occur in editorial prose (required);
# _CONSENT_WORDS = supporting vocabulary. Web-generic UI strings, not sector rules. Verified live:
# marks.com toddler-shoes consent paras served as results for "Mark's shoe store good?".
_CONSENT_PHRASE = re.compile(
    r"\b(when you visit any website|store or retrieve information|strictly necessary( cookies)?|"
    r"(targeting|performance|functional) cookies|leg\.?\s?interest|do not sell my|"
    r"manage (consent )?preferences|cookie (settings|list|preferences)|allow all( cookies)?|"
    r"reject all( cookies)?|clear checkbox)\b", re.I)
_CONSENT_WORDS = re.compile(
    r"\b(consent|cookie(s)?|checkbox(es)?|opt[- ]?out|privacy (policy|notice|preferences|choices)|"
    r"your privacy|browser settings|third[- ]party (vendors|cookies|partners|advertisers)|"
    r"ad(vertising)? partners)\b", re.I)
# Inline nav-crumb separators: " * ", " | ", " › " between short capitalized items ("Edition IN *
# IN * US Sign In * News * Sports News * Cricket News"). Real prose never chains 4+ of these.
_NAV_SEP = re.compile(r"\s[*|•·»›>]\s")


@dataclass
class Tile:
    seq: int = 0                 # global order within the source (0..N)
    page_no: int | None = None   # 1-based for multi-page (PDF \f breaks); None for single-page web
    para_no: int = 0             # 1-based order within the page
    kind: str = "prose"          # prose | list | table | code | quote | heading
    text: str = ""               # VERBATIM slice of the input (lossless layer)
    heading_path: tuple = ()     # breadcrumb of enclosing headings (I1 embed-key input)
    quality: bool = True         # False = chrome/junk: stays in chunks, skipped for para nodes
    reasons: list = field(default_factory=list)  # why quality=False (harness display)
    para_hash: str = ""          # sha256 of raw text — I2 carry-over identity
    images: list = field(default_factory=list)   # [{alt, url}] http(s)-only → para node image_urls
    videos: list = field(default_factory=list)   # video URLs found in this tile → metadata.videos

    @property
    def tag(self) -> str:        # positional address (I5); url prefix added by the caller
        return f"p{self.page_no or 0}.{self.para_no}"


# ---------------------------------------------------------------- block parsing (line-level, lossless)

def _blocks(page_text: str) -> list[tuple[str, str]]:
    """Split one page's text into (kind, verbatim_text) blocks at structural seams."""
    out: list[tuple[str, str]] = []
    cur: list[str] = []
    kind = ""

    def flush():
        nonlocal cur, kind
        if cur:
            out.append((kind or "prose", "\n".join(cur)))
        cur, kind = [], ""

    in_fence = False
    for line in page_text.split("\n"):
        if _FENCE.match(line):
            if in_fence:
                cur.append(line)
                in_fence = False
                flush()
            else:
                flush()
                kind, in_fence = "code", True
                cur.append(line)
            continue
        if in_fence:
            cur.append(line)
            continue
        if not line.strip():
            flush()
            continue
        if _HEADING.match(line):
            flush()
            out.append(("heading", line))
            continue
        # setext heading: a single pending prose line underlined by === or --- (Firecrawl emits these)
        if _SETEXT.match(line) and kind in ("", "prose") and len(cur) == 1 and cur[0].strip():
            out.append(("heading", cur[0] + "\n" + line))
            cur, kind = [], ""
            continue
        lk = ("list" if _LIST_ITEM.match(line) else
              "table" if _TABLE_LINE.match(line) else
              "quote" if _QUOTE.match(line) else "prose")
        if kind and lk != kind:
            # continuation lines inside a list item (indented prose) stay with the list
            if kind == "list" and lk == "prose" and line.startswith(("  ", "\t")):
                cur.append(line)
                continue
            flush()
        kind = kind or lk
        cur.append(line)
    flush()
    return out


# ---------------------------------------------------------------- sizing helpers

def _pack_sentences(text: str) -> list[str]:
    """Sentence-pack over-long prose into <=HI windows (each >=LO where possible) — same approach as
    the live insight_worker._passages long-block path. A punctuation-less "sentence" longer than the
    hard cap (hostile or degenerate input) is force-split at word boundaries so no window can exceed
    _TILE_HARD — without this, a 2MB no-punctuation blob becomes one 2MB tile (verified in Phase 0)."""
    wins: list[str] = []
    cur = ""
    for s in _SENT.split(text):
        while len(s) > _TILE_HARD:                      # force-split oversize "sentences"
            cut = s.rfind(" ", HI // 2, _TILE_HARD)
            cut = cut if cut > 0 else _TILE_HARD
            if cur:
                wins.append(cur.strip())
                cur = ""
            wins.append(s[:cut].strip())
            s = s[cut:].strip()
        if cur and len(cur) + len(s) + 1 > HI:
            wins.append(cur.strip())
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur.strip():
        if wins and len(cur) < LO and len(wins[-1]) + len(cur) + 1 <= _TILE_HARD:
            wins[-1] = wins[-1] + " " + cur.strip()   # lossless: runt tail rides with its neighbor
        else:
            wins.append(cur.strip())
    return wins or [text]


def _split_lines(text: str, cap: int) -> list[str]:
    """Split an oversized table/code block at LINE boundaries into <=cap chunks (lossless). A single
    LINE longer than cap (hostile one-line blob) is hard-sliced — no unbounded tile escapes."""
    parts, cur = [], ""
    for line in text.split("\n"):
        while len(line) > cap:                          # hard-slice pathological single lines
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(line[:cap])
            line = line[cap:]
        if cur and len(cur) + len(line) + 1 > cap:
            parts.append(cur)
            cur = line
        else:
            cur = (cur + "\n" + line) if cur else line
    if cur:
        parts.append(cur)
    return parts or [text]


def _coalesce(page_tiles: list) -> list:
    """Merge runs of THIN adjacent tiles (same kind, same heading breadcrumb) up to HI — a stop-list or
    link-row page otherwise shatters into hundreds of sub-LO tiles (seen on real transit/catalog pages)."""
    out: list = []
    for t in page_tiles:
        prev = out[-1] if out else None
        if (prev is not None and prev.kind == t.kind and prev.heading_path == t.heading_path
                and (len(prev.text) < LO or len(t.text) < LO)
                and len(prev.text) + len(t.text) + 2 <= HI):
            prev.text = prev.text + "\n\n" + t.text    # grading deferred to the final per-tile pass
        else:
            out.append(t)
    return out


def _split_list(text: str) -> list[str]:
    """Group consecutive list items up to HI chars; split only at item boundaries."""
    items, cur = [], []
    for line in text.split("\n"):
        if _LIST_ITEM.match(line) and cur:
            items.append("\n".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        items.append("\n".join(cur))
    groups, buf = [], ""
    for it in items:
        if buf and len(buf) + len(it) + 1 > HI:
            groups.append(buf)
            buf = it
        else:
            buf = (buf + "\n" + it).strip("\n")
    if buf:
        groups.append(buf)
    return groups or [text]


# ---------------------------------------------------------------- quality gate (detection only)

def _sig(text: str) -> str:
    """Normalized content signature for within-document dedup: images/link-syntax/URLs stripped,
    lowercased alnum only. Catches page blocks the site renders repeatedly (author bios, bylines,
    PDF running headers) that differ only by link chrome — verified on a real Forbes page where the
    same author bio appeared 6x and would have become 6 'quality' para nodes. Image ALT text is KEPT —
    it's visible content, and two different card-table rows must not collapse into one signature."""
    s = _MD_IMAGE.sub(lambda m: (m.group(1) or "") + " ", text)
    s = _MD_LINK.sub(lambda m: (m.group(1) or "") + " ", s)
    s = _BARE_URL.sub(" ", s)
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _media(text: str) -> tuple[list, list]:
    """Extract a tile's images/videos for the para node's existing media columns (image_urls,
    metadata.videos). SECURITY: http(s) scheme allowlist only — a scraped page's `![x](javascript:…)`
    or data: URI must never reach an <img src>/<a href>. Tracking pixels/sprites filtered; capped."""
    if _hostile(text):          # same pre-parse shield as _grade: _media runs on EVERY tile
        return [], []           # (junk figure tiles donate media), so it needs its own gate
    images: list = []
    for m in _MD_IMAGE.finditer(text):
        alt, url = (m.group(1) or "").strip(), (m.group(2) or "").split(" ")[0].strip()
        if url.startswith("//"):
            url = "https:" + url
        if (url.lower().startswith(("http://", "https://")) and not _TRACKING_IMG.search(url)
                and len(url) < 1000 and len(images) < 6):
            images.append({"alt": alt[:200], "url": url})
    videos = []
    for m in _VIDEO_URL.finditer(text):
        u = m.group(0).rstrip(").,\"'")
        if len(u) < 1000 and u not in videos and len(videos) < 4:
            videos.append(u)
    return images, videos


def _bracket_cost(text: str, limit: int = 0) -> int:
    """Total characters the md link/image regexes would scan on this tile: for each '[', the
    distance to the next ']' (or end of tile). Well-formed markdown keeps this ~= total label
    chars (<= tile length); unclosed/nested bracket walls explode it quadratically — this is the
    DoS shield the regexes themselves can't provide. `limit` short-circuits as soon as the cost
    is provably hostile (a storm tile's FIRST few brackets already exceed it), so the shield
    itself stays O(brackets-in-real-prose), not O(n) per storm tile (measured: the full walk was
    ~2x the whole pipeline's linear cost on a slow prod CPU)."""
    cost, close, i = 0, -1, text.find("[")
    while i != -1:
        if close < i:
            c = text.find("]", i)
            close = c if c != -1 else len(text)
        cost += close - i
        if limit and cost > limit:
            return cost
        i = text.find("[", i + 1)
    return cost


def _hostile(text: str) -> bool:
    """Pre-parse shield: True when a tile must be junked BEFORE any markdown regex touches it.
    (a) PURE blobs — long unbroken runs (base64 walls) covering most of the tile. (b) Bracket
    storms — adversarially verified: space-broken '['-walls evade the run gate (runs < 200 chars)
    yet cost the link regex O(n^2); 46s of CPU on one 2MB page. A real tile's bracket cost is
    bounded by its label text (<= _TILE_HARD); 10x that margin, attacks measure in the millions."""
    runs = re.findall(r"\S{200,}", text)
    if runs and sum(len(r) for r in runs) > 0.8 * len(text):
        return True
    return _bracket_cost(text, limit=10 * _TILE_HARD) > 10 * _TILE_HARD


def _grade(kind: str, text: str) -> tuple[bool, list[str]]:
    """Chrome/junk detector. NEVER mutates text — flags tiles that shouldn't become para nodes."""
    reasons: list[str] = []
    if kind == "heading":
        return False, ["heading-only"]
    # ReDoS shield: junk hostile tiles (pure blobs / bracket storms) before any markdown parsing.
    if _hostile(text):
        return False, ["data blob / unbroken token"]
    # Repeated-boilerplate gate: a tile that's the SAME sentence rendered many times (viarail's
    # 'Conditions may apply, see below.' ×21, 'from * from * …' form fields) is chrome, not content —
    # it passes the prose/chrome-ratio gates but must never become a para node. Real prose is
    # ~all-unique sentences; flag when the unique fraction collapses. Sector-agnostic (structure only).
    _segs = [re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
             for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    _segs = [s for s in _segs if len(s) >= 8]
    if len(_segs) >= 4 and len(set(_segs)) / len(_segs) < 0.5:
        return False, ["repeated boilerplate"]
    # ORDER MATTERS (verified on a real Forbes card table): parse markdown on the ORIGINAL text first
    # (pre-stripping long URLs with spaces let the image regex swallow whole table cells), keep image
    # ALT text (the card NAME lives there — alt is visible/accessible content), and only strip residual
    # long unbroken tokens (base64, thumbor URLs, DOIs) at the END, from the visible text.
    alt_alnum = sum(sum(c.isalnum() for c in (m.group(1) or "")) for m in _MD_IMAGE.finditer(text))
    stripped = _MD_IMAGE.sub(lambda m: (m.group(1) or "") + " ", text)
    link_labels = _MD_LINK.findall(stripped)
    # VISIBLE text = what a reader sees: link LABELS are real words (content), only the URL/title is
    # chrome. Grading measures readable text, NOT raw markdown length — a heavily-linked but prose-rich
    # paragraph (every Wikipedia paragraph links its key nouns) must NOT read as a "link farm".
    clean = _BARE_URL.sub(" ", _MD_LINK.sub(lambda m: (m.group(1) or "") + " ", stripped))
    clean = re.sub(r"\S{120,}", " ", clean)                    # residual unbroken junk tokens
    alnum = sum(c.isalnum() for c in clean)                    # visible reading text
    # The three chrome gates below measure the VISIBLE text (`clean`) — never raw markdown. On raw
    # text, repeated URL words (en.wikipedia.org/wiki/… in every linked noun) collapse the distinct-
    # word fraction of genuine prose; verified on the wikipedia-photosynthesis snapshot (27 real
    # paras junked on raw, 0 on clean).
    # Word-repetition gate: the sentence-level gate above needs sentence boundaries, which consent
    # forms don't have ("Consent Leg.Interest checkbox label label checkbox label label…" is ONE
    # "sentence"). Same principle one level down: visible prose of 20+ words is mostly distinct
    # words; a form-control dump collapses. Sector-agnostic (structure only). Verified live on
    # marks.com consent paras that served as search results.
    _words = re.findall(r"[a-z0-9]+", clean.lower())
    if len(_words) >= 20 and len(set(_words)) / len(_words) < 0.35:
        return False, ["repeated tokens"]
    # Consent-wall gate: at least one verbatim BANNER phrase plus supporting consent vocabulary →
    # cookie/GDPR banner prose, never a para node. The phrase requirement keeps editorial prose
    # about cookie/privacy law safe (it argues about consent; it doesn't render the banner).
    if _CONSENT_PHRASE.search(clean):
        _cw = {m.group(0).lower() for m in _CONSENT_WORDS.finditer(clean)}
        if len(_cw) >= 2:
            return False, ["consent wall"]
    # Nav-crumb gate: 4+ inline separators chaining short items with ~no sentence structure is a
    # breadcrumb/menu render ("Edition IN * IN * US Sign In * News * Sports News * …"), even when
    # a headline rides at the end. Three guards keep real content safe: tiles with markdown TABLE
    # rows are exempt (pipes are cell borders — verified on the transitrun-ottawa-88 schedule);
    # median item ≤ 3 words spares inline emphasis; and the items must READ like nav labels —
    # mostly Title Case ("Sports News", "Sign In") — which spares flattened CONTENT lists, whose
    # multi-word items are sentence case ("Oozing or pus from the wound" in a symptom list —
    # verified false-positive on the prod purge dry run). Typography structure, sector-agnostic.
    if not any(_TABLE_LINE.match(ln) for ln in text.splitlines()):
        _seps = _NAV_SEP.findall(clean)
        if len(_seps) >= 4:
            _items = [i.strip() for i in _NAV_SEP.split(clean) if i.strip()]
            _lens = sorted(len(i.split()) for i in _items)
            _multi = [i for i in _items if len(i.split()) >= 2]
            _tc = [i for i in _multi
                   if all(w[:1].isupper() or len(w) < 4 or not w[:1].isalpha() for w in i.split())]
            if (_lens and _lens[len(_lens) // 2] <= 3 and clean.count(".") <= 2
                    and (not _multi or len(_tc) >= 0.6 * len(_multi))):
                return False, ["nav crumb"]
    # A tile that CONTAINS long unbroken runs and has ~no visible text left is a data blob (base64
    # inline SVGs etc.). Bibliography entries / tables with one long URL inside real content survive —
    # an earlier any-long-token=junk rule wrongly killed 29 PMC reference entries.
    if re.search(r"\S{200,}", text) and alnum < 80:
        return False, ["data blob / unbroken token"]
    # Glue = connective PROSE between links/images. Image ALT is item METADATA (it names the picture),
    # not prose — it counts on the label side. Verified on a real Zappos catalog: product-card tiles
    # (alt = product name + boilerplate "Add to favorites") read as glue-rich without this and 100
    # catalog records became para nodes; with it, catalogs correctly stay Extract-mode territory.
    glue = _MD_LINK.sub(" ", _MD_IMAGE.sub(" ", text))        # links AND images removed whole
    glue = re.sub(r"\S{120,}", " ", _BARE_URL.sub(" ", glue))
    glue_alnum = sum(c.isalnum() for c in glue)
    label_alnum = alt_alnum + sum(sum(c.isalnum() for c in (lbl or "")) for lbl, _ in link_labels)

    if alnum < 40:
        reasons.append(f"thin ({alnum} alnum chars)")
    if len(clean.strip()) and alnum / max(1, len(re.sub(r"\s+", "", clean))) < 0.45:
        reasons.append("low alnum ratio")
    # Link farm / link-record = link LABELS + image ALTs dominate the visible text AND there's little
    # connective prose. Verified discriminator (measured on real pages): a Wikipedia prose paragraph
    # links its key nouns but labels are ~35% of visible text with substantial glue (real sentences
    # between links) → stays quality; a catalog product card IS its link/image (label+alt ratio
    # 0.6–1.0, glue = repeated "Add to favorites" boilerplate) → junk. Image-only cards have ZERO
    # links, so the trigger must include alts. Sentence-count is NOT used — catalog price fields
    # ("$35.00.") fake it and real prose sometimes lacks it.
    if ((link_labels or alt_alnum) and label_alnum > 0.55 * max(1, alnum)
            and glue_alnum < 120):
        reasons.append("link farm")
    if link_labels and sum(1 for lbl, _ in link_labels if len(lbl.strip()) <= 3) >= 5 and glue_alnum < 60:
        reasons.append("nav-link cluster")
    hits = len(_CHROME_WORDS.findall(clean))
    if hits >= 3 and hits * 12 > max(1, alnum // 10):
        reasons.append(f"chrome words x{hits}")
    return (not reasons), reasons


# ---------------------------------------------------------------- the tiler

def tile(markdown: str, title: str = "") -> list[Tile]:
    """Partition a page's markdown into ordered, lossless tiles. See module docstring."""
    text = (markdown or "").replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return []
    truncated = len(text) > MAX_INPUT
    if truncated:                        # fail BOUNDED on hostile/degenerate input, never unbounded
        text = text[:MAX_INPUT]
    pages = text.split("\f")
    multi = len(pages) > 1
    tiles: list[Tile] = []
    seq = 0
    hstack: dict[int, str] = {}          # heading level -> text (breadcrumb survives page breaks)
    seen: dict[str, str] = {}            # content signature -> first tag (within-document dedup)

    for pidx, page in enumerate(pages):
        page_no = (pidx + 1) if multi else None
        page_tiles: list[Tile] = []
        pending: list[str] = []          # heading lines + short prose waiting to attach forward
        pending_len = 0                  # running total — recomputing sum() per append was a verified
                                         # 6s DoS on a 300k blank-line-storm page (quadratic per window)

        def emit(kind: str, body: str, path: tuple):
            nonlocal pending, pending_len
            raw = ("\n\n".join(pending + [body])).strip("\n") if pending else body
            pending, pending_len = [], 0
            # UNIVERSAL bound: whatever path produced it (incl. hostile single-line headings riding
            # in via `pending`), no tile ever exceeds _TILE_HARD. Splitting here makes every earlier
            # split an optimization, not a safety requirement. Grading is DEFERRED to one pass per
            # FINAL tile (after coalescing) — per-emit grading was an adversarially verified DoS
            # (16s on a 150k-item list-shatter page from ~300k redundant grade passes).
            for part in (_split_lines(raw, _TILE_HARD) if len(raw) > _TILE_HARD else [raw]):
                page_tiles.append(Tile(kind=kind, text=part, heading_path=path))

        for kind, body in _blocks(page):
            if kind == "heading":
                m = _HEADING.match(body)
                if m:
                    lvl, htxt = len(m.group(1)), m.group(2).strip()
                else:                     # setext: "Title\n====" (lvl 1) or "Title\n----" (lvl 2)
                    first, under = body.split("\n", 1)
                    lvl, htxt = (1 if under.lstrip().startswith("=") else 2), first.strip()
                for deeper in [k for k in hstack if k >= lvl]:
                    hstack.pop(deeper)
                hstack[lvl] = htxt
                pending.append(body)     # heading text rides with the next content tile (lossless)
                pending_len += len(body)
                if pending_len > HI:     # cap the ride: hostile heading runs can't pool
                    emit(kind="prose", body="", path=tuple(hstack[k] for k in sorted(hstack)))
                continue
            path = tuple(hstack[k] for k in sorted(hstack))
            if kind == "prose":
                if len(body) < LO:
                    pending.append(body)  # short prose merges forward
                    pending_len += len(body)
                    if pending_len > HI:
                        emit(kind="prose", body="", path=path)
                    continue
                if len(body) > HI:
                    for w in _pack_sentences(body):
                        emit("prose", w, path)
                    continue
                emit("prose", body, path)
            elif kind == "list":
                for g in (_split_list(body) if len(body) > HI else [body]):
                    if len(g) > _TILE_HARD:             # single monster list item: bound it
                        for part in _split_lines(g, _TILE_HARD):
                            emit("list", part, path)
                    else:
                        emit("list", g, path)
            else:                         # table / code / quote — keep whole up to a relaxed 2*HI cap,
                for part in (_split_lines(body, 2 * HI) if len(body) > 2 * HI else [body]):
                    emit(kind, part, path)   # then split at line/row boundaries (seen: 14.7k-char table)

        if pending:                       # trailing shorts/headings: merge back, else own tile
            tail = "\n\n".join(pending).strip("\n")
            if page_tiles and len(page_tiles[-1].text) + len(tail) + 2 <= _TILE_HARD:
                page_tiles[-1].text = page_tiles[-1].text + "\n\n" + tail
            else:
                kind_tail = "heading" if (_HEADING.match(pending[0]) or
                                          "\n" in pending[0] and _SETEXT.match(
                                              pending[0].split("\n")[-1])) else "prose"
                page_tiles.append(Tile(kind=kind_tail if kind_tail == "heading" else "prose",
                                       text=tail,
                                       heading_path=tuple(hstack[k] for k in sorted(hstack))))

        page_tiles = _coalesce(page_tiles)
        for i, t in enumerate(page_tiles):
            t.page_no, t.para_no, t.seq = page_no, i + 1, seq
            t.para_hash = hashlib.sha256(t.text.encode("utf-8")).hexdigest()
            t.quality, t.reasons = _grade(t.kind, t.text)   # graded exactly ONCE, on the final tile
            t.images, t.videos = _media(t.text)
            if t.quality:
                # Within-document dedup: sites render the same block many times (author bios,
                # bylines, PDF running headers). First occurrence serves; repeats stay in the
                # lossless layer but never become para nodes. Full signature catches exact repeats;
                # the tail signature catches near-repeats differing only by leading link chrome.
                sig = _sig(t.text)
                keys = [sig] if len(sig) < 150 else [sig, "tail:" + sig[-200:]]
                keys = [hashlib.sha256(k.encode()).hexdigest() for k in keys if k]  # bound `seen` memory
                dup_of = next((seen[k] for k in keys if k in seen), None)
                if dup_of:
                    t.quality = False
                    t.reasons.append(f"duplicate of {dup_of}")
                else:
                    for k in keys:
                        seen[k] = t.tag
            seq += 1
        tiles.extend(page_tiles)
        if len(tiles) >= MAX_TILES:      # hard ceiling: a page can't mint unbounded nodes
            tiles = tiles[:MAX_TILES]
            tiles[-1].reasons.append("input truncated at MAX_TILES")
            break
    if truncated and tiles:
        tiles[-1].reasons.append("input truncated at MAX_INPUT")
    _adopt_media(tiles)
    return tiles


def _adopt_media(tiles: list[Tile]) -> None:
    """MEDIA ADOPTION: a figure usually sits as its own image-only JUNK tile ("![Fig 2: ...](url)").
    Its media is donated to the nearest QUALITY tile within ±2 seq on the same page (the caption or
    adjacent paragraph), so the image surfaces attached to the paragraph that discusses it. The junk
    tile keeps its own copy too (lossless layer unchanged)."""
    for i, t in enumerate(tiles):
        if t.quality or not (t.images or t.videos):
            continue
        home = None
        for j in list(range(i + 1, min(i + 3, len(tiles)))) + list(range(i - 1, max(i - 3, -1), -1)):
            if tiles[j].quality and tiles[j].page_no == t.page_no:
                home = tiles[j]
                break
        if home is None:
            continue
        for img in t.images:
            if img not in home.images and len(home.images) < 6:
                home.images.append(img)
        for v in t.videos:
            if v not in home.videos and len(home.videos) < 4:
                home.videos.append(v)


def reconstruct(tiles: list[Tile]) -> str:
    """The lossless-ness contract: joining tiles in seq order re-yields the page (modulo blank-line
    normalization). Used by the Phase-0 harness to prove coverage."""
    return "\n\n".join(t.text for t in sorted(tiles, key=lambda t: t.seq))
