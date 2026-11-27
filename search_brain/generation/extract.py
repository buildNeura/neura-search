"""
Phase 4 ingestion — extraction v2: turn raw source text into self-contained, DETAILED Q&A
knowledge nodes for the company brain. Design: docs/search-brain-extraction-v2-design.md.

Pipeline per page:
  [A] page-summary call (1×)         → PAGE CONTEXT, so chunks aren't extracted myopically
  [B] per-chunk extraction (parallel) → focused + deep Q&A, grounded, with evidence + paragraph refs
  [C] gleaning loop (≤ glean_rounds)  → re-ask "what substantial insight did you miss?" for coverage
  [D] in-run dedup (normalized question) → collapse near-duplicates from overlap/gleaning

Granularity (decided, §3.1): FOCUSED + DEEP — one question → one answer that answers THAT question
thoroughly (not a topic dump); whole-page coverage comes from MANY focused nodes, not mega-answers.

Each node is already complete (question, answer, label, hover, topic, entities, variants) PLUS
provenance (evidence quote = the data extracted, paragraph_refs, page_number), so the caller can
persist it directly. Chunks run concurrently (bounded by _get_sem) so a page resolves in roughly
(1 + glean_rounds) call-latencies, not N× sequential.

Signature is unchanged — extract_qa(text, title, plan) -> (nodes, truncated, usage) — so all callers
(auto-crawler, manual 🌱 grow, file/text ingest, artifact ingest, ingest graph) upgrade as-is.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any

from loguru import logger

from clients.llm_provider import generate_json

# --- scraped-media noise scrubbing (sector-agnostic, pure formatting) -----------------------
# Scraped markdown carries junk a model will copy verbatim into answers: markdown images,
# base64/data URIs, and scraper placeholders like `<Base64-Image-Removed>`. We strip these from
# the INPUT (so the model never sees them) and re-scrub generated answers as a backstop.
# Alt/label may contain ONE nested [..] ("![Guide [2026]](url)") — a flat [^\]]* stops at the inner
# ']' and the whole tag survives cleanup as '![…](' chrome (verified live 2026-07-20). The alternation
# is prefix-disjoint (first branch excludes '['), so no backtracking blowup.
_IMG_MD = re.compile(r"!\[(?:[^\[\]]|\[[^\]]*\])*\]\([^)]*\)")
_MEDIA_PLACEHOLDER = re.compile(r"<\s*[A-Za-z0-9 _-]*-Removed\s*>", re.I)   # e.g. <Base64-Image-Removed>
_DATA_URI = re.compile(r"data:[a-z]+/[^\s)\"'>]+", re.I)
_BR = re.compile(r"<\s*br\s*/?\s*>", re.I)
_TABLE_RULE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-*\s*\|?\s*$")   # |---|:--:|


def _strip_media(text: str) -> str:
    """Remove markdown images, data/base64 URIs, '<…-Removed>' scraper placeholders, and <br>."""
    t = _IMG_MD.sub(" ", text or "")
    t = _MEDIA_PLACEHOLDER.sub(" ", t)
    t = _DATA_URI.sub(" ", t)
    t = _BR.sub(" ", t)
    return t


def _clean_answer(a: str) -> str:
    """Tidy a generated answer: drop media noise, flatten markdown table rows to ' · '-separated
    text, and drop table rule rows. Pure formatting — no sector/content rules."""
    a = _strip_media(a or "")
    out = []
    for ln in a.splitlines():
        if _TABLE_RULE.match(ln):
            continue
        if ln.count("|") >= 2:
            ln = " · ".join(c.strip() for c in ln.strip().strip("|").split("|") if c.strip())
        out.append(ln)
    return re.sub(r"[ \t]{2,}", " ", "\n".join(out)).strip()


# --- UI-chrome stripping (sector-agnostic) ------------------------------------------------------
# Discussion/forum + generic site furniture bleeds into RAW nodes (which keep VERBATIM page prose) and
# into embed keys: nav bars ("new | past | comments | ask | show | jobs"), vote/permalink buttons
# ("[](…/vote?…)"), comment-meta crumbs ("parent | context | favorite") and "show more/full" expanders.
# It's chrome, not content. We match the control VOCABULARY as RUNS of 3+ consecutive control tokens —
# genuine prose never chains three of these — so real sentences are left fully intact.
_CHROME_WORD = (r"new|past|comments?|ask|show|jobs?|submit|log\s?in|log\s?out|logout|sign\s?in|sign\s?up|"
                r"register|parent|context|favorite|favorited|reply|replies|prev|previous|next|share|"
                r"saved?|report|flag|permalink|hide|unhide|collapse|edit|delete|up\s?vote|down\s?vote|"
                r"vote|points?|karma|threads?|discuss|home|menu|subscribe|follow|following|settings|"
                r"help|about|contact|search|more|source|via|posted|"
                # social-share/App bars render as runs of PLATFORM names ("Instagram WhatsApp
                # Telegram WhatsApp Instagram Telegram", "Facebook Twitter Pinterest LinkedIn
                # Tumblr Email") — platform names are web chrome vocabulary, not sector terms.
                r"instagram|whatsapp|telegram|facebook|twitter|pinterest|linkedin|tumblr|youtube|"
                r"tiktok|snapchat|email")
_CHROME_RUN = re.compile(rf"(?i)(?:\b(?:{_CHROME_WORD})\b[\s\\|/•·:>»\-]*){{3,}}")
# High-precision NAV/CONSENT phrases stripped whole, independent of runs: storefront/site chrome
# ("Skip to Secondary Navigation", "Trending Searches") and cookie-banner strings that read as
# grammatical prose and so evade the run gate. Verbatim UI strings — web-generic, never sector
# vocabulary. Verified live: marks.com category-page bodies began "Skip to Secondary Navigation
# Trending Searches …" and their nav text spuriously satisfied term coverage for shoe queries.
_NAV_PHRASE = re.compile(
    r"(?i)(?:\b|(?<=\d))(skip to (?:main |secondary )?(?:content|navigation)|trending searches|"
    r"back to (?:top|main menu)|your (?:preferred|nearest) store|click to change store|"
    r"view (?:shopping )?(?:cart|bag)|add to (?:cart|bag|wish\s?list|favou?rites)|"
    r"free (?:shipping|delivery) (?:on|over|when)[^.!?\n]{0,40}|"
    r"when you visit any website[^.!?\n]{0,120}|store or retrieve information[^.!?\n]{0,80}|"
    r"strictly necessary(?: cookies)?|(?:targeting|performance|functional) cookies|"
    r"manage (?:consent )?preferences|cookie (?:settings|list|preferences)|"
    r"(?:allow|reject|accept) all(?: cookies)?|confirm my choices|do not sell my[^.!?\n]{0,40}|"
    r"leg\.?\s?interest|checkbox label(?: label)*|clear checkbox|set as preferred source|"
    r"close menu|(?<=\d)no comments?|no comments?|\d+ mins? read|last updated:?|"
    r"share (?:this )?(?:article|story|post)|by [\w.\- ]{1,25} staff|"
    r"follow us(?: on)?)\b")
# Social share-bars render as 2+ consecutive PLATFORM names ("Facebook Twitter", "Instagram
# WhatsApp Telegram") — prose separates them with commas/conjunctions, which break the run.
_SOCIAL_RUN2 = re.compile(
    r"(?i)(?:\b(?:instagram|whatsapp|telegram|facebook|twitter|pinterest|linkedin|tumblr|youtube|"
    r"tiktok|snapchat)\b[\s\\|/•·:>»()\"'\-]*){2,}")
# Nav-menu run: ≥10 CONSECUTIVE capitalized/acronym tokens with no sentence punctuation between
# them ("World Stock Crypto Tech Entertainment Sports Soccer Cricket NBA Tennis NFL MLB Golf …")
# is a site menu rendered flat — real prose breaks such runs with commas/periods/lowercase words.
# Typography-structural, sector-agnostic (never a topic list). Two structural constraints keep it
# off REAL content (verified live 2026-07-19: it deleted "Argentina 0 … World Cup 3rd Place Match
# Saturday" — a scoreline + headings — leaving "Spain 1, ," in the node, and the featured answer
# then fabricated the final's result from the orphaned text):
#   (a) the run may not cross a NEWLINE ([^\S\n], not \s) — a flattened menu arrives on ONE line,
#       while adjacent short lines (headings / result lines / table rows) are separate content;
#   (b) digit-LED tokens BREAK the run instead of extending it — digits are data (scores, dates,
#       prices, "3rd Place"), never menu vocabulary, so "Spain 1, Argentina 0" survives even in
#       text that was already whitespace-flattened before reaching this gate.
_CAP_RUN = re.compile(r"(?:[A-Z(/&][\w()/&'-]*[^\S\n]+){10,}[A-Z(/&][\w()/&'-]*")
_SHOW_MORE = re.compile(r"(?i)\bshow\s+(?:full(?:\s+\w+)?|more|all|\d+\s+\w+|replies?|comments?|thread)\b"
                        r"|\b(?:read|load|view|see)\s+more\b")
_LINK_MD = re.compile(r"!?\[((?:[^\[\]]|\[[^\]]*\])*)\]\([^)]*\)")   # [label](url)->label ; []( … )->'' ; label may nest [..]
_BARE_URL2 = re.compile(r"https?://\S+|www\.\S+")


def _denav(s: str, *, keep_urls: bool = False) -> str:
    """Strip UI chrome from a RAW node's body/key: markdown-link syntax (keep the visible label, drop
    empty vote/permalink buttons), bare URLs, 'show more/full' expanders, and runs of 3+ consecutive
    nav/forum control words. Sector-agnostic — matches the control vocabulary, not any site.

    keep_urls=True for STORED PROSE. Deleting bare URLs is right for the retrieval key, where a link
    is chrome that pollutes the embedding — and wrong for the body, where on a technical page the URL
    IS the content. Reported live against a web-search control: an install command stored as
    `curl -L " tar xz mcp-publisher` and a registry table as `NPM: only PyPI: only`, because the URLs
    were cut and the surrounding syntax left behind. For an agent-facing product that is the whole
    difference between a result it can execute and one it must re-fetch.
    """
    if keep_urls:
        # Markdown links keep their TARGET, not just their label. Guarding only the bare-URL
        # stripper was not enough and measurably changed nothing: scraped pages express links as
        # [text](url), and collapsing that to "text" is where a technical body loses the thing
        # that makes it usable — "[NPM](https://npmjs.com) only" became "NPM: only". Images stay
        # collapsed to their alt text; a src is not prose. Empty labels render as the bare target
        # so a permalink button does not leave "()" behind.
        def _keep(m):
            label = (m.group(1) or "").strip()
            target = (m.group(0).rsplit("(", 1)[-1].rstrip(")") or "").strip()
            if m.group(0).startswith("!"):
                return label + " "
            if not target or not target.lower().startswith(("http", "www.")):
                return label + " "
            return (f"{label} ({target}) " if label else f"{target} ")
        s = _LINK_MD.sub(_keep, s or "")
    else:
        s = _LINK_MD.sub(lambda m: (m.group(1) or "") + " ", s or "")
        s = _BARE_URL2.sub(" ", s)
    s = _SHOW_MORE.sub(" ", s)
    s = _NAV_PHRASE.sub(" ", s)
    s = _CHROME_RUN.sub(" ", s)
    s = _SOCIAL_RUN2.sub(" ", s)
    s = _CAP_RUN.sub(" ", s)
    return re.sub(r"\s*[\\|•·»]\s*", " ", s)


# Chunks of a page are extracted CONCURRENTLY (not sequentially). Bounded so a multi-source crawl
# run (sources already harvested in parallel) can't fan out into a rate-limit storm.
_MAX_CONCURRENCY = 8
_sem: asyncio.Semaphore | None = None


def _get_sem() -> asyncio.Semaphore:
    global _sem
    if _sem is None:                       # lazy: bind to the running loop, not import time
        _sem = asyncio.Semaphore(_MAX_CONCURRENCY)
    return _sem


# --- RAW (no-LLM) extraction --------------------------------------------------------------------
# Store the cleaned page text DIRECTLY as one node — no extraction LLM. Same (nodes, truncated, usage)
# shape as extract_qa() so every caller (crawler, 🌱 grow, ingest) swaps in with no other changes.
# This is the cheap write path: the page IS the node (embedding-only); intelligence is applied at READ
# time (query understanding + extractive answer + paid reasoning). See docs/search-brain-*-blueprint.md.
_LABEL_STOP = {"the", "a", "an", "how", "why", "what", "is", "do", "does", "of", "to", "in",
               "for", "and", "your", "you", "with", "on"}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _raw_label(title: str, fallback: str = "Result") -> str:
    """A 1-2 word node name from the page title, dropping leading stop-words ('How', 'The'…)."""
    words = [w for w in re.split(r"[\s/|:–—-]+", (title or "").strip()) if w]
    while words and words[0].lower() in _LABEL_STOP:
        words.pop(0)
    return " ".join(words[:2])[:40] or fallback


# Capitalized 1–3-word runs ≈ proper nouns (named entities). Crude but FREE + sector-agnostic —
# enough to give raw nodes a shared-entity edge boost (build_edges folds case/plurals) and a topic tag.
_CAP_PHRASE = re.compile(r"\b([A-Z][a-zA-Z0-9&]+(?:\s+[A-Z][a-zA-Z0-9&]+){0,2})\b")
_ENT_STOP = _LABEL_STOP | {"this", "that", "these", "those", "it", "we", "they", "i", "but", "or",
                           "if", "so", "then", "here", "there", "monday", "tuesday", "wednesday",
                           "thursday", "friday", "saturday", "sunday", "january", "february", "march",
                           "april", "may", "june", "july", "august", "september", "october",
                           "november", "december"}


def _strip_lead_stop(phrase: str) -> str:
    """Drop leading stop-words from a candidate entity ('The FASB' → 'FASB')."""
    words = phrase.split()
    while words and words[0].lower() in _ENT_STOP:
        words.pop(0)
    return " ".join(words)


def raw_keywords(text: str, title: str = "", *, max_entities: int = 6) -> tuple[list[str], str]:
    """NO-LLM entities + topic tag from cleaned text. Entities = the most salient capitalized phrases
    (proper-noun-ish), scanned PER SENTENCE so they never span a boundary; single-word candidates are
    kept only if they recur or are acronyms (drops sentence-initial noise). Multi-word + title hits are
    weighted. Topic = the top phrase. Sector-agnostic — no hardcoded domain terms; just enough structure
    for the shared-entity edge boost + a per-node topic tag."""
    import collections
    blob = ((title or "") + ". " + (text or ""))[:8000]
    counts: "collections.Counter" = collections.Counter()
    for sent in re.split(r"[.!?\n]+", blob):
        for c in _CAP_PHRASE.findall(sent):
            c = _strip_lead_stop(re.sub(r"\s+", " ", c).strip())
            if len(c) < 3 or c.lower() in _ENT_STOP:
                continue
            counts[c] += 1
    scored: dict[str, float] = {}
    for c, n in counts.items():
        multi = " " in c
        if not multi and n < 2 and not c.isupper():
            continue                                   # likely sentence-initial noise → drop
        w = float(n) * (2.0 if multi else 1.0)
        if title and c.lower() in title.lower():
            w += 2.0
        scored[c] = w
    ents = [c for c, _ in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:max_entities]]
    return ents, (ents[0] if ents else _raw_label(title, fallback=""))


def _readable_prose(text: str, limit: int) -> str:
    """Cleaned prose for STORAGE: strip media/markdown/table noise + UI chrome (nav bars, vote buttons,
    'show more' expanders), collapse whitespace, cap length."""
    t = _clean_answer(_strip_media(text or ""))
    t = _denav(t, keep_urls=True)   # body: a URL may be the answer
    return re.sub(r"\s+", " ", t).strip()[: max(0, limit)]


# Site separators in page titles — everything after the FIRST one is usually the site name / tagline
# ("Assistant Manager: Role… | Randstad USA" → "Assistant Manager: Role…"), which we drop for the label.
_TITLE_SEPS = (" | ", " – ", " — ", " - ", " :: ", " • ", " · ", ": ", " : ")

# A "title" that is really a bare URL (some engines return no <title>, so the link IS the title) is NOT a
# clean name. A bare DOMAIN as a label is fine ("imhere.com"), but the full long-tail path is not
# ("imhere.com/get-now/location") — so we collapse any URL-ish title/label to just its registrable host.
_URL_TITLE = re.compile(r"^\s*(?:https?://|www\.)\S+\s*$", re.I)   # STRICT (needs scheme/www): drop-gate
# BROAD: a bare domain FOLLOWED by a path/query/port — the "long tail" to shorten (won't match a plain
# product name like "Node.js", which has no path).
_URL_LONGTAIL = re.compile(r"^\s*(?:https?://|www\.)?[\w-]+(?:\.[\w-]+)+[:/?#]\S+\s*$", re.I)


def _looks_like_url(s: str) -> bool:
    return bool(_URL_TITLE.match(s or ""))


def _bare_domain(s: str) -> str:
    """Registrable host from a URL/label, www- and path-stripped: 'https://www.imhere.com/get-now' →
    'imhere.com'. Sector-agnostic."""
    s = re.sub(r"^\s*(?:https?://)?(?:www\.)?", "", (s or "").strip(), flags=re.I)
    return re.split(r"[/?#:\s]", s, maxsplit=1)[0].strip().lower()


def _shorten_url_label(label: str) -> str:
    """Never show a long-tail URL as a node name: collapse any url-ish label to its bare domain; leave a
    plain domain ('imhere.com') and ordinary titles untouched."""
    label = (label or "").strip()
    if _looks_like_url(label) or _URL_LONGTAIL.match(label):
        return _bare_domain(label) or label
    return label


# The label column is varchar(120); 110 leaves headroom and clears essentially every real page
# title. The old cap was 46, which mangled ordinary headlines — "7 Sweetest Mango Varieties for
# Your Home Garden" (47 chars) shipped as "…for Your Home Garde…", throwing away ONE character to
# add an ellipsis. Labels are stored, so every such cut was permanent.
_LABEL_LIMIT = 110


def _title_label(title: str, fallback: str = "Result", limit: int = _LABEL_LIMIT) -> str:
    """A meaningful, human-readable node name from the page title: the first segment before a site
    separator, cleaned + capped. Far better than a 2-word truncation ('Working as' → 'Working as an
    assistant manager'). Falls back to the 2-word tag for empty/odd titles."""
    t = re.sub(r"\s+", " ", (title or "").strip())
    cut = len(t)
    for sep in _TITLE_SEPS:
        i = t.find(sep)
        if 6 <= i < cut:                       # keep a meaningful chunk, not a 2-char prefix
            cut = i
    t = t[:cut].strip(" -–—:|•·–—")
    if len(t) < 3:
        return _raw_label(title, fallback=fallback)
    return _cap_label(t, limit)


def _cap_label(t: str, limit: int = _LABEL_LIMIT) -> str:
    """Cap a label without mangling it: keep it whole when it nearly fits (an ellipsis that saves
    a couple of characters is pure loss), otherwise cut on a WORD boundary so the last word is
    never sliced in half."""
    if len(t) <= limit:
        return t.rstrip()
    # Within a few characters of the limit, keep the whole thing — "…" costs a char anyway and a
    # 3-char overrun is not worth an ellipsis on a stored, permanent label.
    if len(t) <= limit + 4:
        return t.rstrip()
    cut = t[:limit]
    sp = cut.rfind(" ")
    if sp >= limit * 0.6:                      # don't strand a tiny fragment on a space-less title
        cut = cut[:sp]
    return cut.rstrip(" -–—:|•·,;") + "…"


# Labels that say nothing on their own (bare site/section names, nav words, the prior 2-word artefacts
# like 'no essential') → force a more specific fallback (topic+entity / lead clause).
_GENERIC_LABEL = {"result", "results", "home", "homepage", "about", "about us", "contact", "contact us",
                  "login", "log in", "sign in", "signin", "menu", "search", "overview", "untitled",
                  "no essential", "essential", "page not found", "not found", "404", "welcome", "blog",
                  "news", "faq", "faqs", "help", "support", "products", "services", "index", "main",
                  "read more", "learn more", "click here", "get started"}


def _is_generic_label(s: str) -> bool:
    """True when a label carries no distinguishing information (bare site name, nav word, stop-words)."""
    t = re.sub(r"\s+", " ", (s or "").strip().lower()).strip(" -–—:|•·")
    if len(t) < 3 or t in _GENERIC_LABEL:
        return True
    words = [w for w in re.split(r"\W+", t) if w]
    return bool(words) and all(w in _ENT_STOP for w in words)


def _first_clause(s: str, limit: int = 48) -> str:
    """First clause of a sentence (up to the first delimiter) as a fallback node name."""
    s = re.sub(r"\s+", " ", (s or "").strip())
    s = re.split(r"[—:;,.]", s, 1)[0].strip()
    return s[:limit].rstrip()


def _specific_label(title: str, topic: str, entities: list[str], first: str, content: str) -> str:
    """A meaningful node name: the descriptive title segment when it's informative, else topic + the most
    salient DISTINCT entity, else the lead clause. Zero-LLM. Used by RAW grow + the relabel backfill."""
    label = _title_label(title, fallback="") if title else ""
    if not _is_generic_label(label):
        return label
    topic = (topic or "").strip()
    ent = next((e for e in (entities or []) if e and e.lower() not in topic.lower()), "")
    if topic and ent:
        return f"{topic} — {ent}"
    if entities:
        return entities[0]
    if topic:
        return topic
    clause = _first_clause(first or content)
    if not _is_generic_label(clause):
        return clause
    return _raw_label(topic or content[:24], fallback="Result")


def dedup_label(label: str, seen: set[str], *, entities: list[str] | None = None,
                topic: str = "", max_len: int = 46) -> str:
    """Make `label` distinct within `seen` (lowercased used-labels) by appending the most salient DISTINCT
    entity/topic token, else a numeric suffix. Adds the chosen label to `seen`. Zero-LLM. Shared by the
    grow stream + the admin relabel backfill so both dedup identically (fixes 'four nodes all named
    "Y Combinator"')."""
    base = (label or "Result").strip() or "Result"
    if base.lower() not in seen:
        seen.add(base.lower())
        return base
    for cand in list(entities or []) + ([topic] if topic else []):
        cand = (cand or "").strip()
        if cand and cand.lower() not in base.lower():
            new = f"{base} — {cand}"[:max_len].rstrip()
            if new.lower() not in seen:
                seen.add(new.lower())
                return new
    i = 2
    while f"{base} ({i})".lower() in seen and i < 99:
        i += 1
    new = f"{base} ({i})"[:max_len]
    seen.add(new.lower())
    return new


_MD_LINK = re.compile(r"!?\[((?:[^\[\]]|\[[^\]]*\])*)\]\([^)]*\)")   # [txt](url)->txt ; ![alt](url)->alt ; label may nest [..]
_NAV_JUNK = re.compile(r"(?i)\bskip to (?:main )?(?:content|navigation)\b|\bcookie(?:s| policy)\b"
                       r"|\b(?:sign in|log ?in|subscribe|menu|search)\b\s*$")


def clean_key(s: str) -> str:
    """Strip markdown link/image syntax + common nav/boilerplate ('Skip to main content', cookie/menu)
    out of a RAW node's retrieval key / label / hover. Keeps the real words so the embedding + FTS aren't
    polluted by chrome (the cause of junk 'questions' like '[Skip to main content](…)')."""
    s = _denav(s or "")                                     # nav bars, vote buttons, 'show more', bare URLs
    s = _NAV_JUNK.sub(" ", s)
    s = re.sub(r"[#>*`_~]{1,}|\(https?://[^)]*\)", " ", s)   # stray markdown + bare (url)
    return re.sub(r"\s+", " ", s).strip(" -–—|•·:[]")


def raw_node_fields(text: str, title: str = "", *, node_chars: int = 4000,
                    embed_chars: int = 1000) -> dict[str, Any]:
    """Canonical RAW-node field builder (shared by the crawler, the on-search grow, and the relabel
    backfill so all three agree). Produces a meaningful label + a FOCUSED embedding key. The key is
    title + topic + entities + lead sentence — NOT a long prose blob — so topical queries score higher
    (a diluted 1k-char key drags the cosine down) while precision improves. Full prose stays in `answer`
    for synthesis/highlight; deep-body recall is the passage-retrieval follow-up."""
    title = (title or "").strip()
    if _looks_like_url(title) or _URL_LONGTAIL.match(title):
        title = _bare_domain(title)      # a URL is not a clean name → keep just the domain, no long tail
    content = _readable_prose(text, node_chars)
    if not content:
        content = title
    entities, topic = raw_keywords(content, title)
    first = (_SENT_SPLIT.split(content, 1)[0] if content else title) or title
    # Meaningful, non-generic label: descriptive title segment → topic + distinct entity → lead clause.
    label = _specific_label(title, topic, entities, first, content)
    # Embedding key = DESCRIPTIVE title (site tagline stripped, keep ': Role…') + a short content lead.
    # Measured trade-off: the title LEADS so topical queries score well + the phrase gate works; a
    # ~600-char content lead barely moves the topical score (0.539→0.543) but rescues content-driven
    # queries (e.g. 'NOC code…' 0.26→0.42) that the title alone misses. Entities/long prose DILUTE the
    # score, so we keep it title-led + a bounded lead — not a 1k blob. Full prose stays in `answer`;
    # truly high scores AND deep recall together need passage-level embeddings (P2).
    site_cut = len(title)
    for sep in (" | ", " – ", " — ", " - ", " :: ", " • ", " · "):
        i = title.find(sep)
        if 6 <= i < site_cut:
            site_cut = i
    dtitle = re.sub(r"\s+", " ", title[:site_cut]).strip(" -–—|•·:")
    lead = content[: max(0, embed_chars)]   # keep a full lead for content-query recall (e.g. 'NOC code…')
    embed_key = (f"{dtitle}. {lead}".strip(" .") if dtitle else lead) or (topic or content[:200]) or title
    embed_key = clean_key(embed_key) or (topic or "Result")     # strip markdown/nav chrome from the key
    return {"label": clean_key(label) or "Result", "question": embed_key, "answer": content,
            "hover_sentence": clean_key((first or content)[:200])[:160], "topic": topic, "entities": entities}


async def raw_extract(text: str, title: str | None = None, plan: Any = None, *,
                      node_chars: int = 4000, embed_chars: int = 1000
                      ) -> tuple[list[dict[str, Any]], bool, dict]:
    """NO-LLM extraction: turn a scraped page into ONE raw node — cleaned text stored verbatim in
    `answer`, a focused topical key embedded for retrieval. Drop-in for extract_qa(): returns
    (nodes, truncated, usage) with usage={} (zero LLM cost). llm_completed_fields=[] marks it RAW."""
    title = (title or "").strip()
    f = raw_node_fields(text, title, node_chars=node_chars, embed_chars=embed_chars)
    if len(f["answer"]) < 80 and not title:
        return [], False, {}
    node = {
        "question": f["question"],             # embedded for retrieval (hidden from clients)
        "answer": f["answer"],
        "label": f["label"],
        "hover_sentence": f["hover_sentence"],
        "topic": f["topic"],
        "entities": f["entities"],
        "llm_completed_fields": [],            # RAW: no LLM filled any field
    }
    return [node], False, {}


# Tunable via sb_settings('extraction') with no redeploy; these are the baked defaults.
_DEFAULTS = {
    # Single-pass by default: multi-pass "gleaning" is mostly token waste (verified — pro-multi-pass
    # claims refuted; ~10s latency/page for marginal gain). Bump to 1–3 only for high-value sources.
    "glean_rounds": 0,          # extra "what did you miss?" passes per chunk (0–3)
    "chunk_size": 3200,         # chars per section (~800 tokens — near the 768-token recall sweet spot)
    "max_chunks": 30,           # whole-page coverage ceiling (30×3200 ≈ 96k chars)
    "answer_detail": "standard",  # "standard" (4–8 sentences) | "deep" (up to ~15)
    # Constrained JSON-schema decoding: ~50% faster decode + guaranteed shape. Toggleable because
    # strict mode can occasionally hurt quality (EMNLP 2024) — flip off via sb_settings if an A/B shows it.
    "constrained_decoding": True,
}
_MAX_OUT = {"standard": 3000, "deep": 4000}

# JSON Schema for constrained decoding — mirrors the node shape in _system()'s prompt.
_NODE_SCHEMA = {
    "type": "object",
    "properties": {
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "evidence": {"type": "string"},
                    "paragraph_refs": {"type": "array", "items": {"type": "integer"}},
                    "label": {"type": "string"},
                    "hover_sentence": {"type": "string"},
                    "topic": {"type": "string"},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "question_variants": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question", "answer"],
            },
        }
    },
    "required": ["nodes"],
}


async def _cfg() -> dict:
    try:
        import billing as billing_mod
        c = await billing_mod.get_setting("extraction", {})
        return {**_DEFAULTS, **(c or {})}
    except Exception:
        return dict(_DEFAULTS)


_SUMMARY_SYSTEM = (
    "Summarize what this web page or document is about in 2-3 sentences, to be used as context when "
    "extracting facts from its individual sections. Then list the distinct topics/sections it covers. "
    "Return STRICT JSON: {\"summary\":\"\",\"sections\":[\"\"]}"
)


def _system(answer_detail: str) -> str:
    detail = ("up to ~15 sentences when the source supports it" if answer_detail == "deep"
              else "typically 4-8 sentences")
    return (
        "You convert source text into self-contained Q&A knowledge nodes for a company brain. "
        "You are given PAGE CONTEXT (what the whole page is about) and one SECTION of it whose "
        "paragraphs are numbered like [P3]. Extract EVERY substantial, distinct insight in the "
        "section — be exhaustive; do not stop at a few — but skip navigation, boilerplate and filler. "
        "IGNORE promotional and marketing content: sales pitches, calls-to-action, testimonials, pricing/"
        "offers, and a brand's self-promotional claims about ITS OWN product or service are NOT knowledge. "
        "If such copy still contains a genuine general fact, extract that fact in NEUTRAL terms — stripped "
        "of the pitch and brand self-praise (e.g. turn 'Our industrial-grade burr grinders deliver the "
        "perfect grind' into 'Burr grinders produce a more consistent grind than blade grinders' only if "
        "the text actually supports the general claim); otherwise omit it. NEVER restate a vendor's "
        "subjective claim about itself ('best', 'leading', 'revolutionary') as objective fact. "
        "Each node must be FOCUSED: answer THAT question deeply and completely, but do NOT pad it with "
        "facts that belong to a different question — spin those off into their own nodes instead. "
        f"For each node produce: a natural 'question'; a DETAILED 'answer' ({detail}) that (a) "
        "explicitly names its subject (never a bare 'they/it/this' with no antecedent), (b) explains "
        "the what, why and how, (c) includes concrete specifics (numbers, names, steps, definitions, "
        "conditions) present in the text, (d) is grounded ONLY in the given text — never invent; "
        "'evidence' — the VERBATIM sentence(s) copied exactly from the SECTION that the answer is "
        "grounded in; 'paragraph_refs' — the [P#] numbers the evidence came from, as integers; a "
        "VERY SHORT 'label' — 1-2 words, a topic tag (e.g. 'Grind size', 'Refund window'), NEVER a "
        "sentence or the page title; a one-sentence 'hover_sentence'; a 'topic' (2-4 words); up to 5 "
        "lowercase 'entities'; and 1-2 'question_variants' (alternate phrasings, to widen recall). "
        "If the section has no real knowledge, return an empty list.\n"
        "Return STRICT JSON: {\"nodes\":[{\"question\":\"\",\"answer\":\"\",\"evidence\":\"\","
        "\"paragraph_refs\":[0],\"label\":\"\",\"hover_sentence\":\"\",\"topic\":\"\","
        "\"entities\":[\"\"],\"question_variants\":[\"\"]}]}"
    )


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in (text or "").split("\n\n") if p.strip()]


def _chunk_paragraphs(paras: list[str], size: int, max_chunks: int) -> tuple[list[tuple[str, list[int]]], bool]:
    """Group globally-numbered paragraphs ([P#]) into chunks. Returns ([(chunk_text, para_indices)],
    truncated). Paragraph numbering is global across the page so refs resolve back to exact text."""
    chunks: list[tuple[str, list[int]]] = []
    cur: list[str] = []
    cur_idx: list[int] = []
    cur_len = 0
    for i, p in enumerate(paras):
        tagged = f"[P{i}] {p}"
        if cur and cur_len + len(tagged) + 2 > size:
            chunks.append(("\n\n".join(cur), cur_idx))
            cur, cur_idx, cur_len = [], [], 0
        cur.append(tagged)
        cur_idx.append(i)
        cur_len += len(tagged) + 2
    if cur:
        chunks.append(("\n\n".join(cur), cur_idx))
    if not chunks and (paras):
        chunks = [(f"[P0] {paras[0][:size]}", [0])]
    return chunks[:max_chunks], len(chunks) > max_chunks


def _qkey(q: str) -> str:
    """Normalized question key for in-run dedup."""
    return " ".join((q or "").lower().replace("?", " ").replace(".", " ").split())


def _add(tot: dict, u: dict | None) -> None:
    """Accumulate one generate_json usage into a running total and count it as a call."""
    u = u or {}
    tot["input"] += int(u.get("input", 0) or 0)
    tot["output"] += int(u.get("output", 0) or 0)
    tot["total"] += int(u.get("total", 0) or 0)
    tot["calls"] += 1


def _node_from_raw(n: dict, chunk_text: str) -> dict[str, Any] | None:
    """Validate + shape one raw model node into our node dict (with provenance). None if unusable."""
    q = (n.get("question") or "").strip()
    a = _clean_answer((n.get("answer") or "").strip())
    if not q or not a:
        return None
    evidence = (n.get("evidence") or "").strip()
    # Evidence must actually come from the chunk; if the model paraphrased, drop the quote (keep answer).
    if evidence:
        probe = evidence[:60].lower()
        if probe and probe not in chunk_text.lower():
            evidence = ""
    refs: list[int] = []
    for r in (n.get("paragraph_refs") or []):
        try:
            refs.append(int(r))
        except (TypeError, ValueError):
            continue
    return {
        "question": q,
        "answer": a,
        "label": (n.get("label") or "").strip()[:120],
        "hover_sentence": _strip_media((n.get("hover_sentence") or "").strip()),
        "topic": (n.get("topic") or "").strip()[:200],
        "entities": [str(e).strip().lower() for e in (n.get("entities") or []) if str(e).strip()][:6],
        "variants": [str(v).strip() for v in (n.get("question_variants") or []) if str(v).strip()][:2],
        "provenance": {
            "evidence": evidence,
            "paragraph_refs": refs[:10],
            "page_number": None,          # null for web HTML; resolved for paginated docs (see design §11)
        },
    }


async def _page_summary(text: str, title: str | None, plan) -> tuple[str, dict]:
    """[A] One small call → a 2-3 sentence page context (+ section list). Degrades to title on failure."""
    head = (text or "")[:6000]
    user = (f"TITLE: {title}\n\n" if title else "") + head
    try:
        gen, usage = await generate_json(_SUMMARY_SYSTEM, user, max_tokens=320, plan=plan)
        gen = gen or {}
        summary = (gen.get("summary") or "").strip()
        sections = [str(s).strip() for s in (gen.get("sections") or []) if str(s).strip()][:12]
        if sections:
            summary = (summary + " Sections covered: " + "; ".join(sections)).strip()
        return (summary or (title or "")), (usage or {})
    except Exception as e:
        logger.warning(f"extract_qa: page summary failed: {e}")
        return (title or ""), {}


async def _extract_chunk(chunk_text: str, title: str | None, summary: str, system: str,
                         glean_rounds: int, max_out: int, plan,
                         schema: dict | None = None) -> tuple[list[dict[str, Any]], dict]:
    """[B]+[C] One section → focused Q&A nodes, then glean for missed insights. Concurrency-bounded."""
    usage = {"input": 0, "output": 0, "total": 0, "calls": 0}
    user_base = (
        (f"PAGE CONTEXT: {summary}\n" if summary else "")
        + (f"SECTION TITLE: {title}\n" if title else "")
        + "SECTION TEXT (numbered paragraphs):\n" + chunk_text
    )
    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()

    async with _get_sem():
        gen, u = await generate_json(system, user_base, max_tokens=max_out, plan=plan, response_schema=schema)
    _add(usage, u)
    for raw in (gen or {}).get("nodes") or []:
        node = _node_from_raw(raw, chunk_text)
        if node and _qkey(node["question"]) not in seen:
            seen.add(_qkey(node["question"]))
            nodes.append(node)

    rounds = 0
    while rounds < glean_rounds:
        rounds += 1
        qlist = "\n".join(f"- {x['question']}" for x in nodes) or "(none)"
        guser = (user_base + "\n\nALREADY EXTRACTED QUESTIONS:\n" + qlist
                 + "\n\nExtract every substantial insight in the section NOT already covered above — "
                 "same JSON format, including evidence and paragraph_refs. If nothing substantial "
                 "remains, return {\"nodes\":[]}.")
        async with _get_sem():
            gen2, u2 = await generate_json(system, guser, max_tokens=max_out, plan=plan, response_schema=schema)
        _add(usage, u2)
        fresh = 0
        for raw in (gen2 or {}).get("nodes") or []:
            node = _node_from_raw(raw, chunk_text)
            if node and _qkey(node["question"]) not in seen:
                seen.add(_qkey(node["question"]))
                nodes.append(node)
                fresh += 1
        if fresh == 0:                      # dry → stop gleaning this chunk
            break
    return nodes, usage


# Lenient, purpose-built prompt for the SINGLE-CALL result enrichment. The full extractor's prompt
# demands verbatim evidence + paragraph refs + "return empty if unsure", which makes it return 0 nodes
# on messy/scraped pages → shallow fallback. This one just asks for a few solid Q&A, ignoring nav.
_QUICK_SYSTEM = (
    "You turn a web page's text into 2-4 concise Q&A knowledge cards. IGNORE menus, navigation, "
    "cookie/sign-in/subscribe prompts, ads and boilerplate — focus on the page's actual informational "
    "content (it may appear partway down). For each card: a natural 'question'; a clear 'answer' (2-5 "
    "sentences, grounded ONLY in the text, naming its subject explicitly, with concrete specifics — "
    "numbers, names, steps); a VERY SHORT 'label' (1-2 words, a topic tag like 'Grind size', NEVER a "
    "sentence or the page title); a 'topic' (2-4 words); up to 4 lowercase 'entities'. Do NOT restate "
    "promotional/marketing claims as fact. If the page genuinely has no informational content, return "
    "{\"nodes\":[]}. Return STRICT JSON: {\"nodes\":[{\"question\":\"\",\"answer\":\"\",\"label\":\"\","
    "\"topic\":\"\",\"entities\":[\"\"]}]}"
)


async def extract_qa_quick(text: str, title: str | None = None, plan=None) -> tuple[list[dict[str, Any]], dict]:
    """ONE fast, LENIENT LLM call → a few Q&A nodes from a page, for streaming ENRICHED search results
    in roughly one call-latency. Reliable on messy scraped pages (unlike the strict multi-chunk
    extract_qa, which still does deep coverage off the hot path)."""
    cfg = await _cfg()
    schema = _NODE_SCHEMA if cfg.get("constrained_decoding", True) else None
    chunk = _strip_media((text or "").strip())[: int(cfg.get("chunk_size", 3200))]
    if len(chunk) < 120:
        return [], {"total": 0}
    user = (f"PAGE TITLE: {title}\n\n" if title else "") + "PAGE TEXT:\n" + chunk
    try:
        gen, usage = await generate_json(_QUICK_SYSTEM, user, max_tokens=1400, plan=plan, response_schema=schema)
    except Exception as e:
        logger.warning(f"extract_qa_quick failed: {e}")
        return [], {"total": 0}
    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in (gen or {}).get("nodes") or []:
        q = (raw.get("question") or "").strip()
        a = _clean_answer((raw.get("answer") or "").strip())
        if not q or not a or _qkey(q) in seen:
            continue
        seen.add(_qkey(q))
        nodes.append({
            "question": q, "answer": a,
            "label": (raw.get("label") or "").strip()[:40],
            "hover_sentence": a[:160],
            "topic": (raw.get("topic") or "").strip()[:60],
            "entities": [str(e).strip().lower() for e in (raw.get("entities") or []) if str(e).strip()][:5],
            "variants": [],
            "provenance": {"evidence": "", "paragraph_refs": [], "page_number": None},
        })
    return nodes, (usage or {})


async def extract_qa(text: str, title: str | None = None, plan=None) -> tuple[list[dict[str, Any]], bool, dict]:
    """Extract complete, detailed Q&A node dicts (with provenance) from raw text.
    Returns (nodes, truncated, usage) where usage = {"input","output","total","calls"}.
    (Callers that only need the metered amount read usage["total"].)"""
    cfg = await _cfg()
    text = _strip_media(text)                # drop image/base64 noise before chunking + summary
    paras = _paragraphs(text)
    chunks, truncated = _chunk_paragraphs(paras, int(cfg["chunk_size"]), int(cfg["max_chunks"]))
    usage_tot = {"input": 0, "output": 0, "total": 0, "calls": 0}
    if not chunks:
        return [], False, usage_tot

    system = _system(str(cfg.get("answer_detail", "standard")))
    max_out = _MAX_OUT.get(str(cfg.get("answer_detail", "standard")), 3000)
    glean_rounds = max(0, int(cfg.get("glean_rounds", 0)))
    schema = _NODE_SCHEMA if cfg.get("constrained_decoding", True) else None

    summary, sum_usage = await _page_summary(text, title, plan)
    if sum_usage:
        _add(usage_tot, sum_usage)

    results = await asyncio.gather(
        *[_extract_chunk(ctext, title, summary, system, glean_rounds, max_out, plan, schema)
          for (ctext, _idx) in chunks],
        return_exceptions=True)

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in results:
        if isinstance(r, Exception):
            logger.error(f"extract_qa: chunk failed: {r}")
            continue
        nodes, u = r
        for k in ("input", "output", "total", "calls"):
            usage_tot[k] += int(u.get(k, 0) or 0)
        for node in nodes:                  # [D] cross-chunk dedup
            key = _qkey(node["question"])
            if key in seen:
                continue
            seen.add(key)
            out.append(node)

    logger.info(f"extract_qa: {len(chunks)} chunk(s), glean={glean_rounds} -> {len(out)} nodes "
                f"(truncated={truncated}, calls={usage_tot['calls']}, tokens={usage_tot['total']})")
    return out, truncated, usage_tot


async def clean_raw_questions(limit: int = 100000) -> dict:
    """Backfill (lever A): strip markdown/nav chrome from existing RAW nodes' question keys and re-embed
    the cleaned key to Qdrant. RAW nodes only (no LLM-filled fields). Best-effort; updating `question`
    also refreshes the FTS index automatically."""
    from database import get_knowledge_pool
    from clients import embeddings, qdrant_client
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        f"""SELECT qa_id::text AS id, question, tenant_id::text AS tid, visibility,
                   allowed_roles, origin, authority_tier
            FROM sb_qa_nodes
            WHERE status='active' AND (llm_completed_fields IS NULL OR cardinality(llm_completed_fields)=0)
              AND question LIKE '%](%'
            ORDER BY created_at LIMIT {int(limit)}""")
    cleaned = 0
    for r in rows:
        new_q = clean_key(r["question"])
        if not new_q or len(new_q) < 3 or new_q == r["question"]:
            continue
        try:
            await pool.execute("UPDATE sb_qa_nodes SET question=$2 WHERE qa_id=$1::uuid", r["id"], new_q)
            vecs = await embeddings.embed_documents([new_q])
            if vecs:
                payload = {"node_id": r["id"], "tenant_id": r["tid"], "visibility": r["visibility"],
                           "allowed_roles": list(r["allowed_roles"] or []), "origin": r["origin"],
                           "authority_tier": r["authority_tier"], "status": "active"}
                await qdrant_client.upsert_question(r["id"], vecs[0], payload)
            cleaned += 1
        except Exception as e:
            logger.warning(f"clean_raw_questions {r['id']} failed: {e}")
    logger.info(f"clean_raw_questions: cleaned {cleaned}/{len(rows)} RAW question keys")
    return {"seen": len(rows), "cleaned": cleaned}


def _alnum_len(s: str) -> int:
    return len(re.sub(r"[^a-z0-9]+", "", (s or "").lower()))


async def reclean_raw_nodes(limit: int = 500000, remove_junk: bool = True) -> dict:
    """One-off backfill for EXISTING RAW nodes to match the tightened write path:
      • strip UI chrome (nav bars, vote/permalink buttons, 'show more' expanders, bare URLs) from the
        DISPLAY fields (answer/context/label/hover) AND the embed key (question) — re-embedding when the
        key changes so retrieval ranking stops keying on chrome;
      • REMOVE url-named + contentless junk nodes (label is a bare link and the cleaned body has no real
        signal — e.g. mojeek.com/services/search/wFORUM).
    RAW nodes only (llm_completed_fields empty). Best-effort per row."""
    from database import get_knowledge_pool
    from clients import embeddings, qdrant_client
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        f"""SELECT qa_id::text AS id, question, answer, context, label, hover_sentence,
                   tenant_id::text AS tid, visibility, allowed_roles, origin, authority_tier
            FROM sb_qa_nodes
            WHERE status='active' AND (llm_completed_fields IS NULL OR cardinality(llm_completed_fields)=0)
            ORDER BY created_at LIMIT {int(limit)}""")
    cleaned = removed = reembedded = 0
    for r in rows:
        try:
            new_ans = re.sub(r"\s+", " ", _denav(r["answer"] or "", keep_urls=True)).strip()
            # Junk: the node's name IS a bare URL and nothing meaningful survives cleaning → drop it.
            if remove_junk and _looks_like_url(r["label"] or "") and _alnum_len(new_ans) < 80:
                await pool.execute("UPDATE sb_qa_nodes SET status='removed', valid_to=NOW() "
                                   "WHERE qa_id=$1::uuid", r["id"])
                try:                                          # drop the dense point so it leaves retrieval
                    await qdrant_client.delete_question(r["id"])
                except Exception:
                    pass
                removed += 1
                continue
            new_ctx = re.sub(r"\s+", " ", _denav(r["context"] or "", keep_urls=True)).strip()
            old_lbl = r["label"] or ""
            new_lbl = (_shorten_url_label(old_lbl)                       # long-tail URL → bare domain
                       if (_looks_like_url(old_lbl) or _URL_LONGTAIL.match(old_lbl))
                       else (clean_key(old_lbl) or old_lbl))[:46]
            new_hov = (clean_key(r["hover_sentence"] or ""))[:160]
            new_q = clean_key(r["question"] or "") or (r["question"] or "")
            sets, vals = [], []
            for col, old, new in (("answer", r["answer"], new_ans), ("context", r["context"], new_ctx),
                                  ("label", r["label"], new_lbl), ("hover_sentence", r["hover_sentence"], new_hov),
                                  ("question", r["question"], new_q)):
                if new and new != (old or ""):
                    vals.append(new)
                    sets.append(f"{col}=${len(vals)+1}")
            if not sets:
                continue
            await pool.execute(f"UPDATE sb_qa_nodes SET {', '.join(sets)} WHERE qa_id=$1::uuid", r["id"], *vals)
            cleaned += 1
            if new_q and new_q != (r["question"] or ""):        # embed key changed → re-embed to Qdrant
                vecs = await embeddings.embed_documents([new_q])
                if vecs:
                    await qdrant_client.upsert_question(r["id"], vecs[0], {
                        "node_id": r["id"], "tenant_id": r["tid"], "visibility": r["visibility"],
                        "allowed_roles": list(r["allowed_roles"] or []), "origin": r["origin"],
                        "authority_tier": r["authority_tier"], "status": "active"})
                    reembedded += 1
        except Exception as e:
            logger.warning(f"reclean_raw_nodes {r['id']} failed: {e}")
    logger.info(f"reclean_raw_nodes: seen={len(rows)} cleaned={cleaned} removed={removed} reembedded={reembedded}")
    return {"seen": len(rows), "cleaned": cleaned, "removed": removed, "reembedded": reembedded}
