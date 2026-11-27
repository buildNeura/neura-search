"""
Extractive answer highlighting (read-path, free tier — ZERO generative LLM).

Stored answers are FOCUSED + DEEP paragraphs; at search time we surface only the
precise sentence(s) that address THIS query (Google featured-snippet / extractive-QA
pattern) with the full paragraph kept for "show full answer". Sentence selection is
*extractive*, not generative: cosine of the query vector vs per-sentence vectors using
the SAME Voyage embedder search already runs (clients/embeddings.py), with a pure-lexical
word-overlap fallback when embeddings are unavailable.

Guarantees: never returns an empty highlight; when nothing scores on-topic it falls back
to the full text rather than surfacing a sentence that misleads out of context.
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Optional

from loguru import logger

from config import get_settings as _get_settings

# --- Content-date awareness (deterministic, NO LLM, sector-agnostic) -------------------------------
# A time-sensitive query resolves to a date window ("tomorrow" → 2026-06-27). A scraped page can be
# freshly crawled yet list the WRONG date's content (today's fixtures for a "tomorrow" query). We parse
# the dates a sentence actually mentions and keep only those matching the requested window, dropping
# lines about other dates. Universal — dates aren't sector-specific.
# Positional paragraph tags ([url8:pX.Y], optional .s{a}-{b} span). Machine provenance: they live
# in STORED bodies and the developer API/MCP surfaces. Every HUMAN-facing display path must strip
# them — snippets, highlights, node panels, chat/reason inputs (a model can't echo what it never sees).
PARA_TAG_RE = re.compile(r"\[[0-9a-f]{8}:p\d+\.\d+(?:\.s\d+-\d+)?\]\s*")


def strip_para_tags(text: str) -> str:
    return PARA_TAG_RE.sub("", text or "")


_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def dedup_repeats(text: str) -> str:
    """Collapse repeated sentences/phrases in a preview — a scraped page that rendered
    'Conditions may apply, see below.' 21× (viarail) or 'from * from * …' becomes a single copy.
    Normalizes on lowercased alnum so punctuation/spacing variants dedup; keeps first occurrence
    order. Prose rarely repeats a whole sentence, so this is safe for real content."""
    parts = _SENT_BOUNDARY.split(text or "")
    seen: set = set()
    out: list = []
    for p in parts:
        key = re.sub(r"[^a-z0-9]+", " ", p.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(p.strip())
    return " ".join(out)


# Display-side chrome guards (MIRROR of generation.extract._denav semantics — not imported, that
# module pulls runtime deps; same pattern as tiling.py). Bodies stored before a vocabulary
# extension keep their chrome until the reclean backfill runs — the display must not show it.
_SOCIAL_RUN = re.compile(
    r"(?i)(?:\b(?:instagram|whatsapp|telegram|facebook|twitter|pinterest|linkedin|tumblr|youtube|"
    r"tiktok|snapchat|email|menu|share|follow us|subscribe)\b[\s\\|/•·:>»()\"'\-]*){2,}")
_NAV_PHRASE_D = re.compile(
    r"(?i)(?:\b|(?<=\d))(close menu|no comments?|\d+ mins? read|last updated:?|"
    r"share (?:this )?(?:article|story|post)|follow us(?: on)?|set as preferred source|"
    r"by [\w.\- ]{1,25} staff\b|"
    r"skip to (?:main |secondary )?(?:content|navigation)|trending searches)\b")
# ≥10 consecutive Capitalized/acronym tokens with no sentence punctuation = a site menu rendered
# flat ("World Stock Crypto Tech Entertainment Sports Soccer Cricket NBA …"). Typography-only.
_CAP_RUN_D = re.compile(r"(?:(?:[A-Z(/&][\w()/&'-]*|\d[\w()/&'-]*)\s+){10,}(?:[A-Z(/&][\w()/&'-]*|\d[\w()/&'-]*)")

# Site-boilerplate SENTENCES that read as legit prose to every typography gate above — browser-
# compat interstitials, lead-gen prompts, geo/data-widget labels ("Your browser of choice has not
# been tested…", "Let's find a solution for your business.", "Market flag for targeted data…").
# Found live on a financial-data page (run-8 junk audit): these were served as a node snippet
# for a stock-price query. UI/lead-gen vocabulary only — never sector terms. Two tiers:
# _BOILER_PHRASE kills mid-sentence wherever it appears (high-precision multi-word strings);
# _BOILER_EXACT kills only when the WHOLE sentence is the prompt (short strings that could
# legally appear inside real prose, e.g. a quoted "What are you looking for?").
_BOILER_PHRASE = re.compile(
    r"(?i)\b(?:browser(?: of choice)? (?:has|have) not been tested|"
    r"download one of the browsers listed here|"
    r"please (?:upgrade|update) (?:your|to a supported) browser|"
    r"(?:your|this) browser is (?:no longer |not )?supported|"
    r"(?:enable|turn on) javascript (?:in your browser|to continue|and cookies)|"
    r"javascript is (?:disabled|not enabled)|"
    r"let'?s find a solution for your business|"
    r"market flag for targeted data|"
    r"for targeted data from your country of choice)\b")
_BOILER_EXACT = {
    "what are you looking for", "what industry are you in",
    "how can we help", "how can we help you", "how did you hear about us",
}


def _is_boiler_sentence(s: str) -> bool:
    """True when a sentence is site boilerplate (see _BOILER_PHRASE/_BOILER_EXACT)."""
    if _BOILER_PHRASE.search(s):
        return True
    return re.sub(r"[^a-z ]+", "", s.lower()).strip() in _BOILER_EXACT


def clean_display(text: str) -> str:
    """Prose-ify a stored body for a HUMAN preview: drop positional tags, setext heading underlines
    (====/----), horizontal rules, nav/social chrome, and collapse repeated boilerplate, then
    normalize whitespace. A messy grow body ('Title ==== Conditions may apply. Conditions may
    apply. …') becomes readable, non-repeating text."""
    t = strip_para_tags((text or "").strip())
    # Boilerplate: drop the WHOLE offending sentence (a mid-sentence phrase-sub leaves fragments
    # like "Your for use with Barchart.com"); phrase-sub only as fallback for unsplittable blobs.
    if _BOILER_PHRASE.search(t) or "?" in t:
        _parts = re.split(r"(?<=[.!?…])\s+", t)
        if len(_parts) > 1:
            _kept = [p for p in _parts if not _is_boiler_sentence(p)]
            t = " ".join(_kept) if _kept else t
    t = _BOILER_PHRASE.sub(" ", t)             # blob fallback (no sentence boundaries to split on)
    t = re.sub(r"[✓✔☑]+\s*\d*\s*", " ", t)     # checkmark widget residue ("✓ 2 ")
    t = _NAV_PHRASE_D.sub(" ", t)
    t = re.sub(r"[=_]{3,}|-{4,}", " ", t)      # setext heading underlines / horizontal rules
    t = re.sub(r"#{1,6}\s*", " ", t)           # ATX heading markers (### Live Schedule)
    t = re.sub(r"[*`]{1,3}", "", t)            # stray bold/italic/code marks
    t = _SOCIAL_RUN.sub(" ", t)                # share-bar runs (Instagram WhatsApp Telegram …)
    t = _CAP_RUN_D.sub(" ", t)                 # flat nav-menu runs (World Stock Crypto Tech …)
    t = re.sub(r"(?<=\d)No\b", "", t)          # widget residue glued to a date ("2026No" ← "No
                                               # Comments"); capital-N only — "45no" is a cricket
                                               # scorecard not-out marker, never widget chrome
    t = re.sub(r"\s\"\)\s", " ", t)            # markdown-image alt residue ('")')
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^[\s,;:—–\-.)\"']+", "", t)   # orphan punctuation left by a stripped lead menu
    return dedup_repeats(t)


def cap_snippet(s: str, cap: int = 300) -> str:
    """Clip a preview to ``cap`` chars on a sentence (else word) boundary — never mid-word, never a
    giant wall. For break-less blobs, falls back to a word boundary + ellipsis."""
    s = (s or "").strip()
    if len(s) <= cap:
        return s
    cut = s[:cap]
    m = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return (cut[:m + 1] if m >= cap // 2 else cut.rsplit(" ", 1)[0]).rstrip() + "…"


_MON = {m: i + 1 for i, m in enumerate(
    ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])}
_MONR = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MD_DATE = re.compile(r"\b" + _MONR + r"[a-z.]*\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?\b", re.I)
_DM_DATE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + _MONR + r"[a-z.]*(?:,?\s*(\d{4}))?\b", re.I)


def content_dates(text: str, default_year: int) -> set:
    """Calendar dates explicitly mentioned in text (ISO, 'June 27[, 2026]', '27 June[ 2026]').
    Year-less dates assume default_year (the resolved query year). Best-effort; bad dates ignored."""
    out: set = set()
    t = text or ""
    for m in _ISO_DATE.finditer(t):
        try:
            out.add(_dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    for m in _MD_DATE.finditer(t):
        try:
            out.add(_dt.date(int(m.group(3) or default_year), _MON[m.group(1)[:3].lower()], int(m.group(2))))
        except (ValueError, KeyError):
            pass
    for m in _DM_DATE.finditer(t):
        try:
            out.add(_dt.date(int(m.group(3) or default_year), _MON[m.group(2)[:3].lower()], int(m.group(1))))
        except (ValueError, KeyError):
            pass
    return out


def _date_relevance(text: str, target_dates: Optional[set], default_year: int) -> int:
    """+1 the line mentions a target-window date · 0 it mentions no date (neutral) · -1 it mentions
    ONLY other dates (conflict — drop it). With no target window, everything is neutral (+0)."""
    if not target_dates:
        return 0
    d = content_dates(text, default_year)
    if not d:
        return 0
    return 1 if (d & target_dates) else -1

# Sentence splitter: break after ., !, ?, … when followed by whitespace + a capital/quote/
# digit/open-bracket. Surface-only + sector-agnostic — good enough for highlighting, not
# meant to be a linguistics-grade tokenizer.
# Don't split after a common abbreviation (vs. Mr. Dr. No. …) or a single-letter initial — otherwise
# "Norway vs. Uzbekistan" splits at "vs." and the extractive answer truncates mid-fixture ("…Norway vs.").
_ABBR_GUARD = (r"(?<![Vv][Ss]\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bJr\.)"
               r"(?<!\bSr\.)(?<!\bNo\.)(?<![A-Z]\.)")
_SENT_SPLIT = re.compile(r"(?<=[.!?…])" + _ABBR_GUARD + r"\s+(?=[\"'(\[A-Z0-9])")
_MIN_SENT_CHARS = 25          # too-short fragments are poor headlines — skip when scoring
_REL_NEIGHBOR = 0.75          # include an adjacent sentence if its score >= this * best
_DEFAULT_MIN_SIM = _get_settings().highlight_min_similarity       # embed cosine below this → no clear answer sentence → full text


_MD_LINK = re.compile(r"\[((?:[^\[\]]|\[[^\]]*\])+)\]\([^)]*\)")    # [text](url) -> text; text may nest [..]
_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*")                 # **text** -> text
_MD_BULLET = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+")  # line-start bullet/number markers
_MD_HEAD = re.compile(r"(?m)^\s*#{1,6}\s*")               # heading markers


def clean_quote(text: str) -> str:
    """Light markdown cleanup for displaying a VERBATIM source quote (provenance.evidence).
    The stored evidence is copied from markdown source, so it carries `* ` bullets and
    `[text](url)` link syntax that render as raw junk. This unwraps links to their text,
    drops bullet/heading/bold markers, and flattens to one line — keeping the WORDS verbatim,
    only removing formatting syntax (the quote stays an honest, readable receipt)."""
    t = text or ""
    t = _MD_LINK.sub(r"\1", t)
    t = _MD_BOLD.sub(r"\1", t)
    t = _MD_HEAD.sub("", t)
    t = _MD_BULLET.sub("• ", t)              # normalise list markers to a clean bullet
    t = re.sub(r"\s*\n\s*", " ", t)          # flatten newlines (inline chip)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


_MD_HEAD_ANY = re.compile(r"#{1,6}\s+")          # heading markers ANYWHERE (not just line-start)
_MD_EMPH = re.compile(r"[*_`]{1,3}")             # stray bold/italic/code marks (mid-text too)
_MD_MARKS = re.compile(r"(?:(?<=^)|(?<=\s))[•·>]+\s*")  # stray bullets / blockquote markers


def strip_markdown(text: str) -> str:
    """Flatten markdown to plain prose GLOBALLY (mid-text, not only at line starts), so the sentence
    splitter sees clean text and breaks correctly. Unwraps [text](url), removes heading '#'/emphasis/
    bullet/blockquote markers wherever they appear, and collapses whitespace. Keeps the words verbatim
    — only formatting syntax is removed. Used before extracting sentences for the free synthesis."""
    t = text or ""
    t = _MD_LINK.sub(r"\1", t)
    t = _MD_HEAD_ANY.sub("", t)
    t = _MD_EMPH.sub("", t)                  # ** _ ` and stray * (e.g. "*Western Union")
    t = re.sub(r"\s*\n\s*", " ", t)          # flatten newlines first so line-anchored junk is inline
    t = _MD_MARKS.sub(" ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences (always returns >=1 element for non-empty text)."""
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p.strip()]
    return parts or [text]


def _cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = sum(x * x for x in a) ** 0.5
    db = sum(y * y for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


def _content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2}


def lexical_scores(query: str, sentences: list[str]) -> list[float]:
    """Cheap no-vector fallback: per-sentence query-word overlap (length-normalised)."""
    qw = _content_words(query)
    if not qw:
        return [0.0] * len(sentences)
    norm = len(qw) ** 0.5
    return [len(qw & _content_words(s)) / norm for s in sentences]


def _assemble(sentences: list[str], scores: list[float], best_i: int, max_sentences: int) -> str:
    """Best sentence + optionally ONE adjacent sentence (kept contiguous + in original order)."""
    idxs = {best_i}
    if max_sentences > 1:
        neighbors = [j for j in (best_i - 1, best_i + 1) if 0 <= j < len(sentences)]
        if neighbors:
            j = max(neighbors, key=lambda k: scores[k])
            best = scores[best_i] or 1.0
            if scores[j] >= best * _REL_NEIGHBOR:
                idxs.add(j)
    return " ".join(sentences[i] for i in sorted(idxs)).strip()


def query_excerpt(text: str, query: str, max_chars: int = 320, max_sentences: int = 4) -> str:
    """Zero-LLM, zero-embed query-relevant excerpt: the top query-overlapping sentences of ``text``
    (in original order), capped at ``max_chars``. Falls back to the lead of the text when nothing
    overlaps (no query terms / off-topic page). Used at GROW time so a result/preview shows the part
    of the page that matched the search — not the whole raw dump — while the full page stays in the
    node's ``answer``."""
    text = clean_display(strip_markdown((text or "").strip()))     # tags/setext/nav + [txt](url)/# out
    if not text:
        return ""
    sents = split_sentences(text)
    sents = [s for s in sents if _is_quality_sentence(s)] or sents   # skip table/nav junk; never empty
    if len(sents) <= 1:
        return cap_snippet(sents[0] if sents else text, max_chars)
    scores = lexical_scores(query, sents)
    ranked = [i for i in sorted(range(len(sents)), key=lambda i: -scores[i]) if scores[i] > 0][:max_sentences]
    if not ranked:
        # Nothing on-topic → lead fallback, but over the QUALITY-filtered sentences (run-4 P1c):
        # the raw lead of a repo/booking page is its chrome, and that's exactly what used to
        # become the card body. Prose-first lead; raw text only if filtering emptied everything.
        return cap_snippet(" ".join(sents[:max_sentences]).strip() or text, max_chars)
    out, total = [], 0
    for i in sorted(ranked):                               # keep original reading order
        s = sents[i]
        if out and total + len(s) + 1 > max_chars:
            break
        out.append(s)
        total += len(s) + 1
    # A single over-long lead sentence is always added above (else empty) — cap so it can't wall.
    return cap_snippet(" ".join(out).strip(), max_chars) or cap_snippet(text, max_chars)


async def highlight(query: str, text: str, qvec: Optional[list[float]] = None,
                    sentence_vectors: Optional[list[tuple[str, list[float]]]] = None,
                    max_sentences: int = 2, min_sim: float = _DEFAULT_MIN_SIM,
                    allow_embed: bool = True) -> dict:
    """Pick the 1–``max_sentences`` sentence(s) of ``text`` most relevant to ``query``.

    Returns ``{"snippet": str, "sentence_idx": int, "score": float, "on_topic": bool}``.
    ``snippet`` is the headline; the caller keeps the full ``text`` for "show full answer".
    Falls back to the full text when there is only one sentence or nothing scores on-topic —
    and in THAT case ``on_topic`` is False. Callers that treat a snippet as *evidence* must
    check it: match counted a YouTube transcript line ("Uh right so I don't know about the
    ripeness stage of these mangoes") as proof of four separate visual clues purely because
    the fallback always returns something. Never empty for non-empty text.

    ``qvec`` (the already-computed query embedding from hybrid retrieval) is reused when
    given to avoid a redundant embed; otherwise the query is embedded here.

    ``sentence_vectors`` (step 2) are a node's PRECOMPUTED ``(sentence_text, vector)`` pairs
    from ``sb_qa_sentences``. When supplied the per-sentence embed is skipped entirely — we
    cosine the stored vectors against ``qvec`` (still needs only the one query embed). When
    omitted we fall back to step-1 behaviour (embed the sentences at query time).
    """
    # Display cleaning: a featured snippet must read as prose, not scraped chrome — drop tags,
    # setext heading underlines (====/----), nav, so a messy grow body never surfaces as a wall of
    # "==== ---- Updated on… IST By … Prefer HTon Google". Cap so a break-less blob can't wall.
    text = clean_display(text)
    if not text:
        return {"snippet": "", "sentence_idx": 0, "score": 0.0, "on_topic": False}

    precomputed = bool(sentence_vectors)
    if precomputed:
        # Precomputed sentences were split from the STORED (tagged) body — clean each for display
        # (tags AND setext/nav; cleaning `text` alone doesn't touch these pre-split sentences).
        sentences = [clean_display(t) for t, _ in sentence_vectors]
        svecs = [v for _, v in sentence_vectors]
    else:
        sentences = split_sentences(text)
    if len(sentences) <= 1:
        # One sentence is the whole body — nothing was SELECTED for relevance, so this is a
        # display fallback, not evidence.
        return {"snippet": cap_snippet(text), "sentence_idx": 0, "score": 0.0, "on_topic": False}

    # Candidate sentences: PROSE-QUALITY and long enough to stand alone — skip nav crumbs, table/
    # rate rows and repeated boilerplate ('Conditions may apply, see below.') so the featured snippet
    # never surfaces scraped chrome when a real sentence exists. Fall back to length-only, then all,
    # so a thin body never yields an empty highlight.
    _seen: set = set()
    cand = []
    for i, s in enumerate(sentences):
        key = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
        if key in _seen:                       # drop repeated sentences from candidacy
            continue
        _seen.add(key)
        if _is_quality_sentence(s):
            cand.append(i)
    if not cand:
        cand = [i for i, s in enumerate(sentences) if len(s) >= _MIN_SENT_CHARS] or list(range(len(sentences)))

    embedded = True
    if not allow_embed and not precomputed:
        # HOT-PATH GUARD (allow_embed=False): a node without precomputed sentence vectors would need a
        # QUERY-TIME embed call — the viewer's result loop did up to 30 of these SERIALLY, which is where
        # its "2s to results" lived (and 60s+ tails when the embed provider's RPM cap hit retry backoff).
        # Lexical sentence-picking is instant and close enough for a snippet; the background sentence
        # indexer upgrades the node so the next search gets the vector path.
        scores = lexical_scores(query, sentences)
        embedded = False
    else:
        try:
            # Embed only what's missing: precomputed vectors + a supplied qvec need no SDK at all.
            if qvec is None or not precomputed:
                from clients import embeddings  # lazy: importable without the embed SDK
                if qvec is None:
                    qvec = await embeddings.embed_query(query)
                if not precomputed:
                    svecs = await embeddings.embed_documents(sentences)
            scores = [_cosine(qvec, sv) for sv in svecs]
        except Exception as e:
            logger.warning(f"highlight: embed failed ({e}); lexical fallback")
            scores = lexical_scores(query, sentences)
            embedded = False

    # Among the ON-TOPIC candidates (raw score ≥ floor), prefer the one that ANSWERS the question
    # (carries the number/date/entity the query asks for) over a same-similarity question-echo — the
    # difference between our old snippet and a Google featured snippet. Floor stays on RAW cosine so
    # an off-topic number line can't win; if nothing is on-topic we fall through to the paragraph bail.
    qtype = _query_answer_type(query)
    on_topic = [i for i in cand if (scores[i] >= min_sim if embedded else scores[i] > 0)]
    if on_topic:
        _smax = max(scores[i] for i in on_topic) or 1.0   # normalize so the bonus is scale-independent
        best_i = max(on_topic, key=lambda i: scores[i] / _smax
                     + _answer_bonus(qtype, sentences[i]) - _echo_penalty(sentences[i]))
    else:
        best_i = max(cand, key=lambda i: scores[i])
    best = scores[best_i]
    # Don't surface a misleading out-of-context sentence: if nothing is clearly on-topic,
    # show the whole paragraph instead (embed: below cosine threshold; lexical: zero overlap).
    if (embedded and best < min_sim) or (not embedded and best <= 0):
        return {"snippet": cap_snippet(text), "sentence_idx": 0,
                "score": float(best), "on_topic": False}

    snippet = _assemble(sentences, scores, best_i, max_sentences)
    return {"snippet": cap_snippet(snippet or text), "sentence_idx": best_i,
            "score": float(best), "on_topic": True}


_WORD_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)   # word-like tokens (≥2 letters, unicode-aware)

# DATE-ANCHORED DATA LINES (2026-07-22, "tomorrow ottawa weather" postmortem): forecast tables,
# scorelines and price rows are digit-dense — the prose gates below correctly reject them as
# table junk, but a line that carries its OWN calendar anchor ("Wed Jul 23 29° / 17°
# Thunderstorms") is exactly the evidence a date-targeted query needs, and dropping it left the
# answer composer with prose-only excerpts that honestly couldn't answer "tomorrow". A weekday/
# month-day/ISO token + digits + some letters = dated data, not chrome. Sector-agnostic
# (calendar tokens + typography only).
_DATE_ANCHOR = re.compile(
    r"(?i)\b(?:mon|tue|wed|thu|fri|sat|sun)(?:day|sday|nesday|rsday|urday)?\b"
    r"|\b" + _MONR + r"[a-z.]*\s+\d{1,2}\b"
    r"|\b\d{1,2}\s+" + _MONR + r"[a-z.]*\b"
    r"|\b\d{4}-\d{2}-\d{2}\b")


def _is_dated_data_line(s: str) -> bool:
    """A line/sentence that is dated data (calendar token + ≥2 digits + real words) — keep it
    through the digit-ratio gates; it answers date-targeted queries."""
    if not _DATE_ANCHOR.search(s):
        return False
    if sum(ch.isdigit() for ch in s) < 2:
        return False
    return len(_WORD_RE.findall(s)) >= 2


def data_lines(text: str, body: str = "", max_lines: int = 4, max_chars: int = 420) -> str:
    """Extract up to ``max_lines`` DATED data lines from ``text`` (see _is_dated_data_line) that
    are not already present in ``body`` — used at grow time to append the forecast-table/score/
    price rows that query_excerpt's prose ranking would otherwise drop. Zero-LLM, zero-embed."""
    if not text:
        return ""
    out: list[str] = []
    total = 0
    seen = (body or "").lower()
    for raw_line in re.split(r"[\n\r]+", text):
        line = re.sub(r"\s+", " ", strip_markdown(raw_line)).strip(" |•·-")
        if not (25 <= len(line) <= 220) or not _is_dated_data_line(line):
            continue
        if _is_boiler_sentence(line) or line.lower() in seen:
            continue
        out.append(line)
        seen += " " + line.lower()
        total += len(line) + 1
        if len(out) >= max_lines or total >= max_chars:
            break
    return " · ".join(out)


def _is_quality_sentence(s: str) -> bool:
    """Reject non-prose fragments so the synthesis reads like an answer, not scraped junk.
    Filters out table/rate rows, heading labels, nav crumbs and number-dominated lines — the
    stuff a currency-converter or pricing page is full of (e.g. '1 CAD = 0.00000 LKR …',
    '# CAD/LKR Historical Data', '· · ·'). Surface-only + sector-agnostic."""
    s = (s or "").strip()
    if len(s) < _MIN_SENT_CHARS:
        return False
    words = _WORD_RE.findall(s)
    if _is_dated_data_line(s) and not _is_boiler_sentence(s):
        return True                           # dated data row (forecast/score/price with its own
                                              # calendar anchor) — evidence, not table chrome
    if len(words) < 5:                        # need a real clause, not a 1–2 word label/crumb
        return False
    n = len(s)
    letters = sum(ch.isalpha() for ch in s)
    digits = sum(ch.isdigit() for ch in s)
    if letters / n < 0.55:                    # mostly symbols/numbers → table or rate row
        return False
    if digits / n > 0.30:                     # price/rate/table line
        return False
    if _LONG_DIGIT_RUN.search(s):             # tracking/session/element ID → scraped chrome, not prose
        return False
    # Nav/menu chrome reads as a "sentence" of mostly-repeated UI words ("Home About Home About Menu
    # Menu Search Search"). A low DISTINCT-word ratio over a long token run is a menu, not a clause.
    # Only gate longer lines so a legitimately repetitive short sentence survives.
    if len(words) >= 10 and len({w.lower() for w in words}) / len(words) < 0.55:
        return False
    caps = sum(1 for w in words if w[:1].isupper())
    # Title-case HEADING/label (short + mostly capitalized) → not prose. But only gate SHORT lines:
    # longer proper-noun-dense content (sports fixtures "Norway vs. France (Foxborough) …", roster/
    # place/name lists) is legitimately informative and would otherwise be wrongly excluded → empty
    # answers on exactly the queries that want it. Sector-agnostic (length + caps only, no topic rules).
    if caps / len(words) > 0.65 and len(words) < 9:
        return False
    # Byline/widget blob: page chrome without sentence-enders splits as ONE long "sentence"
    # ("Advertisement … By <author> Follow Set As Preferred Source …") and reads as prose to every
    # gate above. Two DISTINCT widget markers → chrome (one alone is fine — real prose says
    # "the advertisement ran" or "follow the money"). Verified live in a stitched featured answer.
    _wm = {m.group(0).lower() for m in _WIDGET_MARK.finditer(s)}
    if len(_wm) >= 2:
        return False
    if _is_boiler_sentence(s):                # browser-compat / lead-gen / widget boilerplate
        return False
    return True


# High-precision widget/byline strings — UI vocabulary, never sector terms. Run-4 P1c extended
# the list with repo-host and booking-widget chrome (anchored forms only: "fork 123" / "adults: 2"
# are UI badges; bare "fork"/"adults" stay legal prose so recipes and travel copy never trip it).
_WIDGET_MARK = re.compile(
    r"\b(advertisement|sponsored content|set as preferred source|follow us|sign (in|up)|"
    r"subscribe( now| today)?|newsletter|read (more|next)|click here|all rights reserved|"
    r"has written more than [\d,]+ articles|"
    r"notification settings|fork \d[\d.,]*k?|star(?:red)? [\d.,]+k?|watch(?:ing)? \d[\d.,]*k?|"
    r"branches tags|\d[\d,]* commits?\b|pull requests|go to file|open more actions|"
    r"folders and files|last commit (message|date)|"
    r"check availability|select dates|guests? \d|adults?: ?\d|child(?:'s|ren's)? age|book now|"
    r"view all photos|show (more|less)|skip to (main )?content|accept (all )?cookies|"
    r"cookie (policy|settings|preferences)|sort by|"
    # search-engine / app nav chrome (scraped Google/SERP UI leaks in as a "sentence":
    # "…Search Clear search Close search Google apps Main menu … Search settings"). Anchored phrases
    # only — bare "search"/"menu"/"apps" stay legal prose; ≥2 of these still required to reject.
    r"main menu|google apps|clear search|close search|search settings|search tools|web history|"
    r"keyboard shortcuts?|sign out|skip to navigation|app menu|search help)\b", re.I)

# A long unbroken digit run is a tracking/session/element ID, never prose — a real large number is
# comma-grouped ("8,500,000,000"). 12+ contiguous digits ⇒ chrome (e.g. "…Main menu 7520649278672503740 true").
_LONG_DIGIT_RUN = re.compile(r"\b\d{12,}\b")


# --- answer-bearing sentence selection (Google-style featured snippet, ZERO-LLM) --------------
# The most query-SIMILAR sentence is often the one that ECHOES the question ("How many searches does
# a person make?") rather than the one that ANSWERS it ("The average person runs 3–4 searches a
# day."). Google features the answer. We classify the question's expected answer TYPE from surface
# cues (no topic words, no model) and give the matching sentence a small additive bonus — enough to
# beat a same-similarity echo, never enough to pull an OFF-topic line past the raw-cosine floor.
# Sector-agnostic: pattern shapes only (numbers/units, dates, definitional verbs, capitalized names).
_Q_NUM = re.compile(r"\b(how (?:much|many|long|old|far|often|tall|big|fast|heavy)|average|percentage|"
                    r"percent|number of|count of|rate of|ratio|what (?:is|was|are) the "
                    r"(?:cost|price|number|average|percentage|rate|amount))\b", re.I)
_Q_WHEN = re.compile(r"\b(when|what year|what date|how long ago|since when|what time)\b", re.I)
_Q_WHO = re.compile(r"\b(who|whom|which (?:person|company|team|country|brand|player|author))\b", re.I)
_Q_DEF = re.compile(r"^\s*(what|what'?s|define|definition of|meaning of)\b", re.I)

_S_NUMUNIT = re.compile(r"\b\d[\d,.]*\s?(?:%|percent|billion|million|thousand|k|hours?|minutes?|mins?|"
                        r"days?|weeks?|months?|years?|times|searches|queries|dollars?|usd)\b|[$€£]\s?\d", re.I)
_S_DATE = re.compile(r"\b(?:19|20)\d{2}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d", re.I)
_S_DEFVERB = re.compile(r"\b(?:is|are|was|were|refers? to|defined as|means|describes)\b", re.I)


def _query_answer_type(q: str) -> str:
    """Cheap surface classification of the answer a question wants: num | when | def | who | generic."""
    q = (q or "").strip()
    if _Q_NUM.search(q):
        return "num"
    if _Q_WHEN.search(q):
        return "when"
    if _Q_DEF.search(q):
        return "def"
    if _Q_WHO.search(q):
        return "who"
    return "generic"


def _answer_bonus(qtype: str, sent: str) -> float:
    """Small additive bump when ``sent`` carries the answer token-type ``qtype`` implies. Deliberately
    GENTLE — a TIE-BREAKER between similarly-relevant sentences, never enough to override a clear
    relevance (cosine) winner. (A stronger bonus wrongly promoted a big off-answer number — 'Google
    does 8.5 billion searches/day' — over the actually-relevant 'the average person makes 3-4 a day'
    for a per-person query. Relevance must lead; the bump only nudges near-ties.) No negative
    penalties: a number-less sentence can still be the right answer (spelled-out numbers, ratios)."""
    s = sent or ""
    if qtype == "num":
        return 0.04 if _S_NUMUNIT.search(s) else 0.0
    if qtype == "when":
        return 0.05 if _S_DATE.search(s) else 0.0
    if qtype == "def":
        # "X is/means <definition>" shape: a definitional verb EARLY (subject-verb-definition), not
        # buried at the end of an indirect question ("teams ask what X is", caught by _echo_penalty).
        first = " ".join(s.split()[:7])
        return 0.06 if _S_DEFVERB.search(first) else 0.0
    return 0.0                                    # 'who' is too noisy to nudge — rely on relevance


_INDIRECT_Q = re.compile(r"\b(?:asks?|asked|asking|wonder(?:s|ed|ing)?|curious|question of|"
                         r"want to know|explains?|explained|explaining) (?:what|how|why|whether|if|when|who)\b", re.I)


def _echo_penalty(sent: str) -> float:
    """Demote sentences that RESTATE the question instead of answering it (Google never features the
    question back at you): a direct question (ends with '?') hard, an indirect question ('teams ask
    what X is', 'people wonder how many …') moderately. Decisive vs the answer bonus but not infinite,
    so an echo is still a last resort if nothing else is on-topic. Applied to scores normalized to
    [0,1] within the candidate set, so it's scale-independent."""
    st = (sent or "").rstrip()
    if st.endswith("?"):
        return 0.5
    if _INDIRECT_Q.search(st):
        return 0.3
    return 0.0


def _best_sentence(query: str, text: str, qvec: Optional[list[float]],
                   sentence_vectors: Optional[list[tuple[str, list[float]]]]) -> tuple[float, str]:
    """The most query-relevant CLEAN, prose-quality sentence of ``text`` and its relevance score.
    Pure extractive (cosine on precomputed vectors when given, else lexical overlap) — NO generative
    call. Candidates are tried best-score-first; each is markdown-cleaned (``clean_quote``) and must
    pass ``_is_quality_sentence`` (so table rows / headings / number lines are skipped). Returns the
    cleaned sentence, or (0.0, "") when nothing on-topic is also presentable."""
    text = (text or "").strip()
    if not text:
        return 0.0, ""
    if sentence_vectors:
        sentences = [t for t, _ in sentence_vectors]
        svecs: Optional[list[list[float]]] = [v for _, v in sentence_vectors]
    else:
        # Strip markdown GLOBALLY first, else markers like '*Western' / '### Heading' stop the splitter
        # from breaking and a giant multi-sentence blob (with junk) gets returned as one "sentence".
        sentences = split_sentences(strip_markdown(text))
        svecs = None
    if not sentences:
        return 0.0, ""
    embedded = bool(qvec and svecs)
    if embedded:
        scores = [_cosine(qvec, v) for v in svecs]  # type: ignore[arg-type]
    else:
        scores = lexical_scores(query, sentences)
    floor = _DEFAULT_MIN_SIM if embedded else 0.0
    qtype = _query_answer_type(query)
    # On-topic candidates (raw score ≥ floor), ranked by ANSWER-adjusted score so an answer-bearing
    # sentence (the number/date/entity the question asks for) beats a same-similarity question-echo.
    # The on-topic gate stays on RAW score so an off-topic number line can't be pulled in.
    on_topic = [i for i in range(len(sentences))
                if (scores[i] >= floor if embedded else scores[i] > 0)]
    _smax = max((scores[i] for i in on_topic), default=1.0) or 1.0   # normalize → scale-independent bonus
    ranked = sorted(on_topic, key=lambda i: scores[i] / _smax
                    + _answer_bonus(qtype, sentences[i]) - _echo_penalty(sentences[i]), reverse=True)
    for i in ranked:
        sc = scores[i]
        cleaned = strip_markdown(sentences[i])
        # A stored "sentence" can actually be a multi-sentence blob (older backfills split markdown-
        # glued text as one chunk). Re-split and pick the single best quality sub-sentence so the
        # synthesis returns ONE clean sentence per source, not a paragraph.
        subs = split_sentences(cleaned)
        if len(subs) <= 1:
            if _is_quality_sentence(cleaned):
                return float(sc), cleaned
            continue
        # Prefer the answer-bearing sub-sentence, not merely the most lexically similar one.
        lex = lexical_scores(query, subs)
        _lmax = max(lex, default=1.0) or 1.0
        for k in sorted(range(len(subs)), key=lambda j: lex[j] / _lmax
                        + _answer_bonus(qtype, subs[j]) - _echo_penalty(subs[j]), reverse=True):
            if _is_quality_sentence(subs[k]):
                return float(sc), subs[k]
    return 0.0, ""


def compose_extractive(query: str, sources: list[dict], qvec: Optional[list[float]] = None,
                       max_sources: int = 3, target_dates: Optional[set] = None,
                       respect_order: bool = False) -> dict:
    """ZERO-LLM 'featured answer' for the FREE tier — a synthesis built by EXTRACTION, not generation.

    For each source pick its single most query-relevant sentence (precomputed sentence vectors when
    available, lexical overlap otherwise — never any generative/LLM call, so it costs us nothing),
    rank sources by that sentence's relevance, drop near-duplicate sentences, and stitch the top few
    into a short composite answer with per-source citations. Reuses the already-computed query vector,
    so the only possible spend (one query embed) is shared with the search that's already running.

    ``sources`` items: {qa_id, label, source_link, answer|context, sentence_vectors?}.
    Returns {answer, citations:[{id,label,source_link}], extractive: True} or {} if nothing on-topic.
    """
    dy = min(target_dates).year if target_dates else 0
    scored: list[tuple[int, float, str, dict]] = []
    for idx, s in enumerate(sources):
        text = (s.get("answer") or s.get("context") or "")
        score, sent = _best_sentence(query, text, qvec, s.get("sentence_vectors"))
        if sent:
            rel = _date_relevance(sent, target_dates, dy)
            if rel < 0:                          # best sentence is about a DIFFERENT date → skip source
                continue
            scored.append((rel, (-idx if respect_order else score), sent, s))
    if not scored:
        return {}
    # respect_order=True: the CALLER already ranked sources (e.g. content-date recency for an event
    # query) — keep that order and use each source's best sentence. Default: pure sentence relevance,
    # which is right for factual lookups but hands an event answer to whichever stale HEADLINE
    # restates the query (verified live: a Dec-2024 title beat July-2026 reporting on raw cosine).
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)   # date-matching first, then order/relevance
    parts: list[str] = []
    cites: list[dict] = []
    seen: list[set] = []
    lead_words: set = set()
    for _rel, _score, sent, s in scored:
        words = _content_words(sent)
        # skip a sentence that mostly repeats one already included (>60% word overlap)
        if any(words and len(words & k) / len(words) > 0.6 for k in seen):
            continue
        # COHERENCE GATE (FIX): only stitch a follow-on sentence on the SAME topic as the lead (shares
        # ≥1/3 of its content words). Cross-topic sentences — a different match, an unrelated betting
        # line — would read as one garbled answer; for those the cards carry the rest. The lead (highest-
        # scoring sentence) is always kept; this only stops unrelated facts being glued onto it.
        # respect_order relaxes the bar to ANY content-word overlap: the caller curated these sources
        # (event query, distinct fresh sources, each sentence already query-picked), and the strict
        # lead-overlap test left one-sentence answers — different outlets narrate the same event with
        # different vocabulary. The near-duplicate skip above still applies.
        if parts:
            _bar = 0.0 if respect_order else 0.34
            if not (words and lead_words and len(words & lead_words) / max(1, len(words)) > _bar):
                continue
        else:
            lead_words = words
        seen.append(words)
        parts.append(sent)
        _c = {"id": s.get("qa_id"), "label": s.get("label"), "source_link": s.get("source_link")}
        if s.get("date"):
            _c["date"] = s["date"]        # content date (Google-style) when the source carries one
        cites.append(_c)
        if len(parts) >= max_sources:
            break
    answer = " ".join(parts).strip()
    if not answer:
        return {}
    return {"answer": answer, "citations": cites, "extractive": True}


# Universal list/enumeration signals — sector-agnostic (no topic words like "fixtures"/"schedule").
_LIST_RE = re.compile(r"\b(list|all|every|each|enumerate|rundown)\b", re.I)


def is_list_query(q: str) -> bool:
    """True for 'list the X' / 'all the Y' / 'what are the …' style queries where the user wants
    MANY items, not one sentence. Surface-only, sector-agnostic."""
    ql = (q or "").strip().lower()
    return bool(_LIST_RE.search(ql)) or ql.startswith(("list ", "show me the ", "what are the ", "which "))


def compose_list(query: str, sources: list[dict], qvec: Optional[list[float]] = None,
                 max_items: int = 8, target_dates: Optional[set] = None) -> dict:
    """ZERO-LLM list answer: AGGREGATE on-topic, quality sentences across the (relevance-ranked)
    sources into a multi-line bulleted list — for 'list the matches / all the X' queries where one
    sentence isn't an answer. When ``target_dates`` is given (a resolved query window), lines about a
    DIFFERENT date are dropped and lines about the target date are listed FIRST (so 'matches tomorrow'
    shows tomorrow's, not today's). Deduped, capped at max_items. Returns {} when there's no real list."""
    if not sources:
        return {}
    dy = min(target_dates).year if target_dates else 0
    kept: list[tuple] = []                       # (date_rel, text, source)
    seen: set = set()
    for s in sources:                            # caller passes sources in relevance order
        sv = s.get("sentence_vectors")
        raw_sentences = [t for t, _ in sv] if sv else split_sentences(strip_markdown(s.get("answer") or ""))
        for raw in raw_sentences:
            for sub in split_sentences(strip_markdown(raw)):    # a stored "sentence" may itself be multi
                sub = sub.strip()
                key = " ".join(sorted(_content_words(sub)))
                if not key or key in seen or not _is_quality_sentence(sub):
                    continue
                rel = _date_relevance(sub, target_dates, dy)
                if rel < 0:                       # mentions ONLY other dates → not what was asked
                    continue
                seen.add(key)
                kept.append((rel, sub[:200], s))
    if not kept:
        return {}
    kept.sort(key=lambda x: -x[0])               # stable: date-matching lines first, discovery order within
    items: list[str] = []
    cites: list[dict] = []
    cited: set = set()
    for _rel, text, s in kept[:max_items]:
        items.append(text)
        if s.get("qa_id") not in cited:
            cited.add(s.get("qa_id"))
            cites.append({"id": s.get("qa_id"), "label": s.get("label"), "source_link": s.get("source_link")})
    if len(items) < 2:                           # not actually a list → let the single-sentence path handle it
        return {}
    answer = "\n".join("• " + it for it in items)
    return {"answer": answer, "citations": cites[:4], "extractive": True, "list": True}
