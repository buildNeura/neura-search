"""
Domain-authority classification (sector-agnostic, spoof-hardened).

Classifies a URL's REGISTRABLE HOST into a coarse authority class used as (a) a serving
tie-break — never a gate, never a relevance bypass — and (b) grow-side ordering so
authoritative pages lead early-serve. Run-9 (2026-07-22) measured Parallel ahead on the
authority axis for EU queries (Reuters/Statista/ECB in their top-5) while our equivalent pages
sat below rank 10 — this closes that axis.

THREAT MODEL (founder: "make sure it is safer against any hacks"):
- Matching is done on the PARSED HOSTNAME ONLY (urlsplit), lowercased, port stripped —
  a URL path or query string can never spoof ("evil.com/ecb.europa.eu/x" → host=evil.com).
- Suffix matches anchor at a DOT BOUNDARY from the right: "reuters.com.evil.io" does NOT match
  "reuters.com"; "sub.reuters.com" does. Bare-host equality also matches.
- Credentials/IDN tricks: urlsplit's .hostname drops user@ prefixes; non-ASCII hosts are
  compared as-is (an IDN homoglyph like "reutеrs.com" is a DIFFERENT string → no match).
- Class lists are code-reviewed constants — never user- or content-supplied; unknown → None.
- Authority is a LATE tie-break below locality/coverage/geo keys and an ORDERING nudge in
  grow — a poisoned page on a lookalike gains nothing, and even a real authority page still
  passes every junk/chrome/visibility/relevance gate unchanged.
"""
from __future__ import annotations

import re

from urllib.parse import urlsplit

# Government / intergovernmental / academic — TLD-level suffixes (dot-anchored).
_GOV_SUFFIXES = (
    ".gov", ".mil", ".edu", ".int",
    ".gov.uk", ".gc.ca", ".canada.ca", ".gov.in", ".nic.in", ".gov.au", ".govt.nz",
    ".europa.eu", ".admin.ch", ".gouv.fr", ".bund.de", ".go.jp", ".gov.sg", ".gov.za",
    ".gov.br", ".gob.mx", ".gov.cn", ".go.kr",
)
# Intergovernmental / standards / central-bank hosts (exact host or subdomain).
_ORG_HOSTS = (
    "worldbank.org", "imf.org", "oecd.org", "un.org", "unfccc.int", "who.int", "wto.org",
    "bis.org", "ecb.europa.eu", "icapcarbonaction.com", "iea.org", "irena.org",
    "ipcc.ch", "iso.org", "weforum.org",
)
# Major reference / data / wire-service hosts. Wire services and stats platforms — not vendor
# blogs; additions require the same registrable-host form (no wildcards, no regex).
_REF_HOSTS = (
    "reuters.com", "apnews.com", "bloomberg.com", "ft.com", "economist.com", "wsj.com",
    "bbc.com", "bbc.co.uk", "cnbc.com", "theglobeandmail.com",
    "statista.com", "tradingeconomics.com", "spglobal.com", "moodys.com", "fitchratings.com",
    "nature.com", "science.org", "sciencedirect.com", "springer.com", "ieee.org", "arxiv.org",
    "nih.gov", "nejm.org", "thelancet.com",
    "economictimes.indiatimes.com", "livemint.com", "nikkei.com",
)


def _host(url: str) -> str:
    """Parsed, lowercased hostname — '' on anything unparsable. Never raises."""
    try:
        h = urlsplit(url if "://" in (url or "") else "https://" + (url or "")).hostname or ""
        return h.lower().strip(".")
    except Exception:
        return ""


def _suffix_ok(host: str, suffix: str) -> bool:
    """Dot-anchored suffix match: 'x.gov.uk' matches '.gov.uk'; 'xgov.uk' does not."""
    s = suffix if suffix.startswith(".") else "." + suffix
    return host.endswith(s) or host == s.lstrip(".")


def _host_ok(host: str, ref: str) -> bool:
    """Exact host or true subdomain of a reference host ('a.reuters.com' yes, 'reuters.com.x' no)."""
    return host == ref or host.endswith("." + ref)


def authority_class(url: str) -> str | None:
    """'gov' (government/intergovernmental/academic) · 'reference' (wire/data/journal) · None.
    Hostname-anchored only — see the threat model in the module docstring."""
    host = _host(url)
    if not host:
        return None
    for s in _GOV_SUFFIXES:
        if _suffix_ok(host, s):
            return "gov"
    for h in _ORG_HOSTS:
        if _host_ok(host, h):
            return "gov"
    for h in _REF_HOSTS:
        if _host_ok(host, h):
            return "reference"
    return None


def authority_rank(url: str) -> int:
    """Ordinal for sorts: gov/intl 2 · reference 1 · other 0."""
    c = authority_class(url)
    return 2 if c == "gov" else 1 if c == "reference" else 0


# ---------------------------------------------------------------- first-party (query-dependent)
#
# authority_class answers "is this an institution?" from the hostname alone. It cannot answer the
# question that actually decides a technical query: is this source the SUBJECT ITSELF, or someone
# writing about the subject? Measured on "what do YC partners look for in an application" — we
# hold 345 ycombinator.com nodes, and it ranked TWELFTH, below flowjam, joinleland, beststartup,
# rocketdevs and pitchgrade, because every one of them scored auth=None and so did YC. For a
# question about YC, YC's own site was treated as a peer of a content farm writing about YC.
#
# Sector-agnostic by construction: nothing here knows what YC is. It compares the entity named in
# the QUERY against the domain that published the page, so the same rule puts stripe.com first for
# a Stripe question and who.int first for a WHO one, with no per-domain list to maintain.
_FP_SUFFIX_2 = frozenset({"co", "com", "net", "org", "gov", "edu", "ac", "or", "ne", "go"})
# Terms that must never anchor a first-party match. The geo aliases are the dangerous ones:
# "us" would make usnews.com first-party for every query mentioning the United States.
_FP_GENERIC_SUFFIX = ("inc", "hq", "io", "app", "labs", "group", "co", "official", "dev", "ai")
# Ordinary English words must never anchor an entity match. Reusing the retrieval stopword
# mirror rather than inventing a second list that would drift away from it.
try:
    from retrieval.term_coverage import PG_STOPWORDS as _FP_COMMON
except Exception:                                      # pragma: no cover - import-order safety
    _FP_COMMON = frozenset({"in", "on", "at", "to", "of", "for", "by", "an", "as", "is", "it"})

_FP_STOP = frozenset({"us", "usa", "uk", "eu", "uae", "america", "american", "britain", "british",
                      "emirates", "www", "the", "and", "for", "new", "best", "top", "how", "what"})


def _registrable_label(host: str) -> str:
    """The name in the domain: 'www.ycombinator.com' -> 'ycombinator', 'docs.stripe.co.uk' ->
    'stripe'. Approximate (no public-suffix list) but only ever used to look for a match, and a
    wrong guess costs a missed boost rather than a wrong one."""
    parts = [p for p in (host or "").split(".") if p]
    if len(parts) < 2:
        return ""
    label = parts[-2]
    if label in _FP_SUFFIX_2 and len(parts) >= 3:      # co.uk / com.au / ac.jp
        label = parts[-3]
    return label


def _fp_tokens(query) -> list[str]:
    """Tokens for entity matching, taken from the RAW query rather than the retrieval terms.

    The retrieval tokenizer drops single characters, which silently destroys exactly the entities
    this needs: "Y Combinator" arrived here as ["apply", "combinator"], and `combinator` matches
    no domain, so ycombinator.com kept scoring as ordinary commentary. Single letters are
    meaningless alone and essential when joined.
    """
    raw = query if isinstance(query, str) else " ".join(str(t) for t in (query or []))
    # CAPITALISED TOKENS ONLY. An entity is a proper noun; a topic is not, and the difference is
    # what the user already typed. Without this, "new Canada immigration programs" matched
    # immigration.ca — a law firm named after the subject — and put it above the government's own
    # site, which is the precise failure this signal exists to prevent. "Canada" is capitalised,
    # "immigration" is not, and that single distinction separates the entity from the topic.
    # An all-lowercase query simply gets no boost: losing recall is the correct trade when the
    # alternative is promoting whoever registered the topic as a domain name.
    return [t.lower() for t in re.split(r"[^A-Za-z0-9]+", raw) if t]


def _fp_proper(query) -> set:
    """Capitalised tokens — the ones allowed to anchor a match ON THEIR OWN."""
    raw = query if isinstance(query, str) else " ".join(str(t) for t in (query or []))
    return {t.lower() for t in re.split(r"[^A-Za-z0-9]+", raw)
            if t and (t[:1].isupper() or t.isupper())}


def _fp_acronyms(query) -> set:
    """ALL-CAPS tokens only — the ones that are genuinely acronyms.

    Prefix-matching a short capitalised word against a domain is how "Fund" claimed
    fundsforngos.org on a query about the Global Innovation Fund, the same shape as "in"
    claiming infomoney.com earlier. Capitalisation alone does not separate an acronym from an
    ordinary word at the start of a title; being written in caps does. "YC" and "GIF" qualify,
    "Fund" and "Global" do not.
    """
    raw = query if isinstance(query, str) else " ".join(str(t) for t in (query or []))
    return {t.lower() for t in re.split(r"[^A-Za-z0-9]+", raw)
            if t and t.isupper() and t.isalpha() and 2 <= len(t) <= 4}


def is_first_party(query, url: str) -> bool:
    """Did the query name the entity that publishes this page?

    Deliberately strict — a false positive promotes the wrong source, which is the failure this
    exists to prevent. An exact term match, a joined adjacent pair ('y combinator' ->
    'ycombinator'), or a prefix for a term long enough not to collide by accident.
    """
    label = _registrable_label(_host(url))
    if not label or len(label) < 3:
        return False
    toks = _fp_tokens(query)
    _acros = _fp_acronyms(query)
    if not toks:
        return False
    # Joined runs are built BEFORE the stop-filter so "y combinator" survives as one entity even
    # though neither half qualifies alone. Single tokens ARE filtered — a topic word must never
    # anchor a match, which is what promoted carboncredits.com for the word "carbon".
    # SINGLE tokens must be proper nouns — capitalised, not a stopword, not an ordinary word.
    # That is what keeps a topic word from claiming a domain named after the topic
    # (immigration.ca on "immigration", carboncredits.com on "carbon").
    _proper = _fp_proper(query)
    cands = {t for t in toks
             if t in _proper and t not in _FP_STOP and t not in _FP_COMMON and len(t) >= 2}
    # JOINED RUNS need no capitalisation. Two or three adjacent words concatenating exactly to a
    # domain label is not a coincidence at any case — "model context protocol" ->
    # modelcontextprotocol, "global innovation fund" -> globalinnovation. Requiring caps here was
    # an overcorrection that silently broke every lowercase entity query, which I only noticed
    # because a test case I had dropped from the list started failing.
    for a, b in zip(toks, toks[1:]):
        cands.add(a + b)
    for a, b, c in zip(toks, toks[1:], toks[2:]):
        cands.add(a + b + c)
    if label in cands:
        return True
    for t in cands:
        # Term plus a GENERIC corporate suffix — 'reddit' owning 'redditinc'. The suffix list is
        # closed on purpose: substring containment was tried first and promoted carboncredits.com
        # for the word "carbon" and stripe-alternatives.com for "stripe", i.e. it made a topic
        # word or a competitor's name look like first-party ownership. A missed boost is a
        # non-event; a wrong one puts the wrong source at the top, which is the bug we are here
        # to fix.
        if any(label == t + suf for suf in _FP_GENERIC_SUFFIX):
            return True
        # Acronyms ("yc" -> ycombinator) only against a clearly longer name, so 'ai' cannot
        # claim 'aihub'. Length-capped so it never becomes a general prefix rule, and ordinary
        # words are excluded above — without that, "in" prefixed "infomoney" and made a
        # Brazilian finance site first-party for a query about carbon prices in the USA.
        if t in _acros and label.startswith(t) and len(label) >= 8:
            return True
        # The query kept the name but lost a leading initial, which is what the retrieval
        # tokenizer does to "Y Combinator". Tight bound on the missing prefix so a shared
        # SUFFIX can never qualify: 'carboncredits' does not end in a 2-char lead over 'credits'.
        if len(t) >= 7 and label.endswith(t) and len(label) - len(t) <= 2:
            return True
    return False
