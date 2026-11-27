"""
Entity resolution for result de-duplication (sector-agnostic, conservative, spoof-hardened).

Collapses result nodes that refer to the SAME real-world entity (a business, a product) into one
representative plus its `variants`, so the panel shows DISTINCT things instead of near-duplicate
rows (e.g. a mall directory's `…/studs-nose-piercing` and `…/stud-nose-piercing` doorway pages,
or one shop indexed under two paths). The representative is the highest-quality member; the graph
still keeps every node (never hide neighbours) — only the panel/API list collapses.

DESIGN = SAFETY. Wrong merges HIDE real results, so this ONLY folds a site's OWN near-duplicate
pages — never anything cross-host:
  • SAME registrable host → merge when the normalized labels are near-identical (token Jaccard
    ≥ SAME_HOST_J, with light plural-folding so 'studs' == 'stud'). A mall directory's
    '…/studs-nose-piercing' and '…/stud-nose-piercing' fold into one; its '…/nose-ring-gold'
    (a genuinely different listing) stays separate.
  • CROSS host → NEVER merged. The same business on its own site + a Yelp listing stay as
    separate results (good for source diversity), and — critically — a spam site can never
    collapse/hide a competitor by cloning its name onto a lookalike host.

SECURITY ("safe against any hacks"):
  - Inputs are TRUSTED node fields — label + source/registrable host. NOT the caller's query, so
    a search string can't force or block a merge.
  - Merges are SAME-HOST ONLY → an attacker can only ever fold their OWN site's rows; they can
    never touch a competitor's result on another host. This closes the "lookalike host hijacks
    the representative slot" hole entirely (there is no cross-host path).
  - Bounded O(n²) over the ranked pool (≤ ~100), pure string ops; no regex over unbounded input.
  - A guard floor keeps the panel from over-collapsing (never fewer than MIN_KEEP representatives
    when that many distinct hosts exist).
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit

SAME_HOST_J = 0.70        # token-Jaccard threshold to fold two same-host labels
MIN_KEEP = 3              # never collapse the panel below this many reps when hosts allow it

# Location / generic chrome stripped before comparing business identities. Sector-agnostic:
# geography + listing words only, never sector terms.
_LOC_TAIL = re.compile(r"\b(in|near|at)\b.*$", re.I)          # "… in Ottawa, ON" / "… near me"
_GENERIC = frozenset({
    "the", "and", "of", "for", "a", "an", "in", "on", "at", "to",
    "shop", "shops", "store", "stores", "best", "top", "near", "me", "buy", "sell",
    "official", "site", "website", "home", "page", "ltd", "inc", "llc", "co", "company",
    "on", "ontario", "canada", "usa", "uk",
})
_WORD = re.compile(r"[a-z0-9]+")


def _host(url: str) -> str:
    try:
        h = (urlsplit(url if "://" in (url or "") else "https://" + (url or "")).hostname or "").lower()
    except Exception:
        return ""
    parts = [p for p in h.strip(".").split(".") if p and p != "www"]
    # registrable label(s): drop a leading www; keep last two for a.b.com → "b.com"
    return ".".join(parts[-2:]) if len(parts) >= 2 else (parts[0] if parts else "")


# British→American spelling fold so a store indexed as "Jewellery"/"Jewelry", "Centre"/"Center",
# "Colour"/"Color" on its OWN site collapses. Suffix rules + a couple of irregulars. Applied to
# SAME-HOST comparison only — over-folding one site's pages is harmless; never cross-host.
_SPELL_IRREG = {"jewellery": "jewelry", "grey": "gray", "kerb": "curb"}


def _stem(w: str) -> str:
    """Light plural + British/American fold so a site's singular/plural/spelling near-dups match
    ('studs'→'stud', 'jewellery'→'jewelry', 'centre'→'center'). Conservative, sector-agnostic;
    SAME-HOST comparison only, where over-folding is harmless (one site's own pages)."""
    if w in _SPELL_IRREG:
        return _SPELL_IRREG[w]
    if len(w) >= 5:
        if w.endswith("tre"):                       # centre → center
            w = w[:-3] + "ter"
        elif w.endswith("our"):                     # colour → color, flavour → flavor
            w = w[:-3] + "or"
        elif w.endswith("ise"):                     # organise → organize
            w = w[:-3] + "ize"
    if len(w) >= 4 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]                                   # plural fold
    return w


def _norm_tokens(label: str) -> frozenset:
    """Identity token set of a label: lowercased, location tail removed, generic/chrome words
    dropped, light plural-folded. 'Studs Nose Piercing in Ottawa, ON' → {stud, nose, piercing}."""
    s = _LOC_TAIL.sub(" ", (label or "").lower())
    toks = {_stem(w) for w in _WORD.findall(s) if len(w) >= 2 and w not in _GENERIC}
    return frozenset(toks)


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b) if inter else 0.0


def _same_entity(la: str, ha: str, lb: str, hb: str) -> bool:
    """Do (label a, host a) and (label b, host b) refer to the same entity? SAME-HOST ONLY:
    near-identical labels on the same site. Cross-host is NEVER merged (safety — see module doc)."""
    if not (ha and hb and ha == hb):
        return False
    ta, tb = _norm_tokens(la), _norm_tokens(lb)
    if not ta or not tb:
        return False
    return _jaccard(ta, tb) >= SAME_HOST_J or ta <= tb or tb <= ta


def cluster(items: list) -> tuple:
    """items = ordered [{"id","label","url","quality"}]. Returns (reps, variants):
      reps     — the input order with each entity kept ONCE (its highest-quality member),
                 duplicates removed;
      variants — {rep_id: [{"id","label","url"}, …]} of the folded members.
    Order-stable; the representative takes the position of the cluster's FIRST-seen member so the
    ranking is preserved. Guard: if collapsing would drop below MIN_KEEP reps while ≥ MIN_KEEP
    distinct hosts exist, the collapse is skipped (returns everything) — never over-thin."""
    if len(items) < 2:
        return [it["id"] for it in items], {}
    norm = [(_norm_tokens(it.get("label") or ""), _host(it.get("url") or "")) for it in items]
    n = len(items)
    rep_of = list(range(n))                      # index → its cluster representative index
    for i in range(n):
        if rep_of[i] != i:
            continue
        for j in range(i + 1, n):
            if rep_of[j] != j:
                continue
            if _same_entity(items[i].get("label") or "", norm[i][1],
                            items[j].get("label") or "", norm[j][1]):
                rep_of[j] = i                    # fold j into i (i is earlier = higher-ranked)

    # Within each cluster, pick the highest-quality member as the shown representative, but keep
    # the cluster's earliest position.
    clusters: dict = {}
    for idx in range(n):
        root = rep_of[idx]
        while rep_of[root] != root:
            root = rep_of[root]
        clusters.setdefault(root, []).append(idx)

    reps_ordered: list = []
    variants: dict = {}
    for root in sorted(clusters, key=lambda r: r):          # earliest position first
        members = clusters[root]
        best = max(members, key=lambda m: float(items[m].get("quality") or 0.0))
        rep_id = items[best]["id"]
        reps_ordered.append(rep_id)
        others = [m for m in members if m != best]
        if others:
            variants[rep_id] = [{"id": items[m]["id"], "label": items[m].get("label"),
                                 "url": items[m].get("url")} for m in others]

    # Over-collapse guard: keep ≥ MIN_KEEP reps when that many distinct hosts exist.
    distinct_hosts = len({h for _, h in norm if h})
    if len(reps_ordered) < MIN_KEEP <= distinct_hosts:
        return [it["id"] for it in items], {}
    return reps_ordered, variants
