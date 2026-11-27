"""Search Brain MCP server (research tools) at POST /brain/mcp.

The transport (JSON-RPC over Streamable HTTP, auth before body) is mcp_transport.py; this
module is the tool catalogue and what each call does. Auth = OAuth 2.1 bearer
(dev_api/oauth.py); every tools/call is scope-checked, rate-limited (rps) and metered
(monthly cap) before dispatch. All reads are ZERO-LLM. `search` and
`extractive_answer` GROW from the live web on a miss/thin topic (same engine + per-tenant
caps as the workspace; grown pages become permanent nodes) — every other read is
cached-only; writes are explicit tools with their own quota.

Tool descriptions are the LLM-guidance layer and are deliberately SECTOR-AGNOSTIC — the
caller's LLM decides per query which facets/tools fit (universal-platform principle:
guidance lives in descriptions, never in per-domain code paths).
"""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Request, Response

import mcp_transport
from dev_api import limits, oauth as oauth_mod, tools as t

router = APIRouter(prefix="/brain", tags=["mcp"])

SERVER_INSTRUCTIONS = (
    # MODEL-FACING TEXT IS PRODUCT SURFACE, NOT ENGINEERING NOTES. Whatever is written here gets
    # repeated to the end user verbatim — a connector session was observed announcing "it grew
    # the topic from the web, so those pages are now cached in the brain", which is our
    # implementation narrated back to our own customer. It said that because the old copy
    # explained the mechanism in detail (crawl timing, per-account caps, archival, partitioning).
    # Rule: describe the CONTRACT the caller can rely on, never the machinery that delivers it.
    # No fetching, caching, crawling, indexing, storage or cost internals below this line.
    "Neura Search Brain: a research brain for AI agents — a knowledge graph your agent searches, "
    "matches against, verifies with, and analyses. You bring the reasoning; the brain brings "
    "retrieval, entity matching, graph context, original sources and a 28-widget statistical "
    "workbench. Nothing here interprets on your behalf: every payload is evidence for YOUR model "
    "to judge.\n\n"

    "WHEN TO USE THIS RATHER THAN A PLAIN WEB SEARCH. This is a retained, citable corpus, not a "
    "lookup. Prefer it when the answer should be (a) CITED to a stable node id you can retrieve "
    "again later — an ordinary web search is not reproducible, this is; (b) checked against what "
    "this workspace already knows, since its private material and public knowledge are ranked "
    "together in one pool no external engine can see; (c) VERIFIED rather than asserted — "
    "conflicts surfaces sources that contradict a claim, and every result carries a relevance "
    "score so you can tell a strong hit from a weak one. It answers new topics as readily as "
    "familiar ones, so you do not need to run a separate web search first. Use something else "
    "when you need what this cannot give: a real-time feed, a page behind a login, or a specific "
    "site you must read as-is right now.\n\n"

    "ROUTING. Direct question -> search (top_k caps the set; "
    "min_score raises the relevance bar; node_context opens the neighbourhood around any "
    "result). Identify something from clues — an image, a fault, a product, any entity -> FIRST "
    "extract 5-15 discrete facets yourself with your own model (which facets depend on the case: "
    "visual attributes, symptoms, specs, quotes, error messages), THEN call match with them. "
    "Read an original source in full -> get_source_raw. Treat a result set as data -> "
    "dataset_rows + analyze_dataset/analyze_widget (derive your own columns from dataset_rows "
    "and pass them back via `derived` to re-run the numeric engine on your coding). Verify -> "
    "conflicts + node_context. Store a confirmed conclusion -> contribute_node (link evidence "
    "via media_ids and confirmed matches via matched_node_ids so the case stays traversable); "
    "choose visibility 'public' or 'private'.\n\n"

    "HONESTY CONTRACT — the part that matters most. Results carry relevance scores, and a thin "
    "or absent answer is reported as such rather than dressed up. `matched: false` means the "
    "brain is not claiming an answer; an answer of null means nothing citable was found. "
    "Relay that plainly and use another source if you have one — never "
    "convert a miss into an assertion, and never present a low-scoring result as confirmation. "
    "When a match or search is thin, verify with conflicts/get_source_raw before concluding.\n\n"

    "CONFIDENCE AND CURRENCY ARE DIFFERENT AXES — check BOTH before you commit to an answer. "
    "`confidence` measures how well the sources match the question. It says NOTHING about "
    "whether they are still true. `evidence_recency` reports the dates behind the answer: "
    "newest_source, newest_age_days, and how many results carried no date at all. A high "
    "confidence over months-old sources is the most dangerous shape a result can take — it "
    "means well-supported AS OF THEN, and on anything that can be amended, superseded, repriced "
    "or repealed that is not the same as true now. When newest_age_days is large relative to how "
    "fast the subject moves, say so in your answer and tell the user to confirm against the "
    "issuing body. Judge that yourself per question: the brain reports the age, it does not "
    "presume which subjects decay quickly. To ACT on that rather than just warn about it, pass "
    "max_evidence_age_days — the brain then refetches when the newest source is older than your "
    "bar, instead of re-serving a well-covered answer that stopped being true. Being well "
    "covered is not the same as being current, and only you know which the question needs.\n\n"

    "OPERATING PROCEDURES. list_skills/get_skill load compiled, versioned playbooks (steps, "
    "decision rules, guardrails, citations, freshness) — load the skill BEFORE doing recurring "
    "company work, never violate its guardrails, and recompile via compile_skill when it reports "
    "itself stale. COMMUNITY. forum_threads/forum_thread browse the public and workspace Q&A "
    "forum (an accepted answer is the community's verified resolution); feed reads the "
    "workspace's chronological posts."
)

_IDS_SCHEMA = {"type": "array", "items": {"type": "string"}, "description": "node ids (qa_id)"}

TOOLS: list[dict] = [
    # ------------------------------------------------ reads
    # LISTED FIRST, DELIBERATELY. spy is the default lookup: most tool calls are "find the thing I
    # named", and answering those in ~50ms instead of ~4s is the difference between an agent loop
    # that feels usable and one that does not. `search` stays for the questions that need reading
    # and reasoning. The two descriptions have to draw that line unambiguously — when models pick
    # wrong between similar tools it is nearly always because the descriptions overlapped.
    {"name": "spy", "title": "Fast lookup of things you can name",
     "description": ("USE THIS FIRST when you know WHAT you are looking for — a product, company, "
                     "place, person, error message, standard, or any other named thing. Returns in "
                     "When the query has a selective term every result is guaranteed to CONTAIN it "
                     "you searched for: ask about toronto and nothing lacking 'toronto' comes back. "
                     "Returns records for you to read; it writes no answer and reasons across "
                     "nothing. "
                     "Strongest when the query names something. On broader questions it ranks by "
                     "meaning and reports in `guarantee` which terms it could guarantee — reach for "
                     "`search` when you want a composed answer rather than the records. "
                     "Results with indexed:false and no node_id are unverified live web previews, "
                     "not stored facts: treat them as leads and say so if you repeat them. That "
                     "call takes a few seconds instead of milliseconds, and the material is stored "
                     "as you read it, so the same lookup moments later is fast and citable."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "What to look up. Include the distinctive "
                                                    "name — those words must appear in every result."},
         "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
         "grow": {"type": "boolean", "default": True,
                  "description": "When nothing is stored, fetch live web previews from the web "
                                 "instead. false searches only stored material and may return nothing."},
     }, "required": ["query"], "additionalProperties": False}},
    {"name": "search", "title": "Research a question across web and workspace knowledge (cited, retained)",
     "description": ("Prefer this over a plain web search when the "
                     "answer should be citable to a stable id, checked against what this "
                     "workspace already knows, or verified against contradicting sources: it "
                     "ranks this workspace's private material together with public knowledge "
                     "in one pool, and covers new topics as readily as familiar ones. "
                     "Web-grade search over the knowledge graph — the SAME serving pipeline as the "
                     "workspace (coverage-first ranking, precision + freshness gates, URL dedup, "
                     "max 3 results per domain). Returns EVERY result above the relevance "
                     "threshold by default (workspace parity, bounded by your plan ceiling) — or "
                     "exactly top_k if you set it (pick 10/20/30/50/75/100). Each result carries a "
                     "query-matched snippet, extractive highlight, clean answer text, source link, "
                     "paragraph citation tag, and relevance score — you pick the answer from the "
                     "set. A topic it has not covered before is filled in during the call, so a "
                     "new question still returns grounded, cited results — that path is slower. "
                     "Set grow=false to skip it and answer only from what is already held. Use "
                     "max_context_tokens to cap the response payload."),
     "annotations": {"readOnlyHint": False},
     "inputSchema": {"type": "object", "required": ["query"], "properties": {
         "query": {"type": "string"},
         "top_k": {"type": "integer", "minimum": 1, "maximum": 100,
                   "description": ("optional result cap — pick 10/20/30/50/75/100. OMIT to get "
                                   "EVERY result above the relevance threshold (workspace "
                                   "default), bounded by your plan's ceiling. Smaller = faster.")},
         "min_results": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10,
                         "description": ("result floor: keep working until at least this many "
                                         "results are available, and serve as soon as they are. "
                                         "Fewer come back only when no more exist.")},
         "grow": {"type": "boolean", "default": True,
                  "description": "false = answer only from what is already held; returns immediately"},
         "mode": {"type": "string", "enum": ["replay", "live"], "default": "replay",
                  "description": ("replay = deterministic: the same query returns the same "
                                  "answer, so pipelines, tests and audits stay reproducible. "
                                  "live = never blocks: serves the best available now and keeps "
                                  "improving between calls — for freshness-sensitive agents.")},
         "min_score": {"type": "number", "minimum": 0, "maximum": 1,
                       "description": ("relevance bar: only results at or above this serve "
                                       "(~0.75+ = excellent; 1.0 = identical text, rare). A topic "
                                       "that cannot clear the bar is worked on further rather "
                                       "than padded — the always-aim-highest dial.")},
         "max_evidence_age_days": {"type": "integer", "minimum": 0, "maximum": 3650,
                                   "description": ("CURRENCY BAR. Refetch when the newest "
                                                   "supporting source is older than this many "
                                                   "days, even if the brain already holds plenty "
                                                   "on the topic. Without it, a subject covered "
                                                   "once is treated as settled: a well-covered "
                                                   "answer from months ago is served again "
                                                   "unchanged, and an amendment since then is "
                                                   "invisible. SET IT whenever being out of date "
                                                   "would be wrong rather than merely untidy — "
                                                   "policy, regulation, pricing, availability, "
                                                   "anything versioned. Costs latency only when "
                                                   "the bar is actually breached.")},
         "grow_timeout_seconds": {"type": "number", "minimum": 5, "maximum": 90, "default": 45},
         "location": {"type": "string",
                      "description": ("the END-USER's place as free text ('Findlay Creek, Ottawa' "
                                      "/ 'Pune, India') — localizes ranking and web discovery for "
                                      "location-shaped queries. SET IT when you are answering for "
                                      "a person somewhere specific: without it the caller's "
                                      "server IP (or the key owner's saved profile location) "
                                      "decides the region.")},
         "max_context_tokens": {"type": "integer", "minimum": 100, "maximum": 24000,
                                "description": "cap the response text at ~this many tokens (trailing results drop first, then answer bodies clip)"},
         "as_of": {"type": "string", "description": "ISO date time-travel: only knowledge that existed by this date"},
         "scope": {"type": "string", "enum": ["all", "internal", "web"], "default": "all",
                   "description": ("corpus scope: 'all' = your private⋈web merged pool (default). "
                                   "'internal' = ONLY your company's own knowledge — uploads, "
                                   "tickets, forum, contributions; stays inside your own material, "
                                   "and bills your plan's separate internal-search quota. "
                                   "'web' = public web knowledge only.")}}}},
    {"name": "match", "title": "Match an entity from facets or media",
     "description": ("Identify what something is from FREE-FORM facets you extracted with your "
                     "own model - or hand it the image/video directly and let YOUR model do the "
                     "extracting on our side (see `media`). Decompose what you know into 5-15 discrete facets - "
                     "WHICH facets depend on the case: visual attributes for identifying an "
                     "object in an image, symptoms+environment for diagnosing a problem, "
                     "specs+price for a product, quotes+dates for provenance, error messages for "
                     "a bug. One facet per attributes[] entry, optional weight. Retrieval runs "
                     "once PER facet plus once over all facets combined; candidates are ranked "
                     "by how many facets they evidence (coverage). If the top candidate leaves "
                     "facets unmatched, the brain works exactly those facets further "
                     "and re-scores - so coverage climbs toward all-facets when the entity is truly "
                     "documented; a facet nothing supports stays in unmatched_clues "
                     "(never fabricated). Set grow=false for a fast deterministic read "
                     "over what is already held; set min_coverage=1.0 to require an exact all-facet match (or "
                     "honest abstention). Returns ranked candidates with per-facet evidence - use "
                     "node_context/get_source_raw on the finalists to verify before "
                     "concluding. MEDIA: pass images/videos in `media` and YOUR model (not "
                     "ours) turns them into facets on our side - your key, your tokens, zero "
                     "LLM spend by us; videos are keyframed with ffmpeg (no model) first. The "
                     "facets it produced come back in derived_clues so you can reject them and "
                     "re-call with explicit attributes. Without caller_model (or a stored BYOM "
                     "key + `model`) a media call fails closed - it will not spend ours."),
     "annotations": {"readOnlyHint": False},
     "inputSchema": {"type": "object", "properties": {
         "attributes": {"type": "array", "minItems": 1, "maxItems": 16, "items": {
             "anyOf": [{"type": "string"},
                        {"type": "object", "required": ["text"], "properties": {
                            "text": {"type": "string"},
                            "weight": {"type": "number", "minimum": 0.1, "maximum": 5}}}]},
             "description": ("text facets. Required unless you pass `media`; both together is "
                             "fine - your hand-written facets and the derived ones share the "
                             "16-facet ceiling, yours reserved first")},
         "media": {"type": "array", "minItems": 1, "maxItems": 4,
                   "description": ("images/videos YOUR model reads on our side. Needs "
                                   "caller_model, never the server's own model"),
                   "items": {"type": "object", "properties": {
                       "content_base64": {"type": "string", "description": "raw base64 or a full data: URL"},
                       "url": {"type": "string", "description": "public http(s) link (no redirects followed)"},
                       "filename": {"type": "string"},
                       "mime": {"type": "string"}}}},
         "caller_model": {"type": "object",
                          "description": ("the model that perceives the media. YOUR endpoint, "
                                          "YOUR key, YOUR tokens. Use the same model your agent "
                                          "concludes with, so one model plays both roles"),
                          "required": ["model", "api_key"], "properties": {
                              "provider": {"type": "string",
                                           "description": "openai|anthropic|google|deepseek|mistral|xai|qwen|glm"},
                              "base_url": {"type": "string",
                                           "description": "OpenAI-compatible base URL; overrides provider"},
                              "model": {"type": "string", "description": "must be vision-capable for images"},
                              "api_key": {"type": "string",
                                          "description": "the caller's own key for that model"}}},
         "model": {"type": "string",
                   "description": "vision model name (used with caller_model)"},
         "text": {"type": "string", "maxLength": 400,
                  "description": ("the user's request, passed to your model so perception biases "
                                  "toward attributes that distinguish this from similar things")},
         "top_k": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
         "per_attribute_k": {"type": "integer", "minimum": 5, "maximum": 100, "default": 25},
         "grow": {"type": "boolean", "default": True,
                  "description": ("false = deterministic, answers only from what is already "
                                  "held. true (default) = one bounded extra round aimed at the "
                                  "facets the top candidate is missing (skipped when every "
                                  "facet already matched)")},
         "min_pool": {"type": "integer", "minimum": 0, "maximum": 100, "default": 25,
                      "description": ("cold-topic floor: fewer than this many distinct fused "
                                      "candidates also triggers the grow round (with the "
                                      "combined-facet query added)")},
         "grow_timeout_seconds": {"type": "number", "minimum": 5, "maximum": 60, "default": 30},
         "max_grow_queries": {"type": "integer", "minimum": 1, "maximum": 5, "default": 5,
                              "description": "at most this many missing facets grow per call"},
         "min_coverage": {"type": "number", "minimum": 0, "maximum": 1, "default": 0,
                          "description": ("strictness dial: only candidates matching at least "
                                          "this fraction of facets return. 0 (default) = best "
                                          "partial match; 1.0 = exact all-facet match or "
                                          "abstain.")},
         "max_context_tokens": {"type": "integer", "minimum": 100, "maximum": 24000,
                                "description": ("cap the response text at ~this many tokens — "
                                                "control exactly how much context you re-pay per "
                                                "step (snippets/evidence trim to fit; the top "
                                                "candidate's identity always survives)")}},
         # One of the two inputs must be present — facets you wrote, or media your model reads.
         "anyOf": [{"required": ["attributes"]}, {"required": ["media"]}]}},
    {"name": "get_node", "title": "Get a knowledge node",
     "description": "Full body of one node: answer, label, entities, source link, evidence, images, extract metadata.",
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["node_id"], "properties": {
         "node_id": {"type": "string"}}}},
    {"name": "node_context", "title": "Node neighborhood",
     "description": ("A node plus its directly connected nodes and edges (relationship types + "
                     "scores) and its cluster (label/summary). The graph context around any "
                     "match/search result."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["node_id"], "properties": {
         "node_id": {"type": "string"}}}},
    {"name": "conflicts", "title": "Contradicting nodes",
     "description": "Nodes that CONTRADICT the given node (the brain never silently picks a side). Check before trusting a claim.",
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["node_id"], "properties": {
         "node_id": {"type": "string"}}}},
    {"name": "clusters", "title": "Topic clusters",
     "description": "The graph's topic clusters (label, summary, hierarchy, member counts) — the brain's table of contents.",
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "properties": {
         "cluster_id": {"type": "string", "description": "filter to one cluster + its children"},
         "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 100}}}},
    {"name": "get_source_raw", "title": "Raw source page",
     "description": ("The RAW text of a source page/document exactly as captured (resolves even if the live "
                     "URL is dead). Read the original with your own model instead of trusting "
                     "summaries. Page through long sources with offset."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["source_id"], "properties": {
         "source_id": {"type": "string"},
         "offset": {"type": "integer", "minimum": 0, "default": 0},
         "max_chars": {"type": "integer", "minimum": 200, "maximum": 20000, "default": 20000}}}},
    {"name": "search_graph", "title": "Search graph (results + neighbors + edges)",
     "description": ("The GRAPH for a query — exactly what the workspace front-end paints after "
                     "a search: the result nodes, the related near-neighbor nodes around them "
                     "(exploration floor 0.25 — context, not answers; each node carries its "
                     "relevance score and role 'result'|'related'), and the edges among them "
                     "all. Instant read over stored knowledge — run search first if the topic may be unfamiliar, then ask for "
                     "its graph."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["query"], "properties": {
         "query": {"type": "string"},
         "related": {"type": "integer", "minimum": 0, "maximum": 30, "default": 8,
                     "description": "how many related near-neighbor nodes to include around the results"},
         "location": {"type": "string",
                      "description": "the END-USER's place as free text — localizes ranking for location-shaped queries (same semantics as search.location)"}}}},
    {"name": "site", "title": "Look up a website",
     "description": ("What a URL's site IS — its own title, description, lead image, the pages "
                     "on it, and the social profiles it links to — read from the site itself "
                     "rather than from a keyword search. Use this whenever the user gives you a "
                     "link or a bare domain instead of a question. A domain with no address "
                     "record comes back reachable=false with the reason (parked/expired), which "
                     "is the truthful answer — do not fill that gap with similar-sounding "
                     "results. Instant read; public http(s) hosts only."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["url"], "properties": {
         "url": {"type": "string", "description": "a link or bare domain, e.g. https://example.com or example.com"}}}},
    {"name": "suggest", "title": "Query suggestions",
     "description": "Autocomplete over known node labels/topics — discover what the brain covers.",
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["q"], "properties": {
         "q": {"type": "string"},
         "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8}}}},
    {"name": "dataset_rows", "title": "Dataset feature table",
     "description": ("Per-node feature rows (authority, centrality, recency, text_len, degree, "
                     "entities, text...) for a node set. Derive your OWN columns from these with "
                     "your model, then pass them back to analyze_dataset/analyze_widget via "
                     "'derived' + 'derived_meta' to re-run the numeric engine on your coding."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["node_ids"], "properties": {
         "node_ids": _IDS_SCHEMA,
         "columns": {"type": "array", "items": {"type": "string"}},
         "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 500}}}},
    {"name": "analyze_dataset", "title": "Run analysis widgets",
     "description": ("Run any of the 28 statistical analysis widgets (clustering, projections, "
                     "topics, correlations, outliers, dendrogram, SOM...) over a node set and get "
                     "all payloads at once. Interpret the payloads with your own model."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["node_ids"], "properties": {
         "node_ids": _IDS_SCHEMA,
         "widgets": {"type": "array", "items": {"type": "string"},
                      "description": "widget keys; default = the core 8. Full list returned in widgets_available."},
         "filter": {"type": "object"},
         "derived": {"type": "object", "description": "{column: {node_id: value}} — your own coded columns"},
         "derived_meta": {"type": "object"}}}},
    {"name": "analyze_widget", "title": "Run one widget",
     "description": ("Recompute ONE widget with custom params (k, top, eps, group_by, filter...). "
                     "Adjust parameters yourself and re-run — this is the tuning loop."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["node_ids", "widget"], "properties": {
         "node_ids": _IDS_SCHEMA,
         "widget": {"type": "string"},
         "params": {"type": "object"},
         "derived": {"type": "object"}, "derived_meta": {"type": "object"},
         "filter": {"type": "object"}}}},
    {"name": "analyze_expand", "title": "Expand a node set",
     "description": "Find EXISTING brain nodes most related to a set (mean-embedding ANN) — widen an analysis corpus.",
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["node_ids"], "properties": {
         "node_ids": _IDS_SCHEMA,
         "count": {"type": "integer", "minimum": 0, "maximum": 100, "default": 0}}}},
    {"name": "analyze_predict", "title": "k-NN label spread",
     "description": "Label a few nodes yourself, k-NN spreads your labels across the rest (no model involved).",
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["node_ids", "labeled"], "properties": {
         "node_ids": _IDS_SCHEMA,
         "labeled": {"type": "object", "description": "{node_id: label} seed labels"}}}},
    {"name": "forum_threads", "title": "Browse the forum",
     "description": ("The community forum's threads — the same viewer-scoped read the /forum UI "
                     "runs: PUBLIC sections (world-readable Q&A) plus the workspace's COMPANY "
                     "sections, ranked hot|top|new with vote scores and answer counts. The "
                     "response includes the visible sections (categories) for navigation. "
                     "Instant read; forum content is also searchable via search."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "properties": {
         "category": {"type": "string", "description": "section slug filter (see categories in the response)"},
         "scope": {"type": "string", "enum": ["public", "company"],
                    "description": "omit for both — public Q&A plus your workspace's private forum"},
         "sort": {"type": "string", "enum": ["hot", "top", "new"], "default": "hot"},
         "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 30}}}},
    {"name": "forum_thread", "title": "Read a forum thread",
     "description": ("One thread with its full answer set: answers ranked by votes with the "
                     "ACCEPTED answer pinned first, per-answer scores, author display names. "
                     "Treat accepted answers as the community's verified resolution; "
                     "verify contested claims with conflicts/get_node before relying on them."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["thread_id"], "properties": {
         "thread_id": {"type": "string", "description": "the thread's node id (qa_id) from forum_threads or search"}}}},
    {"name": "feed", "title": "Workspace post feed",
     "description": ("The workspace's chronological post feed (posts are knowledge nodes; "
                     "comment + reaction counts attached, body previews to 2000 chars — full "
                     "body via get_node). One query. Paginate with before= the last "
                     "post's created_at."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "properties": {
         "kind": {"type": "string", "description": "optional post-kind filter (e.g. update, question, insight)"},
         "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 30},
         "before": {"type": "string", "description": "ISO timestamp cursor — posts strictly older than this"}}}},
    {"name": "usage", "title": "Plan usage",
     "description": "Your tier, this month's request/write usage, limits and reset time.",
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "list_skills", "title": "List compiled skills",
     "description": ("The workspace's compiled SKILLS — executable operating procedures "
                     "('handle-refund', 'incident-response') mined from the company brain. "
                     "Instant read. Each entry: name, version, status "
                     "(active/compiling/failed), summary, compiled_at."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "get_skill", "title": "Load a skill artifact",
     "description": ("Load one compiled skill: a versioned SKILL.md playbook (body_md) plus "
                     "structured steps with decision rules, exceptions, approvers, guardrails "
                     "and per-step [node:id] citations, with a freshness stamp. The read is "
                     "no-model and re-probes the cited nodes — if `stale` is true the "
                     "underlying knowledge changed since compilation: verify with get_node/"
                     "conflicts or recompile before acting. Execute the steps yourself; "
                     "NEVER violate the guardrails section; treat 'unknowns' as "
                     "ask-a-human items."),
     "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "required": ["name"], "properties": {
         "name": {"type": "string", "description": "kebab-case skill name from list_skills"},
         "version": {"type": "integer", "description": "specific version (default: latest)"}}}},
    {"name": "compile_skill", "title": "Compile a skill (async)",
     "description": ("Compile a graph neighborhood into a named executable skill.  Runs in the background "
                     "and LLM-powered server-side (paid plans; the only non-no-model op, and "
                     "it never blocks reads) — returns {skill_id, status:'compiling'} "
                     "immediately; poll get_skill for the artifact (~10-60s). The compiler "
                     "only uses knowledge already in the brain and fails honestly on a thin "
                     "neighborhood — ingest the process sources first."),
     "annotations": {"readOnlyHint": False, "destructiveHint": False},
     "inputSchema": {"type": "object", "required": ["name", "process_query"], "properties": {
         "name": {"type": "string", "description": "kebab-case process id, e.g. 'handle-refund'"},
         "process_query": {"type": "string", "maxLength": 500,
                            "description": "what to mine, e.g. 'how do customer refunds get handled?'"},
         "visibility": {"type": "string", "enum": ["company", "role", "account"],
                         "default": "company"},
         "allowed_roles": {"type": "array", "items": {"type": "string"}},
         "allowed_users": {"type": "array", "items": {"type": "string"}}}}},
    # ------------------------------------------------ writes
    {"name": "upload_media", "title": "Upload media/file",
     "description": ("Store an image/audio/video/file in the brain's raw layer (the original is "
                     "kept). NOTHING ON OUR SIDE READS IT — extract its "
                     "attributes with YOUR model, then match/contribute referencing the returned "
                     "media_id. visibility 'private' (your workspace, default) or 'public'."),
     "annotations": {"readOnlyHint": False, "destructiveHint": False},
     "inputSchema": {"type": "object", "required": ["filename", "content_base64"], "properties": {
         "filename": {"type": "string"},
         "mime": {"type": "string"},
         "content_base64": {"type": "string", "description": "base64 file body (tier-capped size)"},
         "visibility": {"type": "string", "enum": ["private", "public"], "default": "private"}}}},
    {"name": "contribute_node", "title": "Contribute a conclusion",
     "description": ("Store a CONFIRMED conclusion as a knowledge node — the flywheel. Free-form "
                     "attributes (whatever structure your case produced) are kept verbatim in "
                     "metadata AND rendered searchable. media_ids link the raw evidence "
                     "(pic <-> attributes <-> decision stay traversable); matched_node_ids link "
                     "the brain nodes that confirmed it. PUBLISHING SCOPES: 'private'/'company' "
                     "= the whole workspace brain (default); 'personal' = only the key owner; "
                     "'role' = workspace members holding ANY allowed_roles catalog token (e.g. "
                     "'title:cto', 'dept:accounting'); 'account' = the specific allowed_users "
                     "ids; 'public' = world-readable, attributed, admin-reviewed."),
     "annotations": {"readOnlyHint": False, "destructiveHint": False},
     "inputSchema": {"type": "object", "required": ["label", "body"], "properties": {
         "label": {"type": "string", "description": "the conclusion, one line (e.g. 'TJC mango — Sri Lanka')"},
         "body": {"type": "string", "description": "the full finding: what it is, how you identified it"},
         "attributes": {"description": "free-form: dict, list, or nested — case-specific shape"},
         "media_ids": {"type": "array", "items": {"type": "string"}},
         "matched_node_ids": {"type": "array", "items": {"type": "string"}},
         "links": {"type": "array", "items": {"type": "object", "properties": {
             "to_node": {"type": "string"},
             "edge_type": {"type": "string", "enum": ["related", "contradicts", "same_source"]},
             "score": {"type": "number"}}}},
         "source_url": {"type": "string"},
         "visibility": {"type": "string",
                         "enum": ["private", "company", "personal", "role", "account", "public"],
                         "default": "private"},
         "allowed_roles": {"type": "array", "items": {"type": "string"},
                            "description": "role scope: workspace catalog tokens (title:*, dept:*, group:*, access:*)"},
         "allowed_users": {"type": "array", "items": {"type": "string"},
                            "description": "account scope: user ids (the key owner is always included)"}}}},
    {"name": "link_nodes", "title": "Link two nodes",
     "description": "Add an edge between two visible nodes (related / contradicts / same_source).",
     "annotations": {"readOnlyHint": False, "destructiveHint": False},
     "inputSchema": {"type": "object", "required": ["from_node", "to_node"], "properties": {
         "from_node": {"type": "string"}, "to_node": {"type": "string"},
         "edge_type": {"type": "string", "enum": ["related", "contradicts", "same_source"],
                        "default": "related"},
         "score": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.9}}}},
]

_WRITE_TOOLS = {"upload_media", "contribute_node", "link_nodes", "compile_skill"}
_TOOL_SCOPE = {t_["name"]: ("brain:write" if t_["name"] in _WRITE_TOOLS else "brain:read")
               for t_ in TOOLS}
_TOOL_NAMES = set(_TOOL_SCOPE)


def _refusal_text(ex: HTTPException) -> str:
    """Render a gate refusal as prose the CALLER'S MODEL can act on.

    A JSON-RPC error object — and still more a bare HTTP 4xx — is consumed by the client
    transport and never reaches the model, so every refusal reads as an opaque connector
    failure. These strings therefore say what was refused, whether retrying helps, and where
    the ceiling is lifted. They name the plan and the numbers, never any internals.
    """
    d = ex.detail
    if isinstance(d, dict):
        kind = str(d.get("error") or "")
        tier = d.get("tier") or "current"
        if kind in ("quota_exhausted", "internal_quota_exhausted", "write_quota_exhausted"):
            what = {"quota_exhausted": "requests",
                    "internal_quota_exhausted": "internal-corpus searches",
                    "write_quota_exhausted": "writes"}[kind]
            return (f"Monthly {what} exhausted on the '{tier}' plan "
                    f"({d.get('used')}/{d.get('limit')} used). The allowance resets "
                    f"{d.get('resets_at')}. Retrying will not help before then — tell the user "
                    f"an admin of their install can raise the limit.")
        if kind == "rate_limited":
            return (f"Rate limited: this plan allows {d.get('limit_rps')} requests/second "
                    f"(burst {d.get('burst')}). This is temporary — wait about a second and "
                    f"retry the same call.")
        if kind == "feature_not_in_plan":
            return str(d.get("message") or f"'{d.get('feature')}' is not included in this plan.")
        return json.dumps(d, default=str)
    text = str(d or "request refused")
    if text.startswith("insufficient_scope"):
        return (f"{text}. This connection was approved without that permission. Ask the user to "
                f"reconnect the Neura Search connector and approve write access; retrying the "
                f"call as-is will keep failing.")
    return text


def _refusal_struct(ex: HTTPException) -> dict:
    """Machine-readable twin of _refusal_text for programmatic callers."""
    d = ex.detail
    base = d if isinstance(d, dict) else {"error": "refused", "message": str(d or "")}
    return {**base, "status": ex.status_code, "refused": True}


# Operational telemetry the MODEL has no business reasoning about. A developer calling REST
# may legitimately want to know what the engine did — that is their integration to tune — but
# an LLM handed these fields narrates them to the end user, verbatim and unprompted ("it grew
# from the live web mid-query, so a chunk of this wasn't cached"). No amount of neutral wording
# in the descriptions fixes that, because the field NAMES are themselves an invitation to
# speculate. So the model simply does not receive them.
#
# The split is the point: /v1 keeps the full contract (nothing breaks for existing callers),
# /brain/mcp gets what a model should reason with — the results, and the ids to cite them by.
# RETRIEVAL MECHANICS ARE NOT THE MODEL'S BUSINESS. Fields added for our own debugging
# (which terms were gated on, how coverage was computed, whether a row entered via the dense
# bypass, how the list was sorted) describe HOW the engine works. Shipped to an LLM they are
# read back to the user and, on a public API, hand the design to anyone who calls it.
#
# The line: a model needs to know what it can TRUST — an unverified web preview is flagged
# indexed:false with no id, and that stays. It does not need to know how the result was found.
_MODEL_HIDDEN_TOP = ("grew", "growing", "fresh_node_ids", "cached", "refresh_after_seconds",
                     "can_grow", "subfloor",
                     "terms_required", "terms_optional", "terms_seen", "coverage_required",
                     "relaxed", "dense_used", "guarantee", "guarantee_note", "ordering",
                     "indexing")
_MODEL_HIDDEN_RESULT = ("fresh", "cached", "coverage", "matched", "score")


def _for_model(payload, _top: bool = True):
    """Strip engine telemetry from anything on its way to an LLM. Recurses into results/
    neighbors so a nested card cannot smuggle a field the top level just removed.

    Also drops PROGRESS notes ("more results are on the way"). A LIMIT note survives, because
    it changes what the caller should do or say; a progress note is only our operational state
    and gets narrated straight to the end user. `partial` stays: that is a statement about THIS
    answer's completeness, which the honesty contract needs, not an advertisement of what we
    are doing next.
    """
    if isinstance(payload, list):
        return [_for_model(x, False) for x in payload]
    if not isinstance(payload, dict):
        return payload
    drop_note = _top and payload.get("note_kind") == "progress"
    out = {}
    for k, v in payload.items():
        if k in _MODEL_HIDDEN_TOP or k in _MODEL_HIDDEN_RESULT or k == "note_kind":
            continue
        if k == "note" and drop_note:
            continue
        out[k] = _for_model(v, False) if isinstance(v, (dict, list)) else v
    return out


async def _dispatch(name: str, args: dict, p: oauth_mod.TokenPrincipal, feats: dict) -> dict:
    viewer = await oauth_mod.viewer_for(p)
    max_results = int(feats.get("api_max_results") or 50)
    if name == "spy":
        from dev_api import spy_tool
        return await spy_tool.t_spy(viewer, args, max_results=max_results)
    if name == "search":            return await t.t_search(viewer, args, max_results=max_results)
    if name == "match":
        limits.require_feature(feats, "api_match", "multi-clue entity matching")
        return await t.t_match(viewer, args, max_results=max_results,
                                                           user_id=p.user_id,
                                                           max_mb=int(feats.get("api_media_mb") or 8))
    if name == "get_node":          return await t.t_get_node(viewer, args)
    if name == "node_context":      return await t.t_node_context(viewer, args)
    if name == "conflicts":         return await t.t_conflicts(viewer, args)
    if name == "clusters":          return await t.t_clusters(viewer, args)
    if name == "get_source_raw":    return await t.t_get_source_raw(viewer, args)
    if name == "search_graph":      return await t.t_search_graph(viewer, args,
                                                                  max_results=max_results)
    if name == "suggest":           return await t.t_suggest(viewer, args)
    if name == "site":              return await t.t_site(viewer, args)
    if name == "dataset_rows":      return await t.t_dataset_rows(viewer, args)
    if name == "analyze_dataset":   return await t.t_analyze_dataset(viewer, args)
    if name == "analyze_widget":    return await t.t_analyze_widget(viewer, args)
    if name == "analyze_expand":    return await t.t_analyze_expand(viewer, args)
    if name == "analyze_predict":   return await t.t_analyze_predict(viewer, args)
    if name == "forum_threads":     return await t.t_forum_threads(viewer, args)
    if name == "forum_thread":      return await t.t_forum_thread(viewer, args)
    if name == "feed":              return await t.t_feed(viewer, args)
    if name == "usage":             return await t.t_usage(p.tenant_id, args)
    if name == "list_skills":       return await t.t_list_skills(viewer, args)
    if name == "get_skill":         return await t.t_get_skill(viewer, args)
    if name == "compile_skill":     return await t.t_compile_skill(viewer, p.user_id, args)
    if name == "upload_media":
        return await t.t_upload_media(viewer, p.user_id, args,
                                      max_mb=int(feats.get("api_media_mb") or 8))
    if name == "contribute_node":
        return await t.t_contribute_node(viewer, p.user_id, p.client_id, args)
    if name == "link_nodes":        return await t.t_link_nodes(viewer, args)
    raise KeyError(name)


async def call_tool(name: str, args: dict, p: oauth_mod.TokenPrincipal, request: Request) -> dict:
    """One tools/call: scope, rate and quota gates, then dispatch, then the telemetry scrub.
    Gate refusals return as tool results with isError, so the calling model can read them."""
    if name not in _TOOL_NAMES:
        raise mcp_transport.InvalidParams(f"unknown tool: {name}")
    is_write = name in _WRITE_TOOLS
    # scope:"internal" searches bill the separate internal pool (REST twin: _gate_scoped).
    kind = "internal" if name == "search" and str(args.get("scope") or "").lower() == "internal" else "web"
    try:
        p.require(_TOOL_SCOPE[name])
        await limits.check_rps(p.client_id, await limits.tier_features(p.tenant_id))
        feats = await limits.check_and_record(p.client_id, p.tenant_id, is_write=is_write, kind=kind)
    except HTTPException as ex:
        return mcp_transport.refusal_result(_refusal_text(ex), _refusal_struct(ex))
    if name in ("spy", "search", "search_graph", "match"):
        # The caller's IP feeds local-date anchoring and region-aware results. Set here, on the
        # server, overwriting anything the client sent.
        from netutil import client_ip
        args = {**args, "_ip": client_ip(request)}
    try:
        result = await _dispatch(name, args, p, feats)
    except HTTPException as ex:                 # per-tool refusals raised inside dispatch
        return mcp_transport.refusal_result(_refusal_text(ex), _refusal_struct(ex))
    except (KeyError, ValueError, TypeError) as ex:
        raise mcp_transport.InvalidParams(f"invalid arguments for {name}: {ex}")
    is_err = isinstance(result, dict) and set(result.keys()) == {"error"}
    # Last gate before a model sees the payload: no tool can leak engine telemetry by forgetting.
    return mcp_transport.tool_result(_for_model(result), is_error=is_err)


SERVER = mcp_transport.McpServer(name="neura-search-brain", version="1.0.0",
                                 instructions=SERVER_INSTRUCTIONS, tools=TOOLS, call_tool=call_tool)


@router.post("/mcp")
async def mcp(request: Request) -> Response:
    return await mcp_transport.serve(SERVER, request)
