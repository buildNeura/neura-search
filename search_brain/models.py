"""Pydantic request/response models for the Search Brain API (M0)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field


# --- Identity / permissions (server-side enforced) ---
class Viewer(BaseModel):
    tenant_id: Optional[str] = None        # None = public/anonymous (sees only public nodes)
    roles: list[str] = Field(default_factory=list)
    user_id: Optional[str] = None          # the viewer's own id — for account-level (allowed_users) sharing
    # Embed-key scope ONLY (website search-bar widget). When set, the viewer ADDITIONALLY sees this
    # tenant's nodes that the tenant EXPLICITLY published to its website (metadata.embeddable=true).
    # It never widens company/role/account visibility — an embed viewer carries no tenant_id/user_id,
    # so it can only ever match public nodes + the explicitly-published set. Set exclusively by the
    # embed-key resolver (routers/embed.py); never derived from a session JWT.
    embed_tenant_id: Optional[str] = None
    # Internal-only scope (company-brain reads): when True the viewer sees ONLY its own tenant's
    # corpus (visibility company/role within tenant_id) — never public/web nodes, never grows.
    # Strictly narrower than the normal branch; a tenant-less viewer matches nothing (fail-closed).
    # Set by the search/answer `scope:"internal"` param; billed against the internal quota.
    internal_only: bool = False


# --- Search ---
class SearchRequest(BaseModel):
    query: str
    depth: str = "context"                 # M0: only "context" ({context, link, confidence})
    top_k: int = 5
    filters: Optional[dict[str, Any]] = None  # structured facet filters (System A)
    nl_filter: Optional[str] = None           # natural-language filter (System B) → facets via LLM
    high_stakes: bool = False                 # caller/action declares high-stakes → cite source-of-record (I5)
    as_of: Optional[str] = None               # NH2 time-travel: only nodes that existed by this ISO date
    # NOTE: identity (tenant/roles) is derived server-side from the verified JWT, never the client.


class SearchResult(BaseModel):
    matched: bool
    confidence: float
    coverage: float
    context: Optional[str] = None
    answer: Optional[str] = None           # included for convenience; caller composes its own answer
    snippet: Optional[str] = None          # extractive 1-2 sentence highlight (featured-snippet); full text stays in context/answer
    highlight_sentence_idx: Optional[int] = None  # index of the headline sentence within the full answer
    evidence: Optional[str] = None         # verbatim source sentence the answer is grounded in (provenance.evidence)
    evidence_refs: Optional[list[int]] = None  # paragraph numbers the evidence came from
    synthesized: Optional[bool] = None     # step 3: answer was fused across several matched nodes (LLM tier)
    synthesized_answer: Optional[str] = None   # the cross-node synthesized answer with inline [n] citations
    sources: Optional[list[dict[str, Any]]] = None  # step 3: per-source {n,qa_id,label,source_link,snippet,evidence}
    source_link: Optional[str] = None
    qa_id: Optional[str] = None
    label: Optional[str] = None
    message: Optional[str] = None          # honest low/no-coverage message on a miss
    can_grow: Optional[bool] = None        # miss: caller has a plan → the live web-grow path (/brain/graph/grow) is available
    grow_query: Optional[str] = None       # miss: the query to pass to the grow endpoint
    conflicts: Optional[list[dict[str, Any]]] = None  # MH4: nodes that contradict the top match
    source_passage: Optional[str] = None       # I5 high-stakes: verbatim source-of-record passage
    analysis: Optional[dict[str, Any]] = None  # depth="analysis": cluster-aware knowledge neighborhood (§7f)
    dated_answer: Optional[str] = None         # FREE date-aware concise answer for time-sensitive queries (anchored to today)
    stale: Optional[bool] = None               # freshness routing: served/best result is stale for a time-sensitive query
    image_urls: Optional[list[str]] = None     # real images from the source page (lead first)
    lead_image: Optional[str] = None           # primary image to show as a thumbnail


# --- Node creation (community + accredited) ---
class CreatedBy(BaseModel):
    user_id: Optional[str] = None
    name: Optional[str] = None
    profile_url: Optional[str] = None
    credentials: Optional[str] = None
    verification_status: Optional[str] = None  # e.g. "verified" | "unverified"


class CreateNodeRequest(BaseModel):
    question: Optional[str] = None
    answer: Optional[str] = None
    theme: Optional[str] = None
    why_created: Optional[str] = None
    created_by: Optional[CreatedBy] = None
    author_type: Optional[str] = None      # distinct author type (defaults to origin if unset)
    origin: str = "user_public"            # user_public | user_accredited | company | system | scholarly
    visibility: str = "public"             # public | company | role | account
    tenant_id: Optional[str] = None
    allowed_roles: list[str] = Field(default_factory=list)
    allowed_users: list[str] = Field(default_factory=list)  # account-level sharing (specific user_ids), additive
    source_id: Optional[str] = None        # link to the archived raw source (sb_sources); set on uploads
    source_url: Optional[str] = None
    published_date: Optional[str] = None   # original publish date ('YYYY-MM-DD') from scrape HTML meta/JSON-LD
                                           # — authoritative content_date signal (workbench needs it on every source)
    citation: Optional[dict[str, Any]] = None
    modalities: Optional[list[str]] = None  # NH7: e.g. ["image"]|["audio"]|["video"] (default ["text"])
    image_urls: Optional[list[str]] = None  # real images from the source page (lead first); displayed in the viewer
    gen_model: Optional[str] = None         # INTERNAL-ONLY: model id that generated this node's Q&A (never surfaced publicly)
    gen_provider: Optional[str] = None      # INTERNAL-ONLY: provider that served gen_model
    media_model: Optional[str] = None       # INTERNAL-ONLY: vision/STT model that perceived the raw media (NULL for text)
    media_provider: Optional[str] = None    # INTERNAL-ONLY: provider that served media_model
    valid_to: Optional[datetime] = None     # TTL: node EXPIRES after this (set on time-sensitive grows so
                                            # stale schedules/scores don't linger). NULL = evergreen, never expires.
    # Page Partitioning (plan v3, docs/page-partitioning.md) — set only by the tiling layer (Phase 2+):
    node_kind: str = "node"                 # 'node' legacy | 'page' anchor | 'para' | 'excerpt' (deferred)
    page_no: Optional[int] = None           # 1-based PDF page (NULL for single-page web)
    para_no: Optional[int] = None           # 1-based tile order within the page
    seq: Optional[int] = None               # global order within source_id
    tag_id: Optional[str] = None            # positional citation address {url8}:p{page}.{para}
    para_hash: Optional[str] = None         # sha256(raw paragraph) — carry-over identity (I2)


class NodeResponse(BaseModel):
    qa_id: str
    question: str
    answer: str
    label: Optional[str] = None
    hover_sentence: Optional[str] = None
    topic: Optional[str] = None
    entities: list[str] = Field(default_factory=list)
    origin: str
    visibility: str
    source_url: Optional[str] = None
    why_created: Optional[str] = None
    modalities: list[str] = Field(default_factory=lambda: ["text"])
    llm_completed_fields: list[str] = Field(default_factory=list)
    evidence: Optional[str] = None         # verbatim source quote backing the answer (provenance.evidence)
    canonical: bool = False                # NH4: pinned-as-canonical (ranking boost + badge)
    endorsed: bool = False                 # NH4: has expert endorsement(s) (badge)
    last_verified_at: Optional[str] = None # MH2: ISO timestamp of last verification
    stale: bool = False                    # MH2: last verification older than the staleness threshold
    can_edit: bool = False                 # whether the viewer may fix/remove/republish this node
    superseded_by: Optional[str] = None    # if this (shallow) node was deepened, the rich node's id
    image_urls: list[str] = Field(default_factory=list)  # source-page images (lead first) — carousel source
    extract: Optional[dict[str, Any]] = None  # extract-mode surface (whitelisted metadata): page_verb/
                                              # page_kind on launcher nodes; kind/price/rating/videos on items
    author: Optional[dict[str, Any]] = None   # PUBLIC attribution (whitelisted from created_by):
                                              # {name, credentials, profile_url, verified, accredited}
                                              # — never user_id. None when anonymized/absent.


class SeedRequest(BaseModel):
    nodes: list[CreateNodeRequest]
