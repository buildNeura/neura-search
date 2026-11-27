"""Shared LangGraph state schemas (M-D). All keys must be declared so LangGraph
keeps them across nodes."""
from __future__ import annotations

from typing import Any, TypedDict


class BrainState(TypedDict, total=False):
    # inputs
    query: str
    viewer: Any        # models.Viewer
    plan: Any          # billing.LlmPlan | None
    anchor: str        # optional node id to anchor reasoning on (scoped reasoning); None = global
    anchored: bool     # set by the anchored retrieve node so scout/frame stay within the ecosystem
    # retrieve
    cands: list
    nbi: dict
    adj: dict
    clusters: dict       # cluster_id -> {cluster_id, label, summary, member_count} for cands
    node_cluster: dict   # node_id -> cluster_id
    # scout (LLM-driven dynamic selection + cluster expansion)
    used_scout: bool
    scout_usage: int
    scout_note: str
    # frame
    items: list
    links: dict
    id_of: dict
    edge_score: dict
    # reason
    trace: list
    answer: str
    citations: list
    used_llm: bool
    usage_total: int


class GrowthState(TypedDict, total=False):
    # inputs
    query: str
    viewer: Any
    plan: Any
    tenant_id: Any
    # stages
    sources: list      # [{url, title, content, score}]
    pairs: list        # extracted Q&A across sources
    tokens: int
    created: list
    communities: int
    answer: str


class IngestState(TypedDict, total=False):
    # inputs
    text: str
    title: Any
    source_url: Any
    origin: str
    visibility: str
    tenant_id: Any
    plan: Any
    allowed_roles: list       # role-scoped visibility tokens (visibility='role')
    allowed_users: list       # account-level sharing (visibility='account' or additive)
    source_id: Any            # archived raw source to link created nodes to (uploads)
    created_by: Any           # uploader attribution dict (name/role/company/profile_url)
    deep: bool                # True = LLM Q&A-mining; default False = fast RAW (no LLM)
    # stages
    pairs: list
    truncated: bool
    tokens: int
    created: list
    communities: int
