"""
Server-side visibility enforcement (MH1). A node is visible to a viewer iff:
  - visibility == 'public', OR
  - visibility == 'company' AND node.tenant_id == viewer.tenant_id, OR
  - visibility == 'role'    AND node.tenant_id == viewer.tenant_id
                            AND (node.allowed_roles ∩ viewer.roles) != {}, OR
  - (account-level, additive on ANY visibility) viewer.user_id ∈ node.allowed_users
…and status == 'active'. Two parallel encodings: a Qdrant Filter (dense half) and
a SQL WHERE fragment (Postgres FTS half). Never trust client-supplied identity
without validation upstream — the caller passes tenant_id/roles from a verified JWT.
"""
from __future__ import annotations

from typing import Optional

from qdrant_client.http import models as qm

from models import Viewer


# A superseded node is still EVIDENCE — see graph.nodes.set_node_status. It is demoted by the
# ranker, never hidden, because as_of time-travel and provenance both depend on being able to
# retrieve what was true earlier. Removal is the only status that leaves retrieval. Tenancy is
# untouched by this: the status set widens, the scoping terms below do not.
_VISIBLE_STATUSES = ["active", "superseded"]

def qdrant_filter(viewer: Viewer) -> qm.Filter:
    # Website-embed viewers are served ONLY the tenant's explicitly-published set — NOT the global
    # public graph. A help-center search bar must answer from the company's own published knowledge,
    # never arbitrary cross-tenant public web content; excluding public is also strictly tighter.
    # This branch returns early so no other 'should' term (incl. global public) can widen it.
    embed = getattr(viewer, "embed_tenant_id", None)
    if embed:
        return qm.Filter(must=[
            qm.FieldCondition(key="status", match=qm.MatchAny(any=_VISIBLE_STATUSES)),
            qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=embed)),
            qm.FieldCondition(key="embeddable", match=qm.MatchValue(value=True)),
            qm.FieldCondition(key="visibility", match=qm.MatchValue(value="company")),
        ])
    # Internal-only scope (`scope:"internal"` on search/answer): ONLY the viewer's own tenant
    # corpus — company nodes plus role nodes the viewer's roles unlock. No public term, no
    # cross-tenant account-shares — strictly narrower than the normal branch. A tenant-less
    # viewer gets the nil-UUID tenant, which matches no node (fail-closed). Early return so no
    # other term can widen it (same pattern as the embed branch above).
    if getattr(viewer, "internal_only", False):
        t = viewer.tenant_id or "00000000-0000-0000-0000-000000000000"
        ishould: list = [qm.FieldCondition(key="visibility", match=qm.MatchValue(value="company"))]
        if viewer.roles:
            ishould.append(qm.Filter(must=[
                qm.FieldCondition(key="visibility", match=qm.MatchValue(value="role")),
                qm.FieldCondition(key="allowed_roles", match=qm.MatchAny(any=list(viewer.roles))),
            ]))
        return qm.Filter(
            must=[qm.FieldCondition(key="status", match=qm.MatchAny(any=_VISIBLE_STATUSES)),
                  qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=t))],
            should=ishould,
            min_should=qm.MinShould(conditions=ishould, min_count=1),
        )
    should: list = [qm.FieldCondition(key="visibility", match=qm.MatchValue(value="public"))]
    if viewer.tenant_id:
        should.append(
            qm.Filter(
                must=[
                    qm.FieldCondition(key="visibility", match=qm.MatchValue(value="company")),
                    qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=viewer.tenant_id)),
                ]
            )
        )
        role_must = [
            qm.FieldCondition(key="visibility", match=qm.MatchValue(value="role")),
            qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=viewer.tenant_id)),
        ]
        if viewer.roles:
            role_must.append(
                qm.FieldCondition(key="allowed_roles", match=qm.MatchAny(any=list(viewer.roles)))
            )
            should.append(qm.Filter(must=role_must))
    # Account-level sharing: additive OR term — a node shared explicitly with this user_id is visible
    # regardless of its primary visibility/tenant. Appended BEFORE MinShould is built below.
    if viewer.user_id:
        should.append(qm.FieldCondition(key="allowed_users", match=qm.MatchAny(any=[viewer.user_id])))
    return qm.Filter(
        must=[qm.FieldCondition(key="status", match=qm.MatchAny(any=_VISIBLE_STATUSES))],
        should=should,
        min_should=qm.MinShould(conditions=should, min_count=1),
    )


def sql_clause(viewer: Viewer, next_param_idx: int) -> tuple[str, list]:
    """Return (where_fragment, params). `next_param_idx` is the first $N to use."""
    params: list = []
    idx = next_param_idx
    # Website-embed viewers: ONLY the tenant's explicitly-published set (mirror of qdrant_filter).
    # Never the global public graph — a help-center widget answers from the company's own published
    # knowledge, and excluding public is strictly tighter. Serve-time re-check of visibility='company'
    # + no role/user restriction is the fail-closed backstop (the flag is not cleared on re-scope).
    # Early return so no public term can widen it.
    embed = getattr(viewer, "embed_tenant_id", None)
    if embed:
        params.append(embed)
        clause = (f"status = ANY('{{active,superseded}}') AND (tenant_id::text = ${idx} "
                  f"AND (metadata->>'embeddable') = 'true' AND visibility = 'company' "
                  f"AND (allowed_users IS NULL OR allowed_users = '{{}}') "
                  f"AND (allowed_roles IS NULL OR allowed_roles = '{{}}'))")
        return clause, params
    # Internal-only scope: mirror of the qdrant_filter branch above — tenant corpus only,
    # fail-closed on a tenant-less viewer, early return so no public term can widen it.
    if getattr(viewer, "internal_only", False):
        t = viewer.tenant_id or "00000000-0000-0000-0000-000000000000"
        params.append(t)
        tparam = idx
        idx += 1
        iterms = ["visibility = 'company'"]
        if viewer.roles:
            params.append(list(viewer.roles))
            rparam = idx
            idx += 1
            iterms.append(f"(visibility = 'role' AND allowed_roles && ${rparam}::text[])")
        clause = (f"status = ANY('{{active,superseded}}') AND tenant_id::text = ${tparam} AND ("
                  + " OR ".join(iterms) + ")")
        return clause, params
    vis_terms = ["visibility = 'public'"]
    if viewer.tenant_id:
        params.append(viewer.tenant_id)
        tparam = idx
        idx += 1
        vis_terms.append(f"(visibility = 'company' AND tenant_id::text = ${tparam})")
        if viewer.roles:
            params.append(list(viewer.roles))
            rparam = idx
            idx += 1
            vis_terms.append(
                f"(visibility = 'role' AND tenant_id::text = ${tparam} "
                f"AND allowed_roles && ${rparam}::text[])"
            )
    # Account-level sharing: additive OR — a node explicitly shared with this user_id is visible.
    if viewer.user_id:
        params.append(viewer.user_id)
        uparam = idx
        idx += 1
        vis_terms.append(f"(allowed_users @> ARRAY[${uparam}]::uuid[])")
    clause = "status = ANY('{active,superseded}') AND (" + " OR ".join(vis_terms) + ")"
    return clause, params
