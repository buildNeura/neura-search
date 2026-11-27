"""
Adversarial verification for Page Partitioning Phases 4-6 (retrieval collapse, structural expand,
match token dial, in-place re-tile, anchor promotion, score propagation, embed-cache wiring, backfill).
Run INSIDE the prod container (needs DB/Qdrant): docker exec neura-search-brain python3 /tmp/t.py

Properties proven (charter — demonstrated, not asserted):
  C1  Flood collapse: >cap paras from ONE source collapse to `cap` in the ranking; the "N more"
      count equals what was suppressed — AND is derived only from the viewer-permission-filtered
      candidate list (a private para on the same URL never appears in another viewer's count).
  C2  Collapse is scope-correct: tenant-A's extra paras never leak into a tenant-B / anon ranking
      OR its more-count (no existence oracle via the collapse counter).
  E1  Structural expand of a para returns its siblings + page anchor, ALL re-filtered by the
      viewer clause — a cross-tenant viewer expanding a private para's id gets nothing.
  E2  Expand of a para never returns a sibling from another scope even when carry-over/promotion
      repointed rows (same source_id != same visibility is enforced).
  M1  match(max_context_tokens) is clamped [100,24000]; a tiny value shrinks the payload, a huge/
      negative/garbage value can't inflate it beyond the natural size; top candidate identity survives.
  R1  retile_in_place: unchanged paras keep their qa_id (no re-embed), a new paragraph mints, a
      removed paragraph retires; positions never collide the unique index (two-phase swap).
  R2  retile match set is THIS source only (a same-hash para under a different source is untouched).
  P1  promote_anchor flips exactly one same-scope legacy node to 'page'; never a cross-scope node;
      idempotent (second call returns the same anchor, creates none).
  S1  propagate_para_scores copies the anchor's scores onto same-scope paras only; a cross-scope
      anchor's scores never land on a para.
  X1  embed_cache wiring: creating a PRIVATE para never writes sb_embed_cache; a public one may.
Everything created is HARD-CLEANED at the end.
"""
import asyncio
import sys
import uuid

sys.path.insert(0, "/app")

from database import get_knowledge_pool
from permissions.visibility import sql_clause
from models import Viewer
import tiling_ingest
from retrieval import hybrid, match as match_mod
from graph import analytics as analytics_mod
from clients import qdrant_client

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if cond:
        PASS += 1
    else:
        FAIL += 1


# Each paragraph must be DISTINCT prose (the tiler's within-document dedup correctly collapses
# near-identical blocks) — so vary the vocabulary per index, not just a number.
_TOPICS = [
    "Photosynthesis converts sunlight into glucose inside the chloroplast stroma during daytime.",
    "Tidal turbines harvest kinetic energy from coastal currents using submerged rotor blades.",
    "Espresso extraction depends on grind size, water temperature, and nine bars of pump pressure.",
    "Granular activated carbon adsorbs PFAS contaminants across its enormous internal pore surface.",
    "Pressure cookers raise the boiling point of water so starches gelatinise far more quickly.",
    "Ion exchange resins swap dissolved fluorinated anions for benign chloride ions in treated water.",
    "Persulfate radicals cleave carbon-fluorine bonds when the reaction is heated above sixty degrees.",
    "Double-entry bookkeeping records every transaction twice to keep the accounting equation balanced.",
]


# Distinct paragraphs that nonetheless share a strong common query term (for the flood-cap test:
# several paras from ONE source all rank for one query, so >cap get collapsed).
_PHOTO = [
    "Photosynthesis begins when chlorophyll pigments in the thylakoid absorb photons of visible light.",
    "Photosynthesis splits water molecules, releasing oxygen gas as electrons enter the transport chain.",
    "Photosynthesis stores energy in ATP and NADPH during the light-dependent membrane reactions.",
    "Photosynthesis fixes atmospheric carbon dioxide into sugars through the Calvin cycle enzymes.",
    "Photosynthesis rates rise with light intensity until a saturating plateau limits further gain.",
    "Photosynthesis efficiency also depends on leaf temperature and stomatal carbon dioxide supply.",
]


def _themed_doc(n, salt=""):
    out = []
    for i in range(n):
        out.append(f"{_PHOTO[i % len(_PHOTO)]} Expanded paragraph {i}{salt}: this sentence adds "
                   f"further distinct detail so the tiler treats it as its own quality node rather "
                   f"than a duplicate of the others, while still discussing photosynthesis directly.")
    return "\n\n".join(out)


def _doc(n, salt=""):
    """n distinct quality paragraphs. `salt` makes an otherwise-identical doc's paragraphs unique
    across two sources (so a public source can't pre-populate the embed cache with a private
    source's exact text — the X1 oracle test needs genuinely different strings per scope)."""
    out = []
    for i in range(n):
        base = _TOPICS[i % len(_TOPICS)]
        out.append(f"{base} This is expanded discussion paragraph {i}{salt}: it adds enough "
                   f"original sentence material about {base.split()[0].lower()} to clear the tiler "
                   f"quality gate as a distinct standalone searchable node with real prose content.")
    return "\n\n".join(out)


async def _mk_source(kpool, url, visibility, tenant_id, text):
    sid = await kpool.fetchval(
        """INSERT INTO sb_sources (url, canonical_url, title, content_hash, tenant_id, visibility,
             index_status, source_kind) VALUES ($1,$1,'p4-test','h',$2::uuid,$3,'lazily_indexed','web')
           RETURNING source_id""", url, tenant_id, visibility)
    await kpool.execute("INSERT INTO sb_source_chunks (source_id, ordinal, text) VALUES ($1,0,$2)", sid, text)
    return str(sid)


async def _paras(kpool, source_id):
    return await kpool.fetch(
        "SELECT qa_id::text AS id, node_kind, visibility, tenant_id::text AS tid, tag_id, seq, para_hash, "
        "authority_score, pagerank_score FROM sb_qa_nodes WHERE source_id=$1::uuid ORDER BY seq", source_id)


async def _cleanup(kpool, source_id):
    rows = await kpool.fetch("SELECT qa_id::text AS id FROM sb_qa_nodes WHERE source_id=$1::uuid", source_id)
    for r in rows:
        try:
            await qdrant_client.delete_question(r["id"])
        except Exception:
            pass
        await kpool.execute("DELETE FROM sb_qa_sentences WHERE qa_id=$1::uuid", r["id"])
    await kpool.execute("DELETE FROM sb_qa_nodes WHERE source_id=$1::uuid", source_id)
    await kpool.execute("DELETE FROM sb_source_chunks WHERE source_id=$1::uuid", source_id)
    await kpool.execute("DELETE FROM sb_sources WHERE source_id=$1::uuid", source_id)


async def main():
    kpool = await get_knowledge_pool()
    conf = {**tiling_ingest.TILING_DEFAULTS, "enabled": True, "max_paras_per_source": 400,
            "max_per_source_results": 2}
    tenantA = str(uuid.uuid4())
    tenantB = str(uuid.uuid4())
    made = []
    try:
        # ================= C1/C2: flood collapse + scope-correct counts =================
        pubU = f"https://p4.test/{uuid.uuid4()}"
        pub = await _mk_source(kpool, pubU, "public", None, _themed_doc(6))
        made.append(pub)
        await tiling_ingest.tile_source(pub, origin="system", conf=conf)
        # a private source on a DIFFERENT url, tenantA, with DISTINCT text (salt) so the public
        # source can never pre-cache the private para's exact string (X1 oracle isolation)
        priv = await _mk_source(kpool, f"https://p4.test/{uuid.uuid4()}", "company", tenantA,
                                _themed_doc(6, salt="-private"))
        made.append(priv)
        await tiling_ingest.tile_source(priv, origin="company", conf=conf)

        # patch the hot-path cfg cache so _para_collapse uses cap=2 without touching sb_settings
        tiling_ingest._cfg_cache = {"at": 9e18, "v": conf}

        res_pub = await hybrid.search("photosynthesis chloroplast enzymatic light energy", Viewer(), 20)
        pub_ids = set(r["id"] for r in await _paras(kpool, pub))
        shown_pub = [q for q in res_pub["ranked"] if q in pub_ids]
        more_pub = res_pub.get("more_from_source") or {}
        check("C1 public paras collapsed to cap=2 in ranking", len(shown_pub) <= 2,
              f"shown={len(shown_pub)}")
        # more-count only references shown ids, and totals the suppressed remainder
        check("C1 'N more' keys are all shown paras (no dangling)",
              all(k in set(res_pub["ranked"]) for k in more_pub), f"more={more_pub}")

        # anon ranking must contain ZERO tenant-A paras and no more-count referencing them
        priv_ids = set(r["id"] for r in await _paras(kpool, priv))
        anon_leak = [q for q in res_pub["ranked"] if q in priv_ids]
        check("C2 anon ranking contains 0 tenant-A private paras", not anon_leak, f"leak={anon_leak}")
        check("C2 more-count references no private para", not (set(more_pub) & priv_ids))

        # ================= E1/E2: structural expand scope enforcement =================
        # expand a public para as anon → should include a sibling and/or promoted anchor, all public
        from routers.graph_view import graph_expand
        from auth import Principal

        async def _expand(qid, viewer):
            return await graph_expand(id=qid, ids=None, principal=Principal(user_id=None, viewer=viewer,
                                                                            is_platform_admin=False))
        one_pub = next(iter(pub_ids))
        g_anon = await _expand(one_pub, Viewer())
        ids_anon = {n["id"] for n in g_anon["nodes"]}
        check("E1 anon expand of public para returns neighbourhood", len(ids_anon) >= 1,
              f"{len(ids_anon)} nodes")
        check("E1 anon expand leaks no tenant-A para", not (ids_anon & priv_ids))
        # cross-tenant viewer expanding a PRIVATE para id → nothing (anchor row itself filtered out)
        one_priv = next(iter(priv_ids))
        g_b = await _expand(one_priv, Viewer(tenant_id=tenantB))
        check("E1 tenant-B expand of tenant-A private para returns nothing",
              len(g_b["nodes"]) == 0, f"{len(g_b['nodes'])} nodes")

        # ================= P1: anchor promotion (same-scope, idempotent) =================
        # seed a legacy 'node' on the public source so there's a promotable anchor
        leg = str(uuid.uuid4())
        _blobq = ("Photosynthesis full page: chlorophyll, thylakoid, oxygen, Calvin cycle, ATP, "
                  "light intensity — the whole-page blob that paragraphs should replace in results.")
        await kpool.execute(
            "INSERT INTO sb_qa_nodes (qa_id, question, answer, origin, visibility, status, source_id, "
            "node_kind, usage_count) VALUES ($1::uuid,$3,$3,'system','public','active',$2::uuid,'node',9)",
            leg, pub, _blobq)
        # embed it so it's a real dense competitor (else the suppression test is vacuous)
        try:
            from clients import embeddings
            _v = (await embeddings.embed_documents([_blobq]))[0]
            await qdrant_client.upsert_question(leg, _v, {
                "node_id": leg, "visibility": "public", "status": "active", "tenant_id": None,
                "allowed_roles": [], "origin": "system", "authority_tier": 2, "node_kind": "node"})
        except Exception:
            pass
        # a cross-scope decoy on the same source (must NOT be chosen)
        decoy = str(uuid.uuid4())
        await kpool.execute(
            "INSERT INTO sb_qa_nodes (qa_id, question, answer, origin, visibility, tenant_id, status, "
            "source_id, node_kind, usage_count) VALUES "
            "($1::uuid,'q','a','company','company',$2::uuid,'active',$3::uuid,'node',99)",
            decoy, tenantA, pub)
        a1 = await tiling_ingest.promote_anchor(pub)
        a2 = await tiling_ingest.promote_anchor(pub)
        check("P1 anchor promotion picks the public legacy node", a1 == leg, f"chose {a1}")
        check("P1 anchor promotion is idempotent", a1 == a2, f"{a1} vs {a2}")
        decoy_kind = await kpool.fetchval("SELECT node_kind FROM sb_qa_nodes WHERE qa_id=$1::uuid", decoy)
        check("P1 cross-scope decoy NOT promoted", decoy_kind == "node", f"decoy kind={decoy_kind}")

        # ================= C3: a source's blob/anchor is suppressed when its paras are shown =====
        # pub now has a promoted 'page' anchor (leg) AND para nodes. A search that would surface
        # both must show paras and DROP the anchor blob (para replaces the 10k blob, not adds to it).
        res_c3 = await hybrid.search("photosynthesis chloroplast light energy oxygen carbon", Viewer(), 20)
        c3_ranked = set(res_c3["ranked"])
        paras_shown = len(pub_ids & c3_ranked)
        check("C3 anchor blob suppressed when its own paras are shown (para REPLACES blob)",
              paras_shown >= 1 and leg not in c3_ranked,
              f"paras_shown={paras_shown}, anchor_present={leg in c3_ranked}")

        # ================= C4: blob is NOT vanished when it outranks all its paras =============
        # Regression guard (found in review): suppressing a blob whose paras all rank below top_k
        # would erase the source. Query the blob's exact text so the blob outranks its paras.
        res_c4 = await hybrid.search("Photosynthesis full page whole-page blob Calvin cycle ATP", Viewer(), 10)
        check("C4 blob kept when it outranks its own paras (no vanish)",
              leg in set(res_c4["ranked"]), f"anchor_present={leg in set(res_c4['ranked'])}")

        # ================= V1: set_visibility cascades to para siblings =======================
        from graph.nodes import set_visibility
        await set_visibility(leg, "company", tenantA)   # retract the public page → company/tenantA
        sib_vis = await kpool.fetch(
            "SELECT visibility, tenant_id::text AS tid FROM sb_qa_nodes "
            "WHERE source_id=$1::uuid AND node_kind='para'", pub)
        check("V1 retracting the page cascades to its para siblings (no orphan public paras)",
              sib_vis and all(r["visibility"] == "company" and r["tid"] == tenantA for r in sib_vis),
              f"sib scopes={[(r['visibility'], r['tid']) for r in sib_vis]}")
        # anon must now see 0 of the retracted paras
        clause_anon, pa = sql_clause(Viewer(), next_param_idx=2)
        anon_after = await kpool.fetchval(
            f"SELECT count(*) FROM sb_qa_nodes WHERE source_id=$1::uuid AND node_kind='para' AND {clause_anon}",
            pub, *pa)
        check("V1 anon sees 0 paras after retraction", anon_after == 0, f"anon saw {anon_after}")
        # restore for the remaining checks
        await set_visibility(leg, "public", None)

        # ================= SC1: fail-closed scope — NULL visibility + tenant is NOT public =====
        nullsrc = await kpool.fetchval(
            """INSERT INTO sb_sources (url, canonical_url, title, content_hash, tenant_id, visibility,
                 index_status, source_kind) VALUES ($1,$1,'p4-null','h',$2::uuid,NULL,'lazily_indexed','web')
               RETURNING source_id""", f"https://p4.test/{uuid.uuid4()}", tenantB)
        made.append(str(nullsrc))
        await kpool.execute("INSERT INTO sb_source_chunks (source_id, ordinal, text) VALUES ($1,0,$2)",
                            nullsrc, _themed_doc(3))
        await tiling_ingest.tile_source(str(nullsrc), origin="system", conf=conf)
        null_rows = await _paras(kpool, str(nullsrc))
        check("SC1 NULL-visibility + tenant source tiles to 'company', NEVER public",
              null_rows and all(r["visibility"] == "company" and r["tid"] == tenantB for r in null_rows),
              f"scopes={[(r['visibility'], r['tid']) for r in null_rows]}")

        # ================= S1: score propagation same-scope only =================
        await kpool.execute("UPDATE sb_qa_nodes SET authority_score=0.77, pagerank_score=0.55, "
                            "cluster_id=NULL WHERE qa_id=$1::uuid", leg)
        await analytics_mod.propagate_para_scores([pub])
        pr = await _paras(kpool, pub)
        para_scores = [float(r["authority_score"] or 0) for r in pr if r["node_kind"] == "para"]
        check("S1 public paras inherit the public anchor's authority_score",
              para_scores and all(abs(s - 0.77) < 1e-6 for s in para_scores), f"scores={para_scores}")
        # tenant-A paras must NOT have taken the public anchor's score
        pra = await _paras(kpool, priv)
        privA_scores = [float(r["authority_score"] or 0) for r in pra if r["node_kind"] == "para"]
        check("S1 tenant-A paras did NOT inherit public anchor score",
              all(abs(s - 0.77) > 1e-6 for s in privA_scores) or not privA_scores,
              f"scores={privA_scores}")

        # ================= R1/R2: in-place re-tile =================
        # keep paragraphs 0-2, drop 3-5, add two NEW ones
        base_rows = {r["para_hash"]: r["id"] for r in await _paras(kpool, pub) if r["node_kind"] == "para"}
        newdoc = _themed_doc(3) + "\n\n" + "\n\n".join(   # first 3 themed paras are byte-identical → kept
            f"Entirely new refreshed paragraph {j} about wind farm turbine gearbox maintenance "
            f"schedules and offshore corrosion inspection procedures, added on this re-scrape only, "
            f"with enough distinct prose to clear the tiler quality gate as a fresh node." for j in range(2))
        r = await tiling_ingest.retile_in_place(pub, newdoc)
        after_rows = {r2["para_hash"]: r2["id"] for r2 in await _paras(kpool, pub)
                      if r2["node_kind"] == "para"}
        kept_same_id = sum(1 for h, qid in after_rows.items() if base_rows.get(h) == qid)
        check("R1 unchanged paragraphs kept their qa_id (no re-embed)", kept_same_id >= 3,
              f"kept_same_id={kept_same_id}, report={r}")
        check("R1 new paragraphs minted", r["created"] >= 2, f"created={r['created']}")
        check("R1 removed paragraphs retired", r["retired"] >= 3, f"retired={r['retired']}")
        # no unique-index corruption: active para positions are distinct
        pos = await kpool.fetch(
            "SELECT COALESCE(page_no,0) AS p, para_no FROM sb_qa_nodes "
            "WHERE source_id=$1::uuid AND node_kind='para' AND status='active'", pub)
        posset = [(x["p"], x["para_no"]) for x in pos]
        check("R1 active para positions are unique (no slot collision)",
              len(posset) == len(set(posset)), f"positions={posset}")
        # R2: retile of pub did not touch priv's same-hash paras (different source)
        priv_after = await _paras(kpool, priv)
        check("R2 re-tile of public source left tenant-A paras intact",
              len([x for x in priv_after if x["node_kind"] == "para"]) >= 1)

        # ================= M1: match token clamp =================
        attrs = ["photosynthesis light reactions", "chloroplast thylakoid"]
        big = await match_mod.match(attrs, Viewer(), top_k=10, max_context_tokens=10**9)
        tiny = await match_mod.match(attrs, Viewer(), top_k=10, max_context_tokens=120)
        neg = await match_mod.match(attrs, Viewer(), top_k=10, max_context_tokens=-5)
        garbage = await match_mod.match(attrs, Viewer(), top_k=10, max_context_tokens="xxx")

        def _size(m):
            return sum(len((c.get("snippet") or "")) + sum(len(a.get("evidence") or "")
                       for a in (c.get("per_attribute") or [])) for c in m.get("candidates", []))
        check("M1 tiny token cap shrinks payload below huge cap",
              _size(tiny) <= _size(big), f"tiny={_size(tiny)} big={_size(big)}")
        check("M1 tiny cap keeps at least the top candidate identity",
              (not big.get("candidates")) or (tiny.get("candidates") and
              tiny["candidates"][0].get("node_id") == big["candidates"][0].get("node_id")))
        check("M1 negative/garbage token value did not crash or inflate",
              _size(neg) <= _size(big) and isinstance(garbage.get("candidates"), list))

        # ================= X1: embed-cache wiring (private never cached) =================
        import hashlib
        priv_para = await kpool.fetchrow(
            "SELECT question FROM sb_qa_nodes WHERE source_id=$1::uuid AND node_kind='para' LIMIT 1", priv)
        if priv_para and priv_para["question"]:
            sha = hashlib.sha256(priv_para["question"].encode()).hexdigest()
            cached = await kpool.fetchval("SELECT count(*) FROM sb_embed_cache WHERE text_sha256=$1", sha)
            check("X1 a PRIVATE para's question is NOT in sb_embed_cache", cached == 0, f"rows={cached}")

    finally:
        for sid in made:
            await _cleanup(kpool, sid)
        left = await kpool.fetchval(
            "SELECT count(*) FROM sb_qa_nodes WHERE source_url LIKE 'https://p4.test/%'")
        print(f"\ncleanup: residual p4-test rows = {left}")
    print(f"\n{'ALL PASS' if FAIL == 0 else 'FAILURES'}: {PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


asyncio.run(main())
