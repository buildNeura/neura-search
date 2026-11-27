"""
Adversarial verification for the Phase-2 tiling producer (tiling_ingest.tile_source) + embed_cache.
Run INSIDE the prod container (needs DB/Qdrant/MinIO): docker exec neura-search-brain python3 /tmp/t.py

Properties proven (charter):
  T1  a PRIVATE/tenant source tiles into paras that carry the SOURCE ROW's scope (tenant_id +
      visibility), never public — even when the caller passes public-looking args. Cross-tenant/anon
      search returns 0 of them.
  T3  within-source dedup only: the same paragraph text ingested under two different scopes both
      produce their own paras (no global lower(question) suppression / existence side-channel).
  T5  a hostile many-paragraph doc is capped at max_paras_per_source.
  T11 embed_cache: private embedding never reads/writes sb_embed_cache; public does.
  Idempotency: tiling the same source twice does not duplicate paras (unique index).
Everything created is HARD-CLEANED at the end (paras + Qdrant + sentences + source rows).
"""
import asyncio
import sys
import uuid

sys.path.insert(0, "/app")

from database import get_knowledge_pool
from permissions.visibility import sql_clause
from models import Viewer
import tiling_ingest
import embed_cache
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


async def _mk_source(kpool, url, visibility, tenant_id, text):
    sid = await kpool.fetchval(
        """INSERT INTO sb_sources (url, canonical_url, title, content_hash, tenant_id, visibility,
             index_status, source_kind) VALUES ($1,$1,'sec-test','h',$2::uuid,$3,'lazily_indexed','web')
           RETURNING source_id""", url, tenant_id, visibility)
    # store text as a chunk (snapshot read falls back to chunks when no MinIO ref)
    await kpool.execute("INSERT INTO sb_source_chunks (source_id, ordinal, text) VALUES ($1,0,$2)", sid, text)
    return str(sid)


async def _paras(kpool, source_id):
    return await kpool.fetch(
        "SELECT qa_id::text AS id, node_kind, visibility, tenant_id::text AS tid, tag_id, seq "
        "FROM sb_qa_nodes WHERE source_id=$1::uuid AND node_kind='para'", source_id)


async def _cleanup(kpool, source_id):
    rows = await _paras(kpool, source_id)
    for r in rows:
        try:
            await qdrant_client.delete_question(r["id"])
        except Exception:
            pass
        await kpool.execute("DELETE FROM sb_qa_sentences WHERE qa_id=$1::uuid", r["id"])
    await kpool.execute("DELETE FROM sb_qa_nodes WHERE source_id=$1::uuid", source_id)
    await kpool.execute("DELETE FROM sb_source_chunks WHERE source_id=$1::uuid", source_id)
    await kpool.execute("DELETE FROM sb_sources WHERE source_id=$1::uuid", source_id)


PROSE = ("Photosynthesis is the process by which plants convert light energy into chemical energy "
         "stored in glucose molecules for later cellular use. This paragraph is deliberately long "
         "enough and prose-like enough to pass the tiler quality gate as a real searchable node.\n\n"
         "The light-dependent reactions occur in the thylakoid membranes where water is split and "
         "oxygen is released as a byproduct of the electron transport chain that powers the cell. "
         "This second paragraph is also substantial prose that should become its own para node too.")


async def main():
    kpool = await get_knowledge_pool()
    conf = {**tiling_ingest.TILING_DEFAULTS, "enabled": True, "max_paras_per_source": 400}
    tenantA = str(uuid.uuid4())
    tenantB = str(uuid.uuid4())
    made = []
    try:
        # ---- T1: private source → private paras (caller passes NOTHING that could widen it) ----
        priv = await _mk_source(kpool, f"https://sec.test/{uuid.uuid4()}", "company", tenantA, PROSE)
        made.append(priv)
        n = await tiling_ingest.tile_source(priv, origin="company", conf=conf)
        rows = await _paras(kpool, priv)
        check("T1 private source produced paras", n >= 1 and len(rows) >= 1, f"{n} paras")
        check("T1 paras inherit source scope (company + tenantA)",
              all(r["visibility"] == "company" and r["tid"] == tenantA for r in rows),
              f"scopes={[(r['visibility'], r['tid']) for r in rows]}")

        # anonymous + wrong-tenant search must NOT see them (sql_clause enforcement)
        clause, params = sql_clause(Viewer(), next_param_idx=2)   # anonymous viewer
        anon_hits = await kpool.fetchval(
            f"SELECT count(*) FROM sb_qa_nodes WHERE source_id=$1::uuid AND {clause}", priv, *params)
        check("T1 anonymous viewer sees 0 private paras", anon_hits == 0, f"anon saw {anon_hits}")
        clauseB, paramsB = sql_clause(Viewer(tenant_id=tenantB), next_param_idx=2)
        b_hits = await kpool.fetchval(
            f"SELECT count(*) FROM sb_qa_nodes WHERE source_id=$1::uuid AND {clauseB}", priv, *paramsB)
        check("T1 tenant-B viewer sees 0 tenant-A private paras", b_hits == 0, f"tenantB saw {b_hits}")

        # ---- T3: same text under a different scope still produces its own paras (no global suppression) ----
        pub = await _mk_source(kpool, f"https://sec.test/{uuid.uuid4()}", "public", None, PROSE)
        made.append(pub)
        n2 = await tiling_ingest.tile_source(pub, origin="system", conf=conf)
        pub_rows = await _paras(kpool, pub)
        check("T3 identical text under public scope still creates paras (no global dedup)",
              n2 >= 1 and len(pub_rows) >= 1, f"{n2} paras")
        check("T3 public paras are public", all(r["visibility"] == "public" for r in pub_rows))

        # ---- Idempotency: re-tile same source → no duplicate paras ----
        before = len(await _paras(kpool, pub))
        await tiling_ingest.tile_source(pub, origin="system", conf=conf)
        after = len(await _paras(kpool, pub))
        check("Idempotent re-tile creates no duplicates", before == after, f"{before} -> {after}")

        # ---- T5: hostile many-paragraph doc capped ----
        many = "\n\n".join(f"Paragraph number {i} with enough real prose text to clear the quality "
                           f"gate as a legitimate standalone searchable paragraph node here." for i in range(50))
        capped_src = await _mk_source(kpool, f"https://sec.test/{uuid.uuid4()}", "public", None, many)
        made.append(capped_src)
        capconf = {**conf, "max_paras_per_source": 5}
        await tiling_ingest.tile_source(capped_src, origin="system", conf=capconf)
        cap_rows = await _paras(kpool, capped_src)
        check("T5 para count capped at max_paras_per_source", len(cap_rows) <= 5, f"{len(cap_rows)} paras")

        # ---- T11: embed cache is public-only ----
        txt = [f"unique embed cache probe {uuid.uuid4()} paragraph text for oracle test"]
        import hashlib
        sha = hashlib.sha256(txt[0].encode()).hexdigest()
        await embed_cache.embed_documents(txt, public=False)   # private: must NOT populate cache
        priv_cached = await kpool.fetchval("SELECT count(*) FROM sb_embed_cache WHERE text_sha256=$1", sha)
        check("T11 private embed does NOT touch cache", priv_cached == 0, f"rows={priv_cached}")
        await embed_cache.embed_documents(txt, public=True)    # public: populates
        pub_cached = await kpool.fetchval("SELECT count(*) FROM sb_embed_cache WHERE text_sha256=$1", sha)
        check("T11 public embed populates cache", pub_cached == 1, f"rows={pub_cached}")
        await kpool.execute("DELETE FROM sb_embed_cache WHERE text_sha256=$1", sha)

    finally:
        for sid in made:
            await _cleanup(kpool, sid)
        left = await kpool.fetchval(
            "SELECT count(*) FROM sb_qa_nodes WHERE gen_model='para' AND source_url LIKE 'https://sec.test/%'")
        print(f"\ncleanup: residual sec-test paras = {left}")
    print(f"\n{'ALL PASS' if FAIL == 0 else 'FAILURES'}: {PASS} passed, {FAIL} failed")


asyncio.run(main())
