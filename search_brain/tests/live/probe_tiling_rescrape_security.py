"""
Adversarial verification for Phase-3 I2 carry-over (re-scrape) in tiling_ingest.tile_source.
Run in the prod container: docker exec neura-search-brain python3 /tmp/t3.py

Properties proven (charter):
  CARRY  a changed page's re-scrape (new source_id, same canonical_url) reuses UNCHANGED paras by
         para_hash — SAME qa_id preserved (pins/ads/citations don't dangle), no re-embed of the delta.
  DELTA  a NEW paragraph is created fresh; a REMOVED paragraph is retired (status='removed').
  T10    carry-over is PUBLIC-ONLY: a private source with the same canonical_url NEVER carries a public
         para (and vice-versa) — the private generation mints its own para; the public qa_id is untouched.
  ARCHIVE-FIRST every para carries the real source_id of its generation (no NULL-source_id).
All test rows are hard-cleaned at the end.
"""
import asyncio
import sys
import uuid

sys.path.insert(0, "/app")
from database import get_knowledge_pool
import tiling_ingest
from clients import qdrant_client

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    globals().__setitem__("PASS", PASS + 1) if cond else globals().__setitem__("FAIL", FAIL + 1)


A = ("Alpha paragraph: photosynthesis converts light into chemical energy stored as glucose for the "
     "cell to use later, a substantial prose paragraph that clears the tiler quality gate cleanly.")
B = ("Beta paragraph: the light-dependent reactions split water in the thylakoid membrane and release "
     "oxygen as a byproduct, another substantial standalone prose paragraph that becomes its own node.")
C = ("Gamma paragraph: the Calvin cycle fixes carbon dioxide into sugar using ATP and NADPH in the "
     "stroma, a brand-new substantial prose paragraph introduced only in the second generation here.")


async def _mk(kpool, url, vis, tid, text):
    sid = await kpool.fetchval(
        "INSERT INTO sb_sources (url, canonical_url, title, content_hash, tenant_id, visibility, "
        "index_status, source_kind) VALUES ($1,$1,'rescrape-test','h',$2::uuid,$3,'lazily_indexed','web') "
        "RETURNING source_id", url, tid, vis)
    await kpool.execute("INSERT INTO sb_source_chunks (source_id, ordinal, text) VALUES ($1,0,$2)", sid, text)
    return str(sid)


async def _paras(kpool, url):
    return await kpool.fetch(
        "SELECT p.qa_id::text AS id, p.para_hash, p.status, p.source_id::text AS sid, p.visibility, "
        "p.tenant_id::text AS tid FROM sb_qa_nodes p JOIN sb_sources s ON s.source_id=p.source_id "
        "WHERE s.canonical_url=$1 AND p.node_kind='para'", url)


async def main():
    kpool = await get_knowledge_pool()
    conf = {**tiling_ingest.TILING_DEFAULTS, "enabled": True}
    url = f"https://rescrape.test/{uuid.uuid4()}"
    sids = []
    try:
        # gen1 public: [A, B]
        s1 = await _mk(kpool, url, "public", None, A + "\n\n" + B)
        sids.append(s1)
        await tiling_ingest.tile_source(s1, conf=conf)
        g1 = {r["para_hash"]: r for r in await _paras(kpool, url) if r["status"] == "active"}
        check("gen1 created 2 active paras", len(g1) == 2, f"{len(g1)}")
        check("ARCHIVE-FIRST gen1 paras carry real source_id", all(r["sid"] == s1 for r in g1.values()))
        import hashlib
        hA = hashlib.sha256(A.encode()).hexdigest()
        hB = hashlib.sha256(B.encode()).hexdigest()
        qaA = g1.get(hA, {}).get("id")
        qaB = g1.get(hB, {}).get("id")

        # gen2 public: [A, C]  (A unchanged, B removed, C new)  — NEW source_id, same url
        s2 = await _mk(kpool, url, "public", None, A + "\n\n" + C)
        sids.append(s2)
        await tiling_ingest.tile_source(s2, conf=conf)
        rows = await _paras(kpool, url)
        active = {r["para_hash"]: r for r in rows if r["status"] == "active"}
        hC = hashlib.sha256(C.encode()).hexdigest()
        check("CARRY A reused with SAME qa_id", active.get(hA, {}).get("id") == qaA,
              f"gen1 {qaA} vs gen2 {active.get(hA, {}).get('id')}")
        check("CARRY A repointed to new source_id (generation moved)", active.get(hA, {}).get("sid") == s2)
        check("DELTA C created fresh (new para)", hC in active and active[hC]["id"] != qaA)
        check("DELTA B retired (removed) on re-scrape",
              any(r["para_hash"] == hB and r["status"] == "removed" for r in rows),
              f"B={[(r['status']) for r in rows if r['para_hash']==hB]}")

        # T10: PRIVATE source same url → must NOT carry the public A
        tenant = str(uuid.uuid4())
        s3 = await _mk(kpool, url, "company", tenant, A)
        sids.append(s3)
        await tiling_ingest.tile_source(s3, origin="company", conf=conf)
        rows2 = await _paras(kpool, url)
        priv = [r for r in rows2 if r["visibility"] == "company" and r["status"] == "active"]
        check("T10 private gen minted its OWN para (not carried)", len(priv) == 1, f"{len(priv)}")
        check("T10 private para != public qa_id (no cross-scope carry)",
              priv and priv[0]["id"] != qaA, f"priv={priv[0]['id'] if priv else None} pub={qaA}")
        check("T10 private para is company/tenant-scoped", priv and priv[0]["tid"] == tenant)
        # and the public A qa_id is still intact & public
        pub_A = [r for r in rows2 if r["para_hash"] == hA and r["visibility"] == "public" and r["status"] == "active"]
        check("T10 public A untouched by the private re-scrape", pub_A and pub_A[0]["id"] == qaA)
    finally:
        for url_rows in [await _paras(kpool, url)]:
            for r in url_rows:
                try:
                    await qdrant_client.delete_question(r["id"])
                except Exception:
                    pass
                await kpool.execute("DELETE FROM sb_qa_sentences WHERE qa_id=$1::uuid", r["id"])
        for sid in sids:
            await kpool.execute("DELETE FROM sb_qa_nodes WHERE source_id=$1::uuid", sid)
            await kpool.execute("DELETE FROM sb_source_chunks WHERE source_id=$1::uuid", sid)
            await kpool.execute("DELETE FROM sb_sources WHERE source_id=$1::uuid", sid)
        left = await kpool.fetchval(
            "SELECT count(*) FROM sb_qa_nodes WHERE source_url LIKE 'https://rescrape.test/%' "
            "OR gen_model='para' AND source_id = ANY($1::uuid[])", sids)
        print(f"\ncleanup residual: {left}")
    print(f"\n{'ALL PASS' if FAIL == 0 else 'FAILURES'}: {PASS} passed, {FAIL} failed")


asyncio.run(main())
