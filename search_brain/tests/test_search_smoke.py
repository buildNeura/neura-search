"""Pure-logic unit tests (no DB/Qdrant needed)."""
from retrieval.hybrid import _rrf_scores
from retrieval import confidence
from permissions.visibility import sql_clause
from generation.qa_pipeline import _coerce_entities
from models import Viewer


def test_rrf_orders_by_fused_rank():
    dense = [("a", 0.9), ("b", 0.8)]
    lexical = ["b", "c"]
    scores = _rrf_scores(dense, lexical)
    ranked = sorted(scores, key=scores.get, reverse=True)
    assert ranked[0] == "b"                # found by both channels → fused first
    assert set(ranked) == {"a", "b", "c"}  # union of both sources


def test_confidence_gate_honest_miss():
    # No candidates -> not matched.
    matched, conf, top = confidence.assess([], {})
    assert matched is False and conf == 0.0 and top is None
    # Strong dense match -> matched.
    matched, conf, top = confidence.assess(["a"], {"a": 0.71})
    assert matched is True and top == "a" and conf == 0.71


def test_sql_clause_public_only_for_anonymous():
    clause, params = sql_clause(Viewer(), next_param_idx=2)
    assert "visibility = 'public'" in clause
    assert params == []


def test_sql_clause_includes_tenant_and_roles():
    clause, params = sql_clause(Viewer(tenant_id="t1", roles=["admin"]), next_param_idx=2)
    assert "company" in clause and "role" in clause
    assert params[0] == "t1" and params[1] == ["admin"]


def test_coerce_entities():
    assert _coerce_entities(["A", " b ", ""]) == ["a", "b"]
    assert _coerce_entities("x, y, z") == ["x", "y", "z"]
    assert _coerce_entities(None) == []
