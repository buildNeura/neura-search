"""
Analysis Workbench — supervised Predict/Tag (P5).

The user tags a few nodes; a weighted k-NN classifier over the Voyage embeddings predicts a label +
confidence for every unlabeled node, and reports leave-one-out accuracy on the labeled set. No LLM —
just embedding similarity (Orange's "Predictions" via a kNN learner, adapted to documents).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from models import Viewer
from graph import edges as edges_mod
from clients import qdrant_client


async def predict_labels(viewer: Viewer, ids: list[str], labeled: dict[str, str], k: int = 5) -> dict[str, Any]:
    ids = [str(i) for i in (ids or []) if i]
    labeled = {str(i): str(v) for i, v in (labeled or {}).items() if i and v}
    # permission-scope the universe to what the viewer can see
    graph = await edges_mod.get_subgraph(viewer, list(set(ids) | set(labeled)))
    visible = {n["id"] for n in graph["nodes"]}
    ids = [i for i in ids if i in visible]
    labeled = {i: v for i, v in labeled.items() if i in visible}
    classes = sorted(set(labeled.values()))
    if len(classes) < 2 or len(labeled) < 2:
        return {"ok": False, "reason": "Tag at least 2 nodes across at least 2 labels."}
    vecs = await qdrant_client.retrieve_vectors(list(set(ids) | set(labeled)))
    lab_ids = [i for i in labeled if i in vecs]
    if len(lab_ids) < 2:
        return {"ok": False, "reason": "Tagged nodes have no embeddings yet."}
    try:
        from analysis import ml
        L = np.asarray([vecs[i] for i in lab_ids], dtype=float)
        Ln = L / (np.linalg.norm(L, axis=1, keepdims=True) + 1e-9)
        labs = [labeled[i] for i in lab_ids]

        # predict each unlabeled visible node
        pred_ids = [i for i in ids if i not in labeled and i in vecs]
        preds: dict[str, dict] = {}
        if pred_ids:
            res = ml.knn_classify([vecs[i] for i in lab_ids], labs, [vecs[i] for i in pred_ids], k=min(k, len(lab_ids)))
            for i, (lab, conf) in zip(pred_ids, res):
                preds[i] = {"label": lab, "conf": conf}

        # leave-one-out accuracy on the labeled set
        correct, total = 0, 0
        for idx in range(len(lab_ids)):
            mask = [j for j in range(len(lab_ids)) if j != idx]
            sims = Ln[mask] @ Ln[idx]
            order = np.argsort(sims)[::-1][:min(k, len(mask))]
            score: dict = {}
            for o in order:
                score[labs[mask[int(o)]]] = score.get(labs[mask[int(o)]], 0.0) + float(sims[int(o)])
            if score:
                pred = max(score.items(), key=lambda kv: kv[1])[0]
                total += 1
                correct += int(pred == labs[idx])
        acc = round(correct / total, 3) if total else None
        counts: dict = {}
        for p in preds.values():
            counts[p["label"]] = counts.get(p["label"], 0) + 1
        return {"ok": True, "classes": classes, "accuracy": acc, "labeled": len(lab_ids),
                "predicted": len(preds), "counts": counts, "predictions": preds}
    except Exception as e:
        logger.warning(f"predict failed: {e}")
        return {"ok": False, "reason": "Prediction failed."}
