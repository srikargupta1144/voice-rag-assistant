"""
File: tests/functional/test_added_documents_real.py

Description:
    Functional test of adding and deleting documents with the real embedding model and
    re-ranker (marker "models"). It runs the whole Knowledge base cycle through Services,
    exactly as the web page does, on a copy of the sample documents in a temporary folder,
    and checks both golden sets at every step:

        1. samples only     -> eval/questions.jsonl meets eval/baseline.json, and no
                               added-documents question finds an added document
        2. upload + rebuild -> eval/questions.jsonl still meets eval/baseline.json (new
                               documents must not push sample answers out of the top 5),
                               and eval/questions_added_docs.jsonl meets
                               eval/baseline_added_docs.json
        3. delete + rebuild -> the index holds no chunk of the deleted documents and the
                               sample results are exactly those of step 1

Flow:
    pytest -m models tests/functional/test_added_documents_real.py
        -> Services.ingest() -> eval.retrieval_eval.evaluate()      (step 1)
        -> Services.upload_documents(eval/added_docs/*) -> ingest -> evaluate   (step 2)
        -> Services.delete_document() -> ingest -> evaluate          (step 3)

Libraries used:
    __future__ - standard library; postponed evaluation of type annotations
    json - standard library; reads the baselines
    shutil - standard library; copies the sample documents
    pytest - third party; marker and fixtures
    api.services - project; Services, the same code the routes call
    configs - project; REPO path
    eval.dataset - project; load_questions and is_relevant
    eval.retrieval_eval - project; evaluate
    retrieval.retriever - project; load_retriever
    tests.functional.conftest - project; make_settings and DOCS_DIR

Created by: Srikar Gupta
Created date: 2026-12-08
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:
    2026-12-08  Srikar Gupta  First version.
"""

from __future__ import annotations

import json
import shutil

import pytest

from api.services import Services
from configs import REPO
from eval.dataset import load_questions
from eval.retrieval_eval import evaluate
from retrieval.retriever import load_retriever
from tests.functional.conftest import DOCS_DIR, make_settings

pytestmark = pytest.mark.models

ADDED_DIR = REPO / "eval" / "added_docs"
ADDED_FILES = ["kova_travel_cover.md", "acme_bicycle_insurance.pdf"]
BASE = json.loads((REPO / "eval" / "baseline.json").read_text(encoding="utf-8"))
ADDED = json.loads((REPO / "eval" / "baseline_added_docs.json").read_text(encoding="utf-8"))
TOL = 1e-3  # float rounding only; any real drop fails


def run_eval(settings, questions, encoder, reranker) -> dict:
    """
    Function name: run_eval
    Purpose: Evaluate dense, BM25, hybrid and full retrieval on the current on-disk index,
        reusing the session's loaded models.
    Parameters:
        settings (Settings): settings that point at the temporary index
        questions (list[Question]): golden questions
        encoder (Encoder): loaded embedding model
        reranker (Reranker): loaded re-ranker
    Returns:
        dict: the eval.retrieval_eval results document
    """
    retriever = load_retriever(settings, encoder=encoder, reranker=reranker)
    return evaluate(
        ["dense", "bm25", "hybrid", "full"],
        questions=questions,
        settings=settings,
        retriever=retriever,
    )


def test_add_and_delete_documents_keeps_both_golden_sets(tmp_path, real_retriever, monkeypatch):
    """
    Function name: test_add_and_delete_documents_keeps_both_golden_sets
    Purpose: Run the three steps in the module description and check every golden-set
        promise at each step.
    Parameters:
        tmp_path (Path): pytest temporary folder.
        real_retriever (HybridRetriever): session retriever; its models are reused.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    import retrieval.embeddings

    encoder, reranker = real_retriever.encoder, real_retriever.reranker
    monkeypatch.setattr(retrieval.embeddings, "get_encoder", lambda s: encoder)
    shutil.copytree(DOCS_DIR, tmp_path / "docs")
    settings = make_settings(
        paths={
            "docs_dir": str(tmp_path / "docs"),
            "uploads_dir": str(tmp_path / "uploads"),
            "index_dir": str(tmp_path / "index"),
            "seed_index_dir": None,
        }
    )
    svc = Services(settings)
    base_q = load_questions(REPO / "eval" / "questions.jsonl")
    added_q = load_questions(REPO / "eval" / "questions_added_docs.jsonl")

    # Step 1: samples only.
    svc.ingest()
    step1 = run_eval(settings, base_q, encoder, reranker)
    assert step1["recall_at_5"] >= BASE["recall_at_5"] - TOL
    assert step1["mrr_at_10"] >= BASE["mrr_at_10"] - TOL
    r1 = load_retriever(settings, encoder=encoder, reranker=reranker)
    for q in added_q:
        hits = r1.retrieve(q.question, mode="full", top_k=5)
        assert all(h.chunk.source not in ADDED_FILES for h in hits), q.id

    # Step 2: upload through the same code the page uses, then rebuild.
    results = svc.upload_documents(
        [(n, (ADDED_DIR / n).read_bytes()) for n in ADDED_FILES], replace=False
    )
    assert [(r["name"], r["ok"]) for r in results] == [(n, True) for n in ADDED_FILES]
    manifest = svc.ingest()
    assert manifest["skipped"] == []
    assert set(ADDED_FILES) <= set(manifest["sources"])
    assert {d["status"] for d in svc.documents()["documents"]} == {"indexed"}

    step2_base = run_eval(settings, base_q, encoder, reranker)
    assert step2_base["recall_at_5"] >= BASE["recall_at_5"] - TOL, step2_base["modes"]["full"]
    assert step2_base["mrr_at_10"] >= BASE["mrr_at_10"] - TOL, step2_base["modes"]["full"]
    step2_added = run_eval(settings, added_q, encoder, reranker)
    full = step2_added["modes"]["full"]
    assert full["recall_at_5"] >= ADDED["recall_at_5"] - TOL, full["misses"]
    assert full["mrr_at_10"] >= ADDED["mrr_at_10"] - TOL, full["misses"]
    hybrid = step2_added["modes"]["hybrid"]
    assert hybrid["recall_at_5"] >= ADDED["hybrid_recall_at_5"] - TOL, hybrid["misses"]

    # Step 3: delete both and rebuild; the index must be back to the samples only.
    for name in ADDED_FILES:
        svc.delete_document(name)
    listing = {d["name"]: d["status"] for d in svc.documents()["documents"]}
    assert {listing[n] for n in ADDED_FILES} == {"removed"}
    manifest = svc.ingest()
    assert not set(ADDED_FILES) & set(manifest["sources"])
    r3 = load_retriever(settings, encoder=encoder, reranker=reranker)
    assert all(c.source not in ADDED_FILES for c in r3.chunks)
    step3 = run_eval(settings, base_q, encoder, reranker)
    for mode in ("dense", "bm25", "hybrid", "full"):
        assert step3["modes"][mode]["recall_at_5"] == step1["modes"][mode]["recall_at_5"], mode
        assert step3["modes"][mode]["mrr_at_10"] == step1["modes"][mode]["mrr_at_10"], mode
