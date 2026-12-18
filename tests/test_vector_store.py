"""Tests for harness_lm.vector_store (features RET-001 .. RET-007)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import pytest

from harness_lm import vector_store as vs
from harness_lm.vector_store import (
    BM25Index,
    FaissVectorStore,
    assess_retrieval_confidence,
    compute_corpus_hash,
    l2_normalize,
    rrf_fuse,
    tokenize_lexical,
)

DOCS4 = [
    "Vector search and dense retrieval use neural representations.",
    "ONNX models with INT8 quantization run fast on edge CPUs.",
    "Mitral stenosis is most commonly caused by rheumatic fever.",
    "Organic farming avoids synthetic pesticides.",
]
EMB4 = np.array(
    [[3.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 4.0]], dtype=np.float32
)


def _okapi(docs_tokens: list[list[str]], query_terms: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Reference Okapi BM25 written straight from context/04 §3."""
    n = len(docs_tokens)
    avgdl = sum(len(t) for t in docs_tokens) / n
    out = []
    for toks in docs_tokens:
        s = 0.0
        for term in dict.fromkeys(query_terms):
            df = sum(1 for d in docs_tokens if term in d)
            if df == 0:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            tf = toks.count(term)
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks) / avgdl))
        out.append(s)
    return out


# ------------------------------------------------------------------------------------------------ RET-001
def test_RET_001_tokenizer_lowercases_and_drops_stopwords_without_fallback():
    assert tokenize_lexical("The INT8 Model, of 2 GPUs!") == ["int8", "model", "2", "gpus"]
    # stopword-only text has no lexical terms (old code fell back to the raw tokens)
    assert tokenize_lexical("what is the") == []
    assert tokenize_lexical("") == []
    assert tokenize_lexical("Tell me about it") == []


def test_RET_001_bm25_matches_hand_computed_okapi():
    docs = [
        "cat cat dog",
        "dog bird",
        "fish fish fish fish cat",
        "the and of",  # only stopwords: length 0
    ]
    bm25 = BM25Index().build(docs)
    toks = [tokenize_lexical(d) for d in docs]
    assert toks[3] == []
    assert bm25.avgdl == pytest.approx(10 / 4)
    for query in ["cat", "dog cat", "fish bird", "cat cat dog", "unknown cat"]:
        expected = _okapi(toks, tokenize_lexical(query))
        np.testing.assert_allclose(bm25.score_all(query), expected, rtol=1e-5, atol=1e-6)
    # Explicit number for one case: N=4, df(cat)=2 -> idf = ln(2.5/2.5 + 1) = ln 2
    dl0, avgdl = 3, 2.5
    expected_cat_doc0 = math.log(2) * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * dl0 / avgdl))
    assert bm25.score_all("cat")[0] == pytest.approx(expected_cat_doc0, rel=1e-5)
    assert bm25.score_all("cat").dtype == np.float32
    assert bm25.score_all("cat").shape == (4,)


def test_RET_001_bm25_search_positive_only_and_descending():
    bm25 = BM25Index().build(DOCS4)
    hits = bm25.search("rheumatic fever mitral stenosis", top_k=3)
    assert hits[0][0] == 2 and len(hits) == 1
    assert bm25.search("excess serotonin side effects", top_k=3) == []
    assert bm25.search("rheumatic", top_k=0) == []
    docs = ["alpha beta", "alpha", "beta gamma alpha alpha", "delta"]
    hits = BM25Index().build(docs).search("alpha", top_k=10)
    assert [i for i, _ in hits] and all(s > 0 for _, s in hits)
    assert 3 not in [i for i, _ in hits]
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_RET_001_stopword_only_query_has_no_lexical_terms():
    bm25 = BM25Index().build(["what is the cause", "how is it done", "a b c"])
    assert np.all(bm25.score_all("what is the") == 0)
    assert bm25.search("what is the how", top_k=5) == []
    assert bm25.max_query_score("what is the") == 0.0


def test_RET_001_max_query_score_bounds_every_document():
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(12)]
    docs = [" ".join(rng.choice(vocab, size=int(rng.integers(1, 30)))) for _ in range(40)]
    bm25 = BM25Index().build(docs)
    for query in ["w1 w2", "w3 w3 w3 w4 w5", "w0 w11 missing", " ".join(vocab)]:
        bound = bm25.max_query_score(query)
        terms = [t for t in dict.fromkeys(tokenize_lexical(query)) if t in bm25.idf]
        assert bound == pytest.approx(sum(bm25.idf[t] * 2.5 for t in terms))
        assert float(bm25.score_all(query).max()) <= bound + 1e-6
    # repeated query terms are counted once, so the bound still holds
    assert bm25.max_query_score("w1 w1 w1") == pytest.approx(bm25.max_query_score("w1"))
    assert bm25.max_query_score("nothing here") == 0.0


def test_RET_001_empty_corpus():
    bm25 = BM25Index().build([])
    assert bm25.score_all("x").shape == (0,)
    assert bm25.search("x") == []


# ------------------------------------------------------------------------------------------------ RET-002
def test_RET_002_rrf_fuse_weighted_formula_and_ties():
    fused = rrf_fuse([[1, 2, 3], [3, 4]], [1.0, 1.0], k=60)
    got = dict(fused)
    assert got[1] == pytest.approx(1 / 61)
    assert got[2] == pytest.approx(1 / 62)
    assert got[3] == pytest.approx(1 / 63 + 1 / 61)
    assert got[4] == pytest.approx(1 / 62)
    assert [d for d, _ in fused] == [3, 1, 2, 4]  # 2 and 4 tie -> first list wins
    weighted = dict(rrf_fuse([[1, 2], [2, 1]], [2.0, 0.5], k=10))
    assert weighted[1] == pytest.approx(2 / 11 + 0.5 / 12)
    assert weighted[2] == pytest.approx(2 / 12 + 0.5 / 11)
    # exact tie across lists: doc of first list first
    assert [d for d, _ in rrf_fuse([[7], [8]], [1.0, 1.0])] == [7, 8]
    # duplicates count once
    assert dict(rrf_fuse([[5, 5]], [1.0]))[5] == pytest.approx(1 / 61)
    assert rrf_fuse([[], []], [1.0, 1.0]) == []
    with pytest.raises(ValueError):
        rrf_fuse([[1]], [1.0, 1.0])
    with pytest.raises(ValueError):
        rrf_fuse([[1]], [-1.0])


def _rare_keyword_store() -> tuple[FaissVectorStore, list[str], np.ndarray, int]:
    """60 docs semantically close to the query (no keyword) + 1 semantically orthogonal rare-keyword doc."""
    dim = 8
    rng = np.random.default_rng(3)
    docs, embs = [], []
    for i in range(60):
        v = np.zeros(dim, dtype=np.float32)
        v[0] = 1.0
        v[1:] = rng.normal(scale=0.05 + 0.02 * i, size=dim - 1)
        docs.append(f"general cardiology overview number {i} about heart failure management")
        embs.append(v)
    rare = np.zeros(dim, dtype=np.float32)
    rare[1] = 1.0  # cosine 0 with the query
    docs.append("Zollinger Ellison syndrome gastrinoma")
    embs.append(rare)
    query = np.zeros(dim, dtype=np.float32)
    query[0] = 1.0
    store = FaissVectorStore(index_type="flat").build(docs, np.stack(embs))
    return store, docs, query, len(docs) - 1


def test_RET_002_bm25_only_doc_enters_hybrid_topk():
    store, _, query, rare_idx = _rare_keyword_store()
    text = "zollinger ellison"
    semantic = store.search(query, top_k=5, query_text=text, mode="semantic")
    assert rare_idx not in [r["index"] for r in semantic]
    # the rare doc is outside the whole semantic candidate pool too (cosine 0, rank 61 of 61 > pool 50)
    assert rare_idx not in store._semantic_ranking(store._query_vector(query), 50)
    hybrid = store.search(query, top_k=5, query_text=text, mode="hybrid")
    ids = [r["index"] for r in hybrid]
    assert rare_idx in ids
    assert len(hybrid) == 5
    rare = hybrid[ids.index(rare_idx)]
    assert rare["score"] == pytest.approx(1 / 61)
    assert rare["bm25_score"] > 0
    assert rare["retrieval_mode"] == "hybrid"
    # the old default lexical_weight=0.35 could never let it in (audit: rrf-lexical-weight-dead)
    old = store.search(query, top_k=5, query_text=text, mode="hybrid", lexical_weight=0.35)
    assert rare_idx not in [r["index"] for r in old]


def test_RET_002_default_weights_are_equal():
    import inspect

    sig = inspect.signature(FaissVectorStore.search)
    assert sig.parameters["semantic_weight"].default == 1.0
    assert sig.parameters["lexical_weight"].default == 1.0
    assert sig.parameters["rrf_k"].default == 60
    assert sig.parameters["candidate_pool"].default is None


def test_RET_002_bm25_rheumatic_query_wins_hybrid():
    store = FaissVectorStore(index_type="hnsw").build(DOCS4, EMB4)
    hits = store.search(np.array([0.8, 0.0, 0.6, 0.0]), query_text="rheumatic fever", top_k=4, mode="hybrid")
    assert hits[0]["text"] == DOCS4[2]
    assert hits[0]["semantic_score"] == pytest.approx(0.6, abs=1e-5)
    assert hits[0]["bm25_score"] > 0


# ------------------------------------------------------------------------------------------------ RET-003
def _scored_corpus():
    rng = np.random.default_rng(11)
    docs = []
    for i in range(40):
        reps = " ".join(["aspirin"] * (1 + i % 4)) if i % 3 == 0 else ""
        docs.append(f"document {i} topic t{i % 7} {reps}".strip())
    embs = rng.normal(size=(40, 16)).astype(np.float32)
    return docs, embs


@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_RET_003_every_mode_reports_exact_cosine_and_full_bm25(index_type):
    docs, embs = _scored_corpus()
    store = FaissVectorStore(index_type=index_type).build(docs, embs)
    ref_bm25 = BM25Index().build(docs)
    q_text = "aspirin t3"
    q_emb = np.random.default_rng(5).normal(size=16).astype(np.float32)
    exact = (l2_normalize(embs) @ l2_normalize(q_emb)[0]).astype(np.float64)
    full_bm25 = ref_bm25.score_all(q_text)
    for mode in ("semantic", "bm25", "hybrid"):
        for pool in (None, 2):
            res = store.search(q_emb, top_k=8, query_text=q_text, mode=mode, candidate_pool=pool)
            assert res, (mode, pool)
            for r in res:
                assert set(r) == {"index", "text", "score", "semantic_score", "bm25_score", "retrieval_mode"}
                assert r["semantic_score"] == pytest.approx(exact[r["index"]], abs=1e-5)
                assert r["bm25_score"] == pytest.approx(float(full_bm25[r["index"]]), rel=1e-6, abs=1e-6)
                assert r["retrieval_mode"] == mode
                assert r["text"] == docs[r["index"]]
            if mode == "semantic":
                assert [r["score"] for r in res] == pytest.approx([r["semantic_score"] for r in res])
            if mode == "bm25":
                assert [r["score"] for r in res] == pytest.approx([r["bm25_score"] for r in res])


def test_RET_003_hybrid_results_outside_one_candidate_list_keep_both_scores():
    docs, embs = _scored_corpus()
    store = FaissVectorStore(index_type="flat").build(docs, embs)
    q_text = "aspirin"
    q_emb = np.random.default_rng(9).normal(size=16).astype(np.float32)
    pool = 3
    exact = l2_normalize(embs) @ l2_normalize(q_emb)[0]
    full = BM25Index().build(docs).score_all(q_text)
    sem_pool = set(np.argsort(-exact)[:pool].tolist())
    lex_pool = {i for i, _ in store.bm25.search(q_text, top_k=pool)}
    res = store.search(q_emb, top_k=6, query_text=q_text, mode="hybrid", candidate_pool=pool)
    ids = {r["index"] for r in res}
    assert ids == sem_pool | lex_pool
    sem_only = [r for r in res if r["index"] in sem_pool - lex_pool]
    lex_only = [r for r in res if r["index"] in lex_pool - sem_pool]
    assert lex_only and sem_only
    for r in lex_only:  # BM25-list-only doc still gets its exact cosine (not 0 / not missing)
        assert r["semantic_score"] == pytest.approx(float(exact[r["index"]]), abs=1e-5)
        assert r["semantic_score"] != 0.0
    for r in sem_only:  # semantic-list-only doc reports its full-corpus BM25 (audit: hybrid-bm25-score-zeroed)
        assert r["bm25_score"] == pytest.approx(float(full[r["index"]]), abs=1e-6)
    assert any(r["bm25_score"] > 0 for r in sem_only) or all(full[r["index"]] == 0 for r in sem_only)
    outside = [i for i in range(len(docs)) if full[i] > 0 and i not in lex_pool]
    assert outside  # docs with positive BM25 exist beyond the lexical pool
    wide = store.search(q_emb, top_k=40, query_text=q_text, mode="hybrid", candidate_pool=pool)
    # widen top_k: still only pooled docs, and their scores are consistent
    for r in wide:
        assert r["bm25_score"] == pytest.approx(float(full[r["index"]]), abs=1e-6)


def test_RET_003_scores_zero_when_input_missing():
    docs, embs = _scored_corpus()
    store = FaissVectorStore(index_type="flat").build(docs, embs)
    q_emb = embs[0]
    sem = store.search(q_emb, top_k=5, mode="semantic")
    assert all(r["bm25_score"] == 0.0 for r in sem)
    lex = store.search(top_k=5, query_text="aspirin", mode="bm25")
    assert lex and all(r["semantic_score"] == 0.0 for r in lex)
    with pytest.raises(ValueError):
        store.search(top_k=5, query_text="aspirin", mode="semantic")
    with pytest.raises(ValueError):
        store.search(q_emb, top_k=5, mode="bm25")
    with pytest.raises(ValueError):
        store.search(q_emb, top_k=5, mode="hybrid")
    with pytest.raises(ValueError):
        store.search(q_emb, top_k=5, query_text="x", mode="dense")
    with pytest.raises(RuntimeError):
        FaissVectorStore().search(q_emb, top_k=1)


# ------------------------------------------------------------------------------------------------ RET-004
@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_RET_004_exact_top1_and_ordering_on_random_vectors(index_type):
    rng = np.random.default_rng(7)
    docs = [f"doc_{i}" for i in range(250)]
    embs = rng.normal(size=(250, 32)).astype(np.float32) * 10.0
    query = rng.normal(size=(1, 32)).astype(np.float32) * 5.0
    expected = (l2_normalize(query) @ l2_normalize(embs).T)[0]
    store = FaissVectorStore(index_type=index_type, hnsw_m=32, ef_search=64).build(docs, embs)
    res = store.search(query, top_k=10)
    assert len(res) == 10
    assert res[0]["index"] == int(np.argmax(expected))
    assert res[0]["score"] == pytest.approx(float(expected.max()), abs=1e-5)
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True)
    for r in res:
        assert r["score"] == pytest.approx(float(expected[r["index"]]), abs=1e-5)
    if index_type == "flat":
        assert [r["index"] for r in res] == np.argsort(-expected)[:10].tolist()


@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_RET_004_top_k_edge_cases_and_dimension_checks(index_type):
    store = FaissVectorStore(index_type=index_type).build(DOCS4, EMB4)
    res = store.search(np.array([0.0, 0.0, 9.0, 0.0]), top_k=20)
    assert len(res) == 4
    assert res[0]["text"] == DOCS4[2] and res[0]["score"] == pytest.approx(1.0, abs=1e-5)
    hyb = store.search(np.array([0.0, 0.0, 9.0, 0.0]), top_k=20, query_text="fever", mode="hybrid")
    assert len(hyb) == 4
    assert store.search(np.array([1.0, 0, 0, 0]), top_k=0) == []
    assert store.search(np.array([1.0, 0, 0, 0]), top_k=-3) == []
    assert store.search(query_text="fever", top_k=0, mode="bm25") == []
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 2.0]), top_k=1)
    with pytest.raises(ValueError):
        store.search(np.ones((2, 4)), top_k=1)
    with pytest.raises(ValueError):
        FaissVectorStore(index_type=index_type).build([], np.empty((0, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        FaissVectorStore(index_type=index_type).build(DOCS4, EMB4[:3])
    with pytest.raises(ValueError):
        FaissVectorStore(index_type=index_type).build(DOCS4[:1], np.array([[np.nan, 1.0]]))


def test_RET_004_l2_normalize_and_bad_index_type():
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert out.dtype == np.float32 and out.flags["C_CONTIGUOUS"] and out.shape == (2, 2)
    np.testing.assert_allclose(out[0], [0.6, 0.8], atol=1e-6)
    assert np.all(out[1] == 0.0)
    assert l2_normalize(np.array([1.0, 1.0])).shape == (1, 2)
    with pytest.raises(ValueError):
        l2_normalize(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        FaissVectorStore(index_type="ivf")  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------ RET-005
def test_RET_005_empty_results_not_confident():
    c = assess_retrieval_confidence([], "anything")
    assert c == {
        "confident": False,
        "max_semantic_score": 0.0,
        "max_bm25_score": 0.0,
        "query_term_coverage": 0.0,
        "reason": c["reason"],
    }
    assert isinstance(c["reason"], str) and c["reason"]


def test_RET_005_rule_clauses_and_coverage():
    top = {"index": 0, "text": "Mitral stenosis is caused by rheumatic fever.", "semantic_score": 0.1}
    # semantic clause, inclusive threshold
    c = assess_retrieval_confidence([{**top, "semantic_score": 0.40, "bm25_score": 0.0}], "unrelated words")
    assert c["confident"] and c["max_semantic_score"] == pytest.approx(0.40)
    # lexical clause: bm25 >= 3 and coverage >= 0.5 (2 of 3 terms: mitral, fever; not 'aortic')
    c = assess_retrieval_confidence([{**top, "bm25_score": 3.0}], "mitral fever aortic")
    assert c["query_term_coverage"] == pytest.approx(2 / 3)
    assert c["confident"]
    # high BM25 but low coverage -> not confident
    c = assess_retrieval_confidence([{**top, "bm25_score": 9.0}], "mitral aortic tricuspid pulmonary")
    assert c["query_term_coverage"] == pytest.approx(0.25)
    assert not c["confident"]
    # full coverage but weak BM25 -> not confident (old bug: any bm25 > 0 was confident)
    c = assess_retrieval_confidence([{**top, "bm25_score": 1.2}], "rheumatic fever")
    assert c["query_term_coverage"] == pytest.approx(1.0)
    assert not c["confident"]
    # coverage uses results[0] only, unique terms, no stopwords
    second = {"index": 1, "text": "aortic tricuspid", "semantic_score": 0.1, "bm25_score": 5.0}
    c = assess_retrieval_confidence([top, second], "what is the aortic tricuspid")
    assert c["query_term_coverage"] == 0.0 and not c["confident"]
    # stopword-only / missing query -> coverage 0
    assert assess_retrieval_confidence([{**top, "bm25_score": 5}], "what is the")["query_term_coverage"] == 0.0
    assert assess_retrieval_confidence([{**top, "bm25_score": 5}])["query_term_coverage"] == 0.0
    # thresholds are parameters
    assert assess_retrieval_confidence([{**top, "semantic_score": 0.3}], "x", min_semantic_score=0.25)["confident"]


def test_RET_005_min_term_coverage_is_a_parameter():
    import inspect

    sig = inspect.signature(assess_retrieval_confidence)
    assert sig.parameters["min_term_coverage"].default == 0.5
    assert sig.parameters["min_term_coverage"].kind is inspect.Parameter.KEYWORD_ONLY
    top = {
        "index": 0,
        "text": "Mitral stenosis is caused by rheumatic fever.",
        "semantic_score": 0.1,
        "bm25_score": 9.0,
    }
    # coverage 2/3: confident at the default 0.5, not at a calibrated 0.75; 1.0 coverage passes 1.0
    assert assess_retrieval_confidence([top], "mitral fever aortic")["confident"]
    strict = assess_retrieval_confidence([top], "mitral fever aortic", min_term_coverage=0.75)
    assert not strict["confident"] and strict["query_term_coverage"] == pytest.approx(2 / 3)
    assert assess_retrieval_confidence([top], "mitral rheumatic fever", min_term_coverage=1.0)["confident"]
    lex = assess_retrieval_confidence([top], "mitral fever", min_term_coverage=0.6, min_semantic_score=0.9)
    assert lex["confident"] and "0.60" in lex["reason"]


def test_RET_005_bm25_mode_uses_only_lexical_clause():
    store = FaissVectorStore(index_type="flat").build(DOCS4 * 3, np.vstack([EMB4] * 3))
    q = "rheumatic fever mitral stenosis"
    res = store.search(query_text=q, top_k=3, mode="bm25")
    assert all(r["semantic_score"] == 0.0 for r in res)
    c = assess_retrieval_confidence(res, q, min_semantic_score=0.0)
    # min_semantic_score=0 would make 0 >= 0 pass; bm25-only results must not use the semantic clause
    assert c["max_bm25_score"] == pytest.approx(res[0]["bm25_score"])
    assert c["query_term_coverage"] == 1.0
    assert c["confident"] == (c["max_bm25_score"] >= 3.0)
    weak = store.search(query_text="organic", top_k=3, mode="bm25")
    cw = assess_retrieval_confidence(weak, "organic", min_semantic_score=0.0)
    assert cw["max_bm25_score"] < 3.0 and not cw["confident"]


def test_RET_005_bm25_argument_recomputes_full_corpus_scores():
    store = FaissVectorStore(index_type="flat").build(DOCS4, EMB4)
    res = [{"index": 2, "text": DOCS4[2], "semantic_score": 0.0, "bm25_score": 0.0}]
    c = assess_retrieval_confidence(res, "rheumatic fever", bm25=store.bm25)
    assert c["max_bm25_score"] == pytest.approx(float(store.bm25.score_all("rheumatic fever")[2]))


@pytest.fixture(scope="module")
def real_encoders():
    from harness_lm.config import Paths, available_student_variants
    from harness_lm.onnx_utils import OnnxEncoder

    variants = available_student_variants(Paths())
    # the two committed students must exist; rationale_ft is optional (built on the GPU machine)
    for key in ("medqa_ft", "distilled"):
        assert key in variants, f"committed INT8 student missing: {key}"
    return {key: OnnxEncoder.from_variant(v) for key, v in variants.items()}


@pytest.mark.parametrize("variant", ["medqa_ft", "distilled"])
@pytest.mark.parametrize("mode", ["hybrid", "semantic"])
def test_RET_005_real_encoders_on_demo_corpus(real_encoders, variant, mode):
    from harness_lm.data import DEMO_DOCUMENTS

    enc = real_encoders[variant]
    docs = list(DEMO_DOCUMENTS)
    store = FaissVectorStore(index_type="hnsw").build(docs, enc.encode(docs), model_signature=enc.signature)

    off = "what model of car should I buy"
    res = store.search(enc.encode([off]), top_k=5, query_text=off, mode=mode)
    c = assess_retrieval_confidence(res, off)
    assert not c["confident"], c
    assert c["max_semantic_score"] < 0.40
    assert c["query_term_coverage"] < 0.5
    assert set(c) == {"confident", "max_semantic_score", "max_bm25_score", "query_term_coverage", "reason"}

    on = "how does INT8 quantization shrink models for edge devices"
    res = store.search(enc.encode([on]), top_k=5, query_text=on, mode=mode)
    c = assess_retrieval_confidence(res, on)
    assert c["confident"], c
    assert c["max_semantic_score"] >= 0.40
    assert res[0]["index"] == 3  # "Dynamic quantization converts weights to INT8 ..."
    assert 0.0 < c["query_term_coverage"] <= 1.0


# ------------------------------------------------------------------------------------------------ RET-006
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("sub", ["índice_ü", "with space", "índice ü/nested"])
@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_RET_006_save_load_roundtrip_non_ascii_dir(tmp_path, sub, index_type):
    target = tmp_path / sub
    store = FaissVectorStore(index_type=index_type, ef_search=40).build(DOCS4, EMB4, model_signature="sig:L256")
    assert store.save(target) == target
    names = sorted(p.name for p in target.iterdir())
    assert names == ["index.faiss", "metadata.json"]  # no .tmp leftovers
    meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    assert set(meta) == {
        "format_version", "index_type", "metric", "dim", "hnsw_m", "ef_construction", "ef_search",
        "model_signature", "corpus_hash", "index_sha256", "num_documents", "documents",
    }  # fmt: skip
    assert meta["format_version"] == 2 == FaissVectorStore.FORMAT_VERSION
    assert meta["metric"] == "inner_product_unit_vectors"
    assert meta["index_type"] == index_type and meta["dim"] == 4 and meta["num_documents"] == 4
    assert meta["index_sha256"] == _sha(target / "index.faiss")
    assert meta["documents"] == DOCS4 and meta["model_signature"] == "sig:L256"
    assert meta["corpus_hash"] == compute_corpus_hash(DOCS4, index_type, "sig:L256", 32)

    loaded = FaissVectorStore.load(target)
    assert loaded.is_built and loaded.documents == DOCS4 and loaded.corpus_hash == store.corpus_hash
    assert loaded.index_type == index_type and loaded.ef_search == 40
    q = np.array([0.1, 0.2, 0.9, 0.0])
    a = store.search(q, top_k=4, query_text="rheumatic fever", mode="hybrid")
    b = loaded.search(q, top_k=4, query_text="rheumatic fever", mode="hybrid")
    assert a == b
    assert loaded.search(query_text="rheumatic fever", mode="bm25", top_k=1)[0]["text"] == DOCS4[2]


def test_RET_006_save_writes_index_then_metadata_via_tmp_and_replace(tmp_path, monkeypatch):
    calls: list[tuple[str, str]] = []
    real_replace = vs.os.replace

    def spy(src, dst):
        calls.append((Path(src).name, Path(dst).name))
        return real_replace(src, dst)

    monkeypatch.setattr(vs.os, "replace", spy)
    FaissVectorStore(index_type="flat").build(DOCS4, EMB4).save(tmp_path / "idx")
    assert calls == [("index.faiss.tmp", "index.faiss"), ("metadata.json.tmp", "metadata.json")]


def test_RET_006_torn_save_is_detected(tmp_path, monkeypatch):
    target = tmp_path / "idx"
    FaissVectorStore(index_type="flat").build(DOCS4, EMB4).save(target)
    # crash after the new index replaced the old one but before the metadata: same count, different vectors
    real_replace = vs.os.replace

    def crash_on_metadata(src, dst):
        if Path(dst).name == "metadata.json":
            raise OSError("simulated crash")
        return real_replace(src, dst)

    monkeypatch.setattr(vs.os, "replace", crash_on_metadata)
    other = FaissVectorStore(index_type="flat").build(list(reversed(DOCS4)), EMB4[::-1] + 0.5)
    with pytest.raises(OSError):
        other.save(target)
    monkeypatch.setattr(vs.os, "replace", real_replace)
    assert not (target / "metadata.json.tmp").exists()
    with pytest.raises(ValueError, match="checksum"):
        FaissVectorStore.load(target)


def test_RET_006_load_rejects_checksum_count_and_version_mismatch(tmp_path):
    target = tmp_path / "idx"
    FaissVectorStore(index_type="hnsw").build(DOCS4, EMB4).save(target)
    meta_path = target / "metadata.json"
    good = meta_path.read_text(encoding="utf-8")

    data = bytearray((target / "index.faiss").read_bytes())
    data[-5] ^= 0xFF
    (target / "index.faiss").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="checksum"):
        FaissVectorStore.load(target)
    FaissVectorStore(index_type="hnsw").build(DOCS4, EMB4).save(target)
    good = meta_path.read_text(encoding="utf-8")

    for mutate in (
        lambda m: m.update(num_documents=3),
        lambda m: m.update(documents=m["documents"][:3], num_documents=3),
        lambda m: m.update(documents=m["documents"] + ["extra"], num_documents=5),
        lambda m: m.update(format_version=1),
        lambda m: m.pop("index_sha256"),
        lambda m: m.update(documents=["tampered"] + m["documents"][1:]),
    ):
        meta = json.loads(good)
        mutate(meta)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError):
            FaissVectorStore.load(target)
    meta_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        FaissVectorStore.load(target)
    with pytest.raises(FileNotFoundError):
        FaissVectorStore.load(tmp_path / "missing")


def test_RET_006_load_or_build_logs_and_rebuilds_corrupt_cache(tmp_path, fake_encoder, caplog):
    target = tmp_path / "índice_ü"
    store, loaded = FaissVectorStore.load_or_build(DOCS4, fake_encoder.encode, target, "hnsw", "fake")
    assert not loaded and len(fake_encoder.calls) == 1
    (target / "index.faiss").write_bytes(b"garbage")
    with caplog.at_level(logging.WARNING, logger="harness_lm.vector_store"):
        store2, loaded2 = FaissVectorStore.load_or_build(DOCS4, fake_encoder.encode, target, "hnsw", "fake")
    assert not loaded2 and len(fake_encoder.calls) == 2
    assert any(r.levelno == logging.WARNING and "Ignoring FAISS cache" in r.getMessage() for r in caplog.records)
    # the rebuild repaired the cache
    store3, loaded3 = FaissVectorStore.load_or_build(DOCS4, fake_encoder.encode, target, "hnsw", "fake")
    assert loaded3 and len(fake_encoder.calls) == 2
    q = fake_encoder.encode(["rheumatic fever"])
    assert store3.search(q, top_k=4) == store.search(q, top_k=4)
    # metadata only (index file deleted) -> also rebuilt
    (target / "index.faiss").unlink()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="harness_lm.vector_store"):
        _, loaded4 = FaissVectorStore.load_or_build(DOCS4, fake_encoder.encode, target, "hnsw", "fake")
    assert not loaded4 and caplog.records


def test_RET_006_failing_save_is_logged_not_raised(tmp_path, fake_encoder, caplog, monkeypatch):
    blocker = tmp_path / "a file"
    blocker.write_text("x", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="harness_lm.vector_store"):
        store, loaded = FaissVectorStore.load_or_build(DOCS4, fake_encoder.encode, blocker / "idx", "flat", "fake")
    assert store.is_built and not loaded
    assert any("Could not save" in r.getMessage() for r in caplog.records)

    def boom(self, index_dir):
        raise RuntimeError("disk full")

    monkeypatch.setattr(FaissVectorStore, "save", boom)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="harness_lm.vector_store"):
        store, loaded = FaissVectorStore.load_or_build(DOCS4, fake_encoder.encode, tmp_path / "ok", "flat", "fake")
    assert store.is_built and not loaded and "disk full" in caplog.text


def test_RET_006_no_index_dir_means_no_persistence(tmp_path, fake_encoder):
    store, loaded = FaissVectorStore.load_or_build(DOCS4, fake_encoder.encode, None, "flat", "fake")
    assert store.is_built and not loaded
    assert list(tmp_path.iterdir()) == []


def test_RET_006_real_encoder_cache_roundtrip(tmp_path, real_encoders):
    from harness_lm.data import DEMO_DOCUMENTS

    enc = real_encoders["medqa_ft"]
    docs = list(DEMO_DOCUMENTS)
    target = tmp_path / "índice_ü with space"
    store, loaded = FaissVectorStore.load_or_build(docs, enc.encode, target, "hnsw", enc.signature)
    assert not loaded
    again, loaded2 = FaissVectorStore.load_or_build(docs, enc.encode, target, "hnsw", enc.signature)
    assert loaded2
    q = "How do ONNX quantization and edge inference work?"
    qe = enc.encode([q])
    a = store.search(qe, query_text=q, mode="hybrid", top_k=3)
    b = again.search(qe, query_text=q, mode="hybrid", top_k=3)
    assert [r["index"] for r in a] == [r["index"] for r in b]
    assert [r["score"] for r in a] == pytest.approx([r["score"] for r in b])


# ------------------------------------------------------------------------------------------------ RET-007
class _CountingEncoder:
    def __init__(self, dim: int = 4) -> None:
        self.calls = 0
        self.dim = dim

    def __call__(self, texts):
        self.calls += 1
        rng = np.random.default_rng(len(texts))
        return rng.normal(size=(len(texts), self.dim)).astype(np.float32)


def test_RET_007_cache_reuse_requires_identical_config(tmp_path):
    enc = _CountingEncoder()
    target = tmp_path / "cache"

    def run(docs=DOCS4, sig="model_v1", index_type="hnsw", hnsw_m=32, **kw):
        return FaissVectorStore.load_or_build(docs, enc, target, index_type, sig, hnsw_m=hnsw_m, **kw)

    _, loaded = run()
    assert not loaded and enc.calls == 1
    _, loaded = run()
    assert loaded and enc.calls == 1
    # each changed ingredient forces a rebuild (and the rebuilt cache becomes the new reusable one)
    _, loaded = run(sig="model_v2")
    assert not loaded and enc.calls == 2
    _, loaded = run(sig="model_v1")
    assert not loaded and enc.calls == 3
    _, loaded = run(docs=DOCS4[:3])
    assert not loaded and enc.calls == 4
    _, loaded = run()
    assert not loaded and enc.calls == 5
    _, loaded = run(docs=[DOCS4[1], DOCS4[0], DOCS4[2], DOCS4[3]])  # order matters
    assert not loaded and enc.calls == 6
    _, loaded = run()
    assert not loaded and enc.calls == 7
    _, loaded = run(hnsw_m=16)
    assert not loaded and enc.calls == 8
    store, loaded = run(hnsw_m=16)
    assert loaded and enc.calls == 8 and store.hnsw_m == 16
    _, loaded = run(index_type="flat", hnsw_m=16)
    assert not loaded and enc.calls == 9
    store, loaded = run(index_type="flat", hnsw_m=48)  # M is irrelevant for Flat
    assert loaded and enc.calls == 9 and store.index_type == "flat"
    _, loaded = run(index_type="flat", force_rebuild=True)
    assert not loaded and enc.calls == 10


def test_RET_007_matches_semantics():
    store = FaissVectorStore(index_type="hnsw", hnsw_m=32).build(DOCS4, EMB4, model_signature="s")
    assert store.matches(DOCS4, "s")
    assert store.matches(DOCS4, "s", "hnsw", 32)
    assert not store.matches(DOCS4, "s", "hnsw", 16)
    assert not store.matches(DOCS4, "s", "flat")
    assert not store.matches(DOCS4, "other")
    assert not store.matches(DOCS4[:3], "s")
    assert not FaissVectorStore().matches(DOCS4, "s")
    flat = FaissVectorStore(index_type="flat").build(DOCS4, EMB4, model_signature="s")
    assert flat.matches(DOCS4, "s", "flat", 99)


def test_RET_007_requested_ef_search_applied_to_loaded_hnsw(tmp_path):
    enc = _CountingEncoder()
    target = tmp_path / "cache"
    built, loaded = FaissVectorStore.load_or_build(DOCS4, enc, target, "hnsw", "s", ef_search=64)
    assert not loaded and built.index.hnsw.efSearch == 64
    store, loaded = FaissVectorStore.load_or_build(DOCS4, enc, target, "hnsw", "s", ef_search=128)
    assert loaded and enc.calls == 1
    assert store.ef_search == 128
    assert store.index.hnsw.efSearch == 128
    # plain load restores the saved value
    assert FaissVectorStore.load(target).index.hnsw.efSearch == 64
