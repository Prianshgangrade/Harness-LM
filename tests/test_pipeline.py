"""Tests for harness_lm.pipeline (features PIP-001..PIP-007)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FakeEncoder, FakeGenerator, FakeReranker

from harness_lm.config import GenerationSettings, Paths, RerankSettings, RetrievalSettings
from harness_lm.data import DEMO_DOCUMENTS
from harness_lm.generation import GeneratorUnavailableError
from harness_lm.pipeline import RAGAnswer, RAGPipeline
from harness_lm.prompts import ABSTAIN_MESSAGE, NO_ANSWER_MESSAGE, STOP_FREEFORM, STOP_MCQ

REPO_ROOT = Path(__file__).resolve().parents[1]

CORPUS = [
    *DEMO_DOCUMENTS,
    "Aspirin irreversibly inhibits cyclooxygenase and reduces platelet aggregation.",
    "Metformin lowers hepatic glucose production in type 2 diabetes.",
    "Penicillin binds penicillin binding proteins and blocks bacterial cell wall synthesis.",
    "Beta blockers reduce heart rate and myocardial oxygen demand in angina.",
    "Insulin promotes glucose uptake into muscle and adipose tissue.",
    "Warfarin antagonises vitamin K dependent clotting factors.",
]
OPTIONS = [("A", "Aspirin"), ("B", "Metformin"), ("C", "Insulin"), ("D", "Warfarin"), ("E", "Penicillin")]


def _pipeline(**kw) -> RAGPipeline:
    encoder = kw.pop("encoder", None) or FakeEncoder()
    p = RAGPipeline(encoder, kw.pop("settings", None) or RetrievalSettings(index_type="flat"), **kw)
    p.index_corpus(CORPUS)
    return p


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


# ------------------------------------------------------------------------------------------------ PIP-001
@pytest.mark.parametrize("mode", ["semantic", "bm25", "hybrid"])
def test_PIP_001_modes_return_ranked_results_and_honour_top_k(mode: str):
    p = _pipeline()
    for k in (1, 3, 5):
        results = p.retrieve("aspirin platelet aggregation cyclooxygenase", top_k=k, mode=mode)
        assert 1 <= len(results) <= k
        assert all(r["retrieval_mode"] == mode for r in results)
        assert results[0]["text"].startswith("Aspirin")
        assert all(r["bm25_score"] > 0 for r in results[:1])
        assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)
    # top_k defaults to settings.top_k
    assert len(p.retrieve("glucose insulin metformin heart rate", mode=mode)) <= p.settings.top_k


def test_PIP_001_default_top_k_and_mode_from_settings():
    p = _pipeline(settings=RetrievalSettings(index_type="flat", top_k=4, mode="semantic"))
    results = p.retrieve("neural vector search retrieval")
    assert len(results) == 4  # semantic always returns k results
    assert {r["retrieval_mode"] for r in results} == {"semantic"}
    assert all(r["semantic_score"] != 0.0 for r in results)


def test_PIP_001_bm25_mode_never_calls_encoder():
    enc = FakeEncoder()
    p = _pipeline(encoder=enc)
    n_calls = len(enc.calls)
    results = p.retrieve("warfarin vitamin clotting", top_k=3, mode="bm25")
    assert results and results[0]["text"].startswith("Warfarin")
    assert len(enc.calls) == n_calls, "bm25 mode must not encode the query"
    assert all(r["semantic_score"] == 0.0 for r in results)
    p.retrieve("warfarin vitamin clotting", top_k=3, mode="hybrid")
    assert len(enc.calls) == n_calls + 1


def test_PIP_001_settings_flow_into_store_search(monkeypatch: pytest.MonkeyPatch):
    s = RetrievalSettings(
        index_type="flat", rrf_k=17, semantic_weight=0.5, lexical_weight=2.0, min_candidate_pool=7, top_k=5
    )
    p = _pipeline(settings=s)
    seen: list[dict] = []
    real = p.store.search

    def spy(**kw):
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(p.store, "search", spy)
    p.retrieve("insulin glucose", top_k=2, mode="hybrid")
    kw = seen[-1]
    assert kw["rrf_k"] == 17 and kw["semantic_weight"] == 0.5 and kw["lexical_weight"] == 2.0
    assert kw["candidate_pool"] == 7  # max(3*2, 7)
    assert kw["top_k"] == 2 and kw["mode"] == "hybrid" and kw["query_text"] == "insulin glucose"


def test_PIP_001_hybrid_lexical_only_hit_enters_top_k():
    # With zero semantic weight hybrid must follow the BM25 ranking: the lexical match is ranked first.
    p = _pipeline(settings=RetrievalSettings(index_type="flat", semantic_weight=0.0))
    results = p.retrieve("penicillin", top_k=1, mode="hybrid")
    assert results[0]["text"].startswith("Penicillin")


def test_PIP_001_errors_before_index_and_on_bad_args():
    p = RAGPipeline(FakeEncoder(), RetrievalSettings(index_type="flat"))
    assert p.store is None and p.corpus == []
    with pytest.raises(RuntimeError, match="index_corpus"):
        p.retrieve("anything")
    with pytest.raises(ValueError):
        p.index_corpus([])
    p.index_corpus(CORPUS)
    assert p.corpus == CORPUS
    with pytest.raises(ValueError, match="mode"):
        p.retrieve("x", mode="dense")
    with pytest.raises(ValueError, match="top_k"):
        p.retrieve("x", top_k=0)


# ------------------------------------------------------------------------------------------------ PIP-002
def test_PIP_002_reranker_scores_candidates_and_keeps_keep():
    rr = FakeReranker()
    p = _pipeline(reranker=rr, rerank_settings=RerankSettings(candidates=6, keep=2))
    results = p.retrieve("glucose insulin metformin diabetes", mode="hybrid")
    assert len(rr.calls) == 1
    query, passages = rr.calls[0]
    assert query == "glucose insulin metformin diabetes"
    assert len(passages) == 6  # rerank.candidates retrieved
    assert len(results) == 2  # rerank.keep kept
    assert all("rerank_score" in r for r in results)
    scores = [r["rerank_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == max(rr.score(query, passages))


def test_PIP_002_explicit_top_k_caps_reranked_results():
    rr = FakeReranker()
    p = _pipeline(reranker=rr, rerank_settings=RerankSettings(candidates=8, keep=3))
    results = p.retrieve("glucose insulin", top_k=1)
    assert len(results) == 1 and "rerank_score" in results[0]
    assert len(rr.calls[0][1]) == 8


def test_PIP_002_use_reranker_false_bypasses_reranker():
    rr = FakeReranker()
    p = _pipeline(reranker=rr, rerank_settings=RerankSettings(candidates=6, keep=2))
    results = p.retrieve("glucose insulin", top_k=4, use_reranker=False)
    assert rr.calls == []
    assert len(results) == 4
    assert all("rerank_score" not in r for r in results)


def test_PIP_002_no_reranker_means_no_reranking(caplog: pytest.LogCaptureFixture):
    p = _pipeline(rerank_settings=RerankSettings(candidates=6, keep=2))
    results = p.retrieve("glucose insulin", top_k=4)
    assert len(results) == 4 and all("rerank_score" not in r for r in results)
    with caplog.at_level(logging.WARNING, logger="harness_lm.pipeline"):
        forced = p.retrieve("glucose insulin", top_k=4, use_reranker=True)
    assert len(forced) == 4 and all("rerank_score" not in r for r in forced)
    assert any("reranker" in rec.getMessage().lower() for rec in caplog.records)


# ------------------------------------------------------------------------------------------------ PIP-003
TIMING_KEYS = {"retrieve", "rerank", "generate", "total"}


def test_PIP_003_low_confidence_abstains_without_generator_call():
    gen = FakeGenerator(replies=("should not be used",))
    p = _pipeline(generator=gen, settings=RetrievalSettings(index_type="flat", min_semantic_confidence=0.99))
    ans = p.answer("zzqx wvut plorb")  # no lexical overlap, cosine far below 0.99
    assert isinstance(ans, RAGAnswer)
    assert ans.abstained is True
    assert ans.text == ABSTAIN_MESSAGE
    assert ans.confidence["confident"] is False
    assert gen.calls == []
    assert set(ans.timings_ms) == TIMING_KEYS
    assert ans.timings_ms["generate"] == 0.0
    assert ans.prompt_tokens is None
    assert ans.passages  # retrieval results are still reported


def test_PIP_003_no_abstain_generates_with_low_confidence_prompt():
    gen = FakeGenerator(replies=("I do not know.",))
    p = _pipeline(generator=gen, settings=RetrievalSettings(index_type="flat", min_semantic_confidence=0.99))
    ans = p.answer("zzqx wvut plorb", abstain_on_low_confidence=False)
    assert ans.abstained is False and ans.text == "I do not know."
    assert len(gen.calls) == 1


def test_PIP_003_confident_answer_calls_generator_once_with_freeform_settings():
    gen = FakeGenerator(replies=("  Aspirin inhibits COX.  \n",))
    gs = GenerationSettings(temperature=0.3, max_tokens=100)
    p = _pipeline(generator=gen, generation_settings=gs)
    query = "Aspirin irreversibly inhibits cyclooxygenase and reduces platelet aggregation."
    ans = p.answer(query, top_k=3)
    assert ans.abstained is False
    assert ans.confidence["confident"] is True
    assert ans.text == "Aspirin inhibits COX."
    assert len(gen.calls) == 1
    call = gen.calls[0]
    assert call["temperature"] == 0.3
    assert call["max_tokens"] == 100
    assert call["stop"] == list(STOP_FREEFORM)
    assert "\n\n" not in call["stop"]
    assert "[Document 1]" in call["prompt"] and "cyclooxygenase" in call["prompt"]
    assert call["prompt"].rstrip().endswith("Output:")
    assert ans.prompt_tokens == gen.count_tokens(call["prompt"])
    assert set(ans.timings_ms) == TIMING_KEYS
    assert all(v >= 0.0 for v in ans.timings_ms.values())
    assert ans.timings_ms["total"] >= ans.timings_ms["retrieve"]
    assert len(ans.passages) == 3


def test_PIP_003_default_freeform_temperature_and_whitespace_output():
    gen = FakeGenerator(replies=("   \n\t ",))
    p = _pipeline(generator=gen)
    ans = p.answer("Metformin lowers hepatic glucose production in type 2 diabetes.")
    assert ans.text == NO_ANSWER_MESSAGE
    assert gen.calls[0]["temperature"] == GenerationSettings().temperature == 0.2
    assert gen.calls[0]["max_tokens"] == GenerationSettings().max_tokens


def test_PIP_003_rerank_timing_recorded():
    gen = FakeGenerator(replies=("ok",))
    p = _pipeline(generator=gen, reranker=FakeReranker(), rerank_settings=RerankSettings(candidates=5, keep=2))
    ans = p.answer("Warfarin antagonises vitamin K dependent clotting factors.")
    assert len(ans.passages) == 2 and all("rerank_score" in r for r in ans.passages)
    assert set(ans.timings_ms) == TIMING_KEYS


# ------------------------------------------------------------------------------------------------ PIP-004
def test_PIP_004_mcq_is_greedy_and_fits_context_with_30_long_passages():
    gen = FakeGenerator(replies=("B. Metformin",), n_ctx=512)
    gs = GenerationSettings(mcq_max_tokens=16)
    p = RAGPipeline(FakeEncoder(), RetrievalSettings(index_type="flat"), generator=gen, generation_settings=gs)
    passages = [f"passage{i} " + " ".join(f"word{i}_{j}" for j in range(1500)) for i in range(30)]
    letter, raw = p.answer_mcq("Which drug lowers hepatic glucose production?", OPTIONS, passages)
    assert (letter, raw) == ("B", "B. Metformin")
    assert len(gen.calls) == 1
    call = gen.calls[0]
    assert call["temperature"] == 0.0
    assert call["stop"] == list(STOP_MCQ)
    assert call["max_tokens"] == 16
    assert gen.count_tokens(call["prompt"]) + call["max_tokens"] <= gen.n_ctx
    # rank order kept: the first passage is in the prompt, low-ranked ones were dropped
    assert "[Document 1]" in call["prompt"] and "passage0" in call["prompt"]
    assert "passage29" not in call["prompt"]
    assert "Metformin" in call["prompt"] and "Output:" in call["prompt"]


def test_PIP_004_mcq_many_short_passages_still_fit():
    gen = FakeGenerator(replies=("The answer is C",), n_ctx=256)
    p = RAGPipeline(FakeEncoder(), generator=gen, generation_settings=GenerationSettings(n_ctx=256))
    passages = [" ".join(["tok"] * 20) for _ in range(30)]
    letter, _ = p.answer_mcq("q?", OPTIONS, passages)
    assert letter == "C"
    assert gen.count_tokens(gen.calls[0]["prompt"]) + 16 <= 256


def test_PIP_004_closed_book_and_parse_failure():
    gen = FakeGenerator(replies=("   ",))
    p = RAGPipeline(FakeEncoder(), generator=gen)
    letter, raw = p.answer_mcq("Which drug?", [{"key": k, "value": v} for k, v in OPTIONS])
    assert letter is None and raw == "   "
    prompt = gen.calls[0]["prompt"]
    assert "Context:" not in prompt and "[Document" not in prompt
    assert gen.calls[0]["temperature"] == 0.0


def test_PIP_004_freeform_answer_fits_small_context():
    gen = FakeGenerator(replies=("fine",), n_ctx=300)
    long_docs = [f"aspirin platelet doc{i} " + " ".join(["filler"] * 400) for i in range(10)]
    p = RAGPipeline(
        FakeEncoder(),
        RetrievalSettings(index_type="flat", min_semantic_confidence=0.0),
        generator=gen,
        generation_settings=GenerationSettings(max_tokens=64),
    )
    p.index_corpus(long_docs)
    ans = p.answer("aspirin platelet", top_k=10)
    assert ans.text == "fine"
    assert ans.prompt_tokens is not None and ans.prompt_tokens + 64 <= 300


# ------------------------------------------------------------------------------------------------ PIP-005
def test_PIP_005_no_generator_is_retrieval_only():
    p = _pipeline()
    assert p.generator is None
    assert p.retrieve("insulin glucose", top_k=2)
    with pytest.raises(GeneratorUnavailableError):
        p.answer("insulin glucose")
    with pytest.raises(GeneratorUnavailableError):
        p.answer_mcq("q", OPTIONS)


def test_PIP_005_from_defaults_missing_gguf_warns_and_keeps_retrieval(
    tmp_path: Path, paths: Paths, caplog: pytest.LogCaptureFixture
):
    gs = GenerationSettings(model_path=tmp_path / "missing.gguf")
    with caplog.at_level(logging.WARNING, logger="harness_lm.pipeline"):
        p = RAGPipeline.from_defaults(generation_settings=gs, paths=paths)
    assert p.generator is None
    assert p.reranker is None
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and r.name == "harness_lm.pipeline"]
    assert warnings and "missing.gguf" in warnings[0].getMessage()
    # real committed INT8 encoder, in-memory index
    assert p.encoder.onnx_path.is_file()
    p.index_corpus(DEMO_DOCUMENTS)
    results = p.retrieve("how does INT8 quantization shrink models", top_k=3)
    assert "INT8" in results[0]["text"]
    assert p.check_confidence(results, "how does INT8 quantization shrink models")["confident"] is True
    off = p.retrieve("what model of car should I buy", top_k=3)
    assert p.check_confidence(off, "what model of car should I buy")["confident"] is False
    with pytest.raises(GeneratorUnavailableError):
        p.answer("how does INT8 quantization shrink models")


def test_PIP_005_from_defaults_variant_selection(paths: Paths):
    p = RAGPipeline.from_defaults("distilled", load_generator=False, paths=paths)
    assert p.generator is None
    assert p.encoder.onnx_path == paths.distilled_onnx_int8
    with pytest.raises(ValueError, match="nope"):
        RAGPipeline.from_defaults("nope", load_generator=False, paths=paths)


def test_PIP_005_from_defaults_missing_encoder_raises(tmp_root: Path):
    with pytest.raises(FileNotFoundError):
        RAGPipeline.from_defaults(load_generator=False, paths=Paths(root=tmp_root))
    with pytest.raises(FileNotFoundError):
        RAGPipeline.from_defaults("medqa_ft", load_generator=False, paths=Paths(root=tmp_root))


def test_PIP_005_package_import_is_light():
    code = (
        "import json, sys, harness_lm\n"
        "heavy = ['torch', 'transformers', 'sentence_transformers', 'llama_cpp', 'streamlit', 'faiss']\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "ok = harness_lm.__version__ == '0.3.0' and harness_lm.RAGPipeline.__name__ == 'RAGPipeline'\n"
        "print(json.dumps({'loaded': loaded, 'ok': ok}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {"loaded": [], "ok": True}


# ------------------------------------------------------------------------------------------------ PIP-006
def test_PIP_006_index_persists_and_reloads_from_cache(tmp_path: Path):
    index_dir = tmp_path / "idx"
    s = RetrievalSettings(index_type="hnsw")
    p1 = RAGPipeline(FakeEncoder(), s)
    assert p1.index_corpus(CORPUS, index_dir=index_dir) is False
    assert (index_dir / "index.faiss").is_file() and (index_dir / "metadata.json").is_file()

    enc2 = FakeEncoder()
    p2 = RAGPipeline(enc2, s)
    assert p2.index_corpus(CORPUS, index_dir=index_dir) is True
    assert enc2.calls == [], "a cache hit must not re-encode the corpus"
    assert p2.corpus == CORPUS
    q = "aspirin platelet aggregation"
    assert [r["index"] for r in p2.retrieve(q, top_k=3)] == [r["index"] for r in p1.retrieve(q, top_k=3)]

    assert p2.index_corpus(CORPUS, index_dir=index_dir, force_rebuild=True) is False
    # a changed corpus or a different encoder signature invalidates the cache
    assert RAGPipeline(FakeEncoder(), s).index_corpus(CORPUS[:-1], index_dir=index_dir) is False
    assert RAGPipeline(FakeEncoder(dim=32), s).index_corpus(CORPUS[:-1], index_dir=index_dir) is False


def test_PIP_006_no_index_dir_writes_nothing(tmp_root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_root)
    before = _tree(tmp_root)
    repo_outputs_before = _tree(REPO_ROOT / "outputs")
    p = RAGPipeline(FakeEncoder(), RetrievalSettings(index_type="hnsw"))
    assert p.index_corpus(CORPUS) is False
    assert p.index_corpus(CORPUS) is False  # nothing cached in between
    assert p.retrieve("insulin", top_k=1)
    assert _tree(tmp_root) == before
    assert _tree(REPO_ROOT / "outputs") == repo_outputs_before


# ------------------------------------------------------------------------------------------------ PIP-007
@pytest.mark.network
def test_PIP_007_cross_encoder_ranks_relevant_passage_first(paths: Paths):
    from harness_lm.rerank import CrossEncoderReranker

    reranker = CrossEncoderReranker(paths=paths)
    query = "How does INT8 quantization reduce model size?"
    relevant = "Dynamic quantization converts weights to INT8 to save model size and memory usage."
    irrelevant = "Cooking recipes usually involve fresh ingredients, cooking times, and step-by-step instructions."
    s_rel, s_irr = reranker.score(query, [relevant, irrelevant])
    assert isinstance(s_rel, float) and s_rel > s_irr

    p = RAGPipeline(
        FakeEncoder(),
        RetrievalSettings(index_type="flat"),
        reranker=reranker,
        rerank_settings=RerankSettings(candidates=8, keep=2),
    )
    p.index_corpus(DEMO_DOCUMENTS)
    results = p.retrieve(query)
    assert len(results) == 2
    assert results[0]["text"] == relevant
    assert results[0]["rerank_score"] >= results[1]["rerank_score"]
