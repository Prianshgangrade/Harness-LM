"""Tests of the orchestrator area: `harness_lm.rag_orchestrator` (feature ids ORC-001 .. ORC-006).

Unit tests run on CPU with the shared fakes of tests/conftest.py: a `HybridRetriever` over the 8-doc `demo` corpus
with a fake encoder, `FakeGenerator` (or a real `EdgeLLMEngine` over the fake `llama_cpp` module), and a temp
`HARNESS_LM_ROOT` (`tmp_root`: committed val split + INT8 students, no train split, no GGUF).
"""

from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

import pytest
import yaml
from conftest import FakeGenerator, ProgressFakeEncoder, write_fake_gguf

from harness_lm import config
from harness_lm.config import Paths, RetrievalSettings
from harness_lm.contracts import RagQueryRequest, RagQueryResponse, RetrieveRequest
from harness_lm.edge_llm_engine import EdgeLLMEngine, GenerationStats
from harness_lm.errors import ContextOverflowError, CorpusUnavailableError, EngineNotReadyError, GenerationError
from harness_lm.hybrid_retriever import HybridRetriever
from harness_lm.offline_asset_manager import ConfidenceThresholds, EdgeConfig, OfflineAssetManager
from harness_lm.offline_asset_manager.edge_config import RetrieverSection
from harness_lm.pipeline import RAGPipeline
from harness_lm.prompts import ABSTAIN_MESSAGE
from harness_lm.rag_orchestrator import RagOrchestrator, StreamEvent, memory_usage_mb, telemetry
from harness_lm.rag_orchestrator import orchestrator as orc_module

DEMO = config.CORPUS_DEMO
IN_QUERY = "dynamic quantization converts weights to INT8"
OFF_QUERY = "kubernetes ingress controller configuration"

# min_semantic 1.0 never fires for the hashing fake encoder: confidence is decided by the lexical clause, so a query
# sharing words with the corpus is confident and an off-domain query is not.
LEXICAL = ConfidenceThresholds(min_semantic=1.0, min_bm25=0.5, min_coverage=0.5, source="test")
NEVER = ConfidenceThresholds(min_semantic=1.0, min_bm25=1e9, min_coverage=1.0, source="test")


# ------------------------------------------------------------------------------------------------ helpers
def _assets(root: Path, thresholds: ConfidenceThresholds = LEXICAL, **llm: object) -> OfflineAssetManager:
    retriever = RetrieverSection(confidence={f"medqa_ft/{DEMO}": thresholds})
    cfg = EdgeConfig(retriever=retriever, llm=llm) if llm else EdgeConfig(retriever=retriever)  # type: ignore[arg-type]
    return OfflineAssetManager(cfg, paths=Paths(root=root))


def _orc(root: Path, engine, *, thresholds: ConfidenceThresholds = LEXICAL) -> RagOrchestrator:
    assets = _assets(root, thresholds)
    enc = ProgressFakeEncoder()
    retriever = HybridRetriever(
        assets,
        settings=RetrievalSettings(encode_workers=1, index_type="flat"),  # type: ignore[arg-type]
        encoder_factory=lambda key: enc,
    )
    return RagOrchestrator(assets, retriever, engine)


def _req(query: str = IN_QUERY, **kw: object) -> RagQueryRequest:
    return RagQueryRequest(query=query, corpus=DEMO, **kw)  # type: ignore[arg-type]


class _PrepareSpy:
    """Wraps RAGPipeline.prepare_prompt and records every call's settings and result."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[dict] = []
        original = RAGPipeline.prepare_prompt
        spy = self

        def wrapper(self_, query, passages, **kw):
            prepared = original(self_, query, passages, **kw)
            spy.calls.append({"query": query, "passages": list(passages), "kw": kw, "prepared": prepared})
            return prepared

        monkeypatch.setattr(RAGPipeline, "prepare_prompt", wrapper)


@pytest.fixture
def fake_encoder_assets(monkeypatch: pytest.MonkeyPatch) -> list[ProgressFakeEncoder]:
    """OfflineAssetManager.load_encoder -> a fake encoder (from_config tests stay fast and ONNX-free)."""
    made: list[ProgressFakeEncoder] = []

    def load_encoder(self, key=None, *, workers=None):
        self.encoder_variant(key)  # still verifies the configured (committed) encoder files
        enc = ProgressFakeEncoder()
        made.append(enc)
        return enc

    monkeypatch.setattr(OfflineAssetManager, "load_encoder", load_encoder)
    return made


# ================================================================================================ ORC-001
def test_ORC_001_query_returns_raw_answer_sources_and_citations(tmp_root: Path, monkeypatch) -> None:
    raw = "  The weights become INT8 [1] ... [7] [2]\n"
    gen = FakeGenerator(replies=[raw], model_id="phi2")
    spy = _PrepareSpy(monkeypatch)
    orc = _orc(tmp_root, gen)
    resp = orc.query(_req(top_k=3))

    assert isinstance(resp, RagQueryResponse)
    assert resp.answer == raw  # byte-for-byte, surrounding whitespace included
    assert not resp.abstained and not resp.answer_empty
    assert len(gen.calls) == 1 and len(spy.calls) == 1
    prepared = spy.calls[0]["prepared"]
    assert gen.calls[0]["prompt"] == prepared.prompt  # retrieval -> gate -> prepare_prompt -> engine
    assert gen.calls[0]["max_tokens"] == prepared.max_tokens and gen.calls[0]["stop"] == list(prepared.stop)
    assert len(prepared.passages) == 3
    assert [s.text for s in resp.sources] == prepared.passages
    assert [s.index for s in resp.sources] == [1, 2, 3]
    retrieved = orc.retrieve(RetrieveRequest(query=IN_QUERY, corpus=DEMO, top_k=3))
    assert [s.doc_id for s in resp.sources] == [p.doc_id for p in retrieved.passages]
    assert resp.cited_indices == [1, 2]  # [7] is not a valid index with 3 sources
    assert resp.model_cited is True
    assert [s.cited for s in resp.sources] == [True, True, False]
    assert resp.corpus == DEMO and resp.model_id == "phi2" and resp.disclaimer


def test_ORC_001_uncited_answer_is_flagged_and_left_unchanged(tmp_root: Path) -> None:
    raw = "Quantization stores weights in eight bits."
    orc = _orc(tmp_root, FakeGenerator(replies=[raw], model_id="phi2"))
    resp = orc.query(_req(top_k=3))
    assert resp.answer == raw
    assert resp.model_cited is False and resp.cited_indices == []
    assert not any(s.cited for s in resp.sources) and len(resp.sources) == 3


# ================================================================================================ ORC-002
def test_ORC_002_whitespace_answer_is_kept_and_flagged_empty(tmp_root: Path) -> None:
    orc = _orc(tmp_root, FakeGenerator(replies=["  "], model_id="phi2"))
    resp = orc.query(_req(top_k=3))
    assert resp.answer == "  "
    assert resp.answer_empty is True and resp.cited_indices == [] and resp.model_cited is False
    assert not resp.abstained
    for source in resp.sources:  # no passage text ever reaches the answer
        assert source.text not in resp.answer


def test_ORC_002_empty_answer_is_not_filled_with_passage_text(tmp_root: Path) -> None:
    orc = _orc(tmp_root, FakeGenerator(replies=[""], model_id="phi2"))
    resp = orc.query(_req(top_k=3))
    assert resp.answer == "" and resp.answer_empty is True and resp.sources


def test_ORC_002_not_confident_abstains_without_calling_the_engine(tmp_root: Path) -> None:
    gen = FakeGenerator(replies=["should never be generated"], model_id="phi2")
    orc = _orc(tmp_root, gen, thresholds=NEVER)
    resp = orc.query(_req())
    assert resp.abstained is True and resp.confidence.confident is False
    assert resp.answer == ABSTAIN_MESSAGE
    assert gen.calls == []
    assert resp.sources == [] and resp.cited_indices == [] and resp.finish_reason is None

    # abstain=False: the engine answers anyway, with the not-confident prompt
    resp2 = orc.query(_req(abstain=False))
    assert not resp2.abstained and resp2.answer == "should never be generated" and len(gen.calls) == 1


def test_ORC_002_no_code_path_copies_passage_text_into_the_answer() -> None:
    src = Path(orc_module.__file__).read_text(encoding="utf-8")
    # the answer is built only from engine pieces or the abstain message
    assert "answer=answer" in src and "answer=ABSTAIN_MESSAGE" in src
    assert src.count("answer=") == 2
    assert "pieces.append(piece)" in src and "pieces.append(text)" in src


# ================================================================================================ ORC-003
def test_ORC_003_from_config_without_gguf_is_retrieval_only(tmp_root: Path, fake_encoder_assets) -> None:
    orc = RagOrchestrator.from_config(paths=Paths(root=tmp_root))
    try:
        assert orc.engine is None and orc.model_id is None and orc.llm_reason
        resp = orc.retrieve(RetrieveRequest(query="chest pain radiating to the left arm", corpus=DEMO))
        assert resp.passages and resp.corpus == DEMO
        with pytest.raises(EngineNotReadyError):
            orc.query(_req())
        with pytest.raises(EngineNotReadyError):
            orc.stream_query(_req())
        health = orc.health()
        assert health.status == "degraded" and health.mode == "retrieval_only"
        assert health.model_id is None and health.llm_reason == orc.llm_reason
        assert any(orc.llm_reason in w for w in health.warnings)
        assert orc.metrics().errors_total == 2
    finally:
        orc.close()
        orc.close()  # idempotent


def test_ORC_003_load_llm_false_reports_the_reason(tmp_root: Path, fake_encoder_assets) -> None:
    with RagOrchestrator.from_config(paths=Paths(root=tmp_root), load_llm=False) as orc:
        assert orc.engine is None and orc.llm_reason == orc_module.LLM_DISABLED_REASON
        health = orc.health()
        assert health.status == "degraded" and health.mode == "retrieval_only"
        assert health.llm_reason == orc_module.LLM_DISABLED_REASON
        assert orc.retrieve(RetrieveRequest(query=IN_QUERY, corpus=DEMO)).passages


def test_ORC_003_health_ok_with_engine(tmp_root: Path) -> None:
    orc = _orc(tmp_root, FakeGenerator(model_id="phi2"))
    health = orc.health()
    assert health.status == "ok" and health.mode == "full" and health.model_id == "phi2"


# ================================================================================================ ORC-004
def test_ORC_004_stream_emits_retrieval_tokens_done(tmp_root: Path) -> None:
    raw = "INT8 weights [1] save memory."
    orc = _orc(tmp_root, FakeGenerator(replies=[raw], model_id="phi2"))
    events = list(orc.stream_query(_req(top_k=3)))
    types_ = [e.type for e in events]
    assert types_[0] == "retrieval" and types_[-1] == "done"
    assert set(types_[1:-1]) == {"token"} and len(types_) > 3
    assert all(isinstance(e, StreamEvent) for e in events)
    tokens = [e.data for e in events if e.type == "token"]
    done = events[-1].data
    assert done.answer == "".join(tokens) == raw
    assert done.cited_indices == [1]
    assert events[0].data.passages and events[0].data.corpus == DEMO


def test_ORC_004_abstained_stream_is_retrieval_then_done(tmp_root: Path) -> None:
    gen = FakeGenerator(model_id="phi2")
    orc = _orc(tmp_root, gen, thresholds=NEVER)
    events = list(orc.stream_query(_req()))
    assert [e.type for e in events] == ["retrieval", "done"]
    assert events[-1].data.abstained and events[-1].data.answer == ABSTAIN_MESSAGE and gen.calls == []


def _engine(tmp_path: Path) -> EdgeLLMEngine:
    return EdgeLLMEngine(write_fake_gguf(tmp_path / "fake.gguf"), model_id="phi2", n_ctx=2048, timeout_s=10.0)


def test_ORC_004_closing_after_first_token_cancels_generation(tmp_root: Path, fake_llama_cpp, tmp_path) -> None:
    fake_llama_cpp.reply = " ".join(f"word{i}" for i in range(200))
    fake_llama_cpp.piece_delay_s = 0.01
    engine = _engine(tmp_path)
    orc = _orc(tmp_root, engine)
    try:
        it = orc.stream_query(_req(top_k=2))
        assert next(it).type == "retrieval"
        first = next(it)
        assert first.type == "token" and first.data.strip() == "word0"
        it.close()
        assert engine._lock.acquire(timeout=5.0), "engine lock still held after the stream was closed"
        engine._lock.release()
        deadline = time.monotonic() + 5.0
        while (engine.last_stats is None or engine.last_stats.finish_reason != "cancelled") and (
            time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert engine.last_stats is not None and engine.last_stats.finish_reason == "cancelled"
        assert engine.last_stats.completion_tokens < 200

        # closing before the first token: the engine is never asked to generate
        n_completions = sum(1 for e in fake_llama_cpp.events if e[0] == "completion")
        it2 = orc.stream_query(_req(top_k=2))
        assert next(it2).type == "retrieval"
        it2.close()
        assert sum(1 for e in fake_llama_cpp.events if e[0] == "completion") == n_completions

        # the engine is usable afterwards
        fake_llama_cpp.piece_delay_s = 0.0
        fake_llama_cpp.reply = "done [1]"
        assert orc.query(_req(top_k=2)).answer == "done [1]"
    finally:
        orc.close()


def test_ORC_004_engine_error_propagates(tmp_root: Path, fake_llama_cpp, tmp_path) -> None:
    fake_llama_cpp.reply = "one two three four"
    fake_llama_cpp.raise_after = 1
    orc = _orc(tmp_root, _engine(tmp_path))
    try:
        it = orc.stream_query(_req(top_k=2))
        with pytest.raises(GenerationError):
            list(it)
        with pytest.raises(GenerationError):
            orc.query(_req(top_k=2))
        assert orc.metrics().errors_total == 2
    finally:
        orc.close()


# ================================================================================================ ORC-005
class _StatsGenerator(FakeGenerator):
    """FakeGenerator that publishes engine-style GenerationStats after each stream."""

    def stream(self, prompt, *, max_tokens, temperature, stop, cancel=None):
        pieces = list(super().stream(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop, cancel=cancel))
        yield from pieces
        self.last_stats = GenerationStats(
            prompt_tokens=self.count_tokens(prompt),
            completion_tokens=len(pieces),
            lock_wait_ms=3.0,
            prompt_eval_ms=7.0,
            ttft_ms=11.0,
            generation_ms=250.0,
            tokens_per_s=0.0,
            finish_reason="stop",
        )


def test_ORC_005_query_telemetry_fields(tmp_root: Path) -> None:
    gen = _StatsGenerator(replies=["alpha beta gamma delta epsilon [1]"], model_id="phi2")
    orc = _orc(tmp_root, gen)
    first = orc.query(_req(top_k=3))
    second = orc.query(_req(top_k=3))
    assert first.telemetry.cold is True and second.telemetry.cold is False
    for resp in (first, second):
        t = resp.telemetry
        for name, value in t.model_dump().items():
            if name != "cold":
                assert value >= 0, name
        assert t.lock_wait_ms == 3.0 and t.prompt_eval_ms == 7.0 and t.generation_ms == 250.0
        assert t.completion_tokens == 6 and t.prompt_tokens > 0
        assert t.tokens_per_s == pytest.approx(t.completion_tokens / 0.25)
        assert t.total_ms >= t.ttft_ms > 0.0
        assert t.peak_rss_mb >= t.rss_mb > 0.0
        assert resp.finish_reason == "stop"


def test_ORC_005_tokens_per_s_without_engine_stats(tmp_root: Path) -> None:
    orc = _orc(tmp_root, FakeGenerator(replies=["a b c d"], model_id="phi2"))
    t = orc.query(_req(top_k=2)).telemetry
    assert t.completion_tokens == 4
    if t.generation_ms > 0:
        assert t.tokens_per_s == pytest.approx(4 / (t.generation_ms / 1000.0))
    else:
        assert t.tokens_per_s == 0.0


def test_ORC_005_memory_usage_mb_peak_source(monkeypatch: pytest.MonkeyPatch) -> None:
    rss, peak = memory_usage_mb()
    assert peak >= rss > 0.0
    if sys.platform == "win32":
        info = types.SimpleNamespace(rss=100_000_000, peak_wset=250_000_000)
        fake_psutil = types.SimpleNamespace(Process=lambda: types.SimpleNamespace(memory_info=lambda: info))
        monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
        assert memory_usage_mb() == (100.0, 250.0)
    else:
        import resource

        info = types.SimpleNamespace(rss=100_000_000)
        fake_psutil = types.SimpleNamespace(Process=lambda: types.SimpleNamespace(memory_info=lambda: info))
        monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
        monkeypatch.setattr(resource, "getrusage", lambda who: types.SimpleNamespace(ru_maxrss=300_000))
        expected = 0.3 if sys.platform == "darwin" else 300_000 * 1024 / 1e6
        assert memory_usage_mb() == (100.0, pytest.approx(max(100.0, expected)))


def test_ORC_005_metrics_aggregate_warm_queries(tmp_root: Path) -> None:
    gen = _StatsGenerator(replies=["alpha beta [1]"], model_id="phi2")
    orc = _orc(tmp_root, gen)
    orc.query(_req(top_k=2))  # cold
    orc.query(_req(top_k=2))
    orc.query(_req(top_k=2))
    abstained = orc.query(_req(OFF_QUERY, top_k=2))
    assert abstained.abstained
    orc.retrieve(RetrieveRequest(query=IN_QUERY, corpus=DEMO))
    with pytest.raises(CorpusUnavailableError):
        orc.query(RagQueryRequest(query=IN_QUERY, corpus="custom-0123456789ab"))
    m = orc.metrics()
    assert m.requests_total == 6 and m.queries_total == 5 and m.retrievals_total == 1
    assert m.abstentions_total == 1 and m.errors_total == 1
    assert m.warm_query_ms["n"] == 3  # 2 warm answered + 1 warm abstained; the cold query is not a warm sample
    assert m.ttft_ms["n"] == 2 and m.tokens_per_s["n"] == 2
    assert m.tokens_per_s["mean"] == pytest.approx(3 / 0.25)
    assert m.warm_query_ms["p95"] >= m.warm_query_ms["p50"] > 0.0
    assert f"query:{DEMO}/medqa_ft/flat" in m.cold_start_ms
    assert m.peak_rss_mb >= m.rss_mb > 0.0


def test_ORC_005_query_metrics_unit() -> None:
    qm = telemetry.QueryMetrics(max_samples=2)
    for _ in range(3):
        qm.request("query")
        qm.query_done(cold=False, index="x", total_ms=10.0, abstained=False, ttft_ms=5.0, tokens_per_s=4.0)
    snap = qm.snapshot()
    assert snap["warm_query_ms"]["n"] == 2  # bounded window
    with pytest.raises(ValueError):
        qm.request("bogus")


# ================================================================================================ ORC-006
def test_ORC_006_from_config_defaults_to_medqa_memory_with_fallback(
    tmp_root: Path, fake_encoder_assets, fake_llama_cpp
) -> None:
    paths = Paths(root=tmp_root)
    assert not paths.medqa_split("train").exists()
    cfg = EdgeConfig()
    write_fake_gguf(cfg.resolve(cfg.llm.models["phi2"].gguf, paths))
    fake_llama_cpp.reply = "an answer"
    with RagOrchestrator.from_config(paths=paths) as orc:
        assert orc.assets.config.retriever.default_corpus == config.CORPUS_MEDQA_MEMORY
        assert orc.engine is not None and orc.model_id == "phi2"
        health = orc.health()
        assert health.default_corpus == config.CORPUS_MEDQA_MEMORY and health.corpus_fallback is True
        assert health.status == "ok"
        resp = orc.query(RagQueryRequest(query="chest pain radiating to the left arm", abstain=False))
        assert resp.corpus == config.CORPUS_MEDQA_MEMORY_DEMO and resp.corpus_fallback is True
        assert any("python scripts/download_medqa.py" in w for w in resp.warnings)
        assert resp.answer == "an answer"


def test_ORC_006_edge_config_settings_reach_packing_and_engine(
    tmp_root: Path, fake_encoder_assets, fake_llama_cpp, monkeypatch
) -> None:
    paths = Paths(root=tmp_root)
    data = EdgeConfig().model_dump(mode="json")
    data["llm"].update({"max_query_tokens": 32, "context_safety_margin": 77, "freeform_max_tokens": 40})
    data["hardware"]["profile"] = "default"
    cfg_path = tmp_root / "custom_edge.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = EdgeConfig.model_validate(data)
    write_fake_gguf(cfg.resolve(cfg.llm.models["phi2"].gguf, paths))
    fake_llama_cpp.reply = "ok"
    spy = _PrepareSpy(monkeypatch)

    words = [f"w{i}" for i in range(99)] + ["END"]
    with RagOrchestrator.from_config(cfg_path, paths=paths) as orc:
        resp = orc.query(RagQueryRequest(query=" ".join(words), corpus=DEMO, abstain=False))
        assert resp.query_truncated is True
        call = spy.calls[0]
        settings = call["kw"]["settings"]
        assert settings == orc.assets.config.generation_settings("phi2", paths)
        assert settings.max_query_tokens == 32 and settings.context_safety_margin == 77 and settings.max_tokens == 40
        prepared = call["prepared"]
        assert "END" in prepared.prompt and "w0 " not in prepared.prompt
        completion = [e for e in fake_llama_cpp.events if e[0] == "completion"][-1][2]
        assert completion["max_tokens"] == 40 and completion["prompt"] == prepared.prompt

        # request overrides win over the edge config
        orc.query(RagQueryRequest(query="short question", corpus=DEMO, abstain=False, max_tokens=20))
        completion = [e for e in fake_llama_cpp.events if e[0] == "completion"][-1][2]
        assert completion["max_tokens"] == 20


def test_ORC_006_scaffold_that_cannot_fit_raises_context_overflow(tmp_root: Path) -> None:
    gen = FakeGenerator(n_ctx=300, model_id="phi2")
    orc = _orc(tmp_root, gen)
    with pytest.raises(ContextOverflowError):
        orc.query(_req(max_tokens=290))
    assert gen.calls == []


def test_ORC_006_concurrent_queries_complete(tmp_root: Path) -> None:
    gen = FakeGenerator(replies=lambda prompt: "answer [1]", model_id="phi2")
    orc = _orc(tmp_root, gen)
    results: list[RagQueryResponse] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker(i: int) -> None:
        try:
            resp = orc.query(_req(f"{IN_QUERY} {i}", top_k=2))
            with lock:
                results.append(resp)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors and len(results) == 4
    assert all(r.answer == "answer [1]" and r.cited_indices == [1] for r in results)
    assert orc.metrics().queries_total == 4
