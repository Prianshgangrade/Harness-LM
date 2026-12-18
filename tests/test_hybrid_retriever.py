"""Tests of the hybrid area: corpus registry (`corpora`), `HybridRetriever` and `scripts/calibrate_confidence.py`.

Feature ids HYB-001 .. HYB-008 (harness/features.json). Unit tests use the shared fakes of tests/conftest.py and a
temp `HARNESS_LM_ROOT` (`tmp_root`: committed val split + INT8 students, no train split). Tests that need the
downloaded MedQA train split / the committed calibration carry the `data` marker.
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import REPO_ROOT, FakeEncoder, FakeReranker, ProgressFakeEncoder

from harness_lm import config, data
from harness_lm.config import CUSTOM_CORPUS_CACHE_SIZE, Paths, RetrievalSettings
from harness_lm.contracts import RetrieveRequest
from harness_lm.corpora import CorpusInfo, available_corpora, load_corpus, load_custom_corpus
from harness_lm.errors import ConfigError, CorpusUnavailableError
from harness_lm.hybrid_retriever import HybridRetriever, IndexBuildReport
from harness_lm.offline_asset_manager import ConfidenceThresholds, EdgeConfig, OfflineAssetManager
from harness_lm.offline_asset_manager.edge_config import RetrieverSection
from harness_lm.ui import index_name

DEMO_QUERY = "how does INT8 quantization shrink models"


# ------------------------------------------------------------------------------------------------ helpers
def _medqa_row(i: int) -> dict:
    return {
        "question": f"A {20 + i}-year-old patient number {i} presents with symptom{i} and sign{i}. Diagnosis?",
        "answer": f"Disease {i}",
        "answer_idx": "A",
        "options": {"A": f"Disease {i}", "B": f"Other {i}", "C": f"Third {i}", "D": f"Fourth {i}"},
        "meta_info": "step1",
    }


def _write_train(paths: Paths, n: int = 12) -> list[dict]:
    rows = [_medqa_row(i) for i in range(n)]
    rows.append(dict(rows[0]))  # a duplicate question -> one document, two examples
    data.write_jsonl(paths.medqa_split("train"), rows)
    return rows


def _assets(root: Path, *, retriever: RetrieverSection | None = None) -> OfflineAssetManager:
    cfg = EdgeConfig(retriever=retriever) if retriever is not None else EdgeConfig()
    return OfflineAssetManager(cfg, paths=Paths(root=root))


def _fake_retriever(
    root: Path, encoder=None, *, reranker=None, retriever: RetrieverSection | None = None, index_type: str = "hnsw"
) -> tuple[HybridRetriever, FakeEncoder]:
    enc = encoder if encoder is not None else ProgressFakeEncoder()
    hr = HybridRetriever(
        _assets(root, retriever=retriever),
        settings=RetrievalSettings(encode_workers=1, index_type=index_type),  # type: ignore[arg-type]
        reranker=reranker,
        encoder_factory=lambda key: enc,
    )
    return hr, enc


def _corpus_encodes(enc: FakeEncoder, n_docs: int) -> int:
    return sum(1 for call in enc.calls if len(call) == n_docs)


def _load_script():
    path = REPO_ROOT / "scripts" / "calibrate_confidence.py"
    spec = importlib.util.spec_from_file_location("calibrate_confidence_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ================================================================================================ HYB-001
def test_HYB_001_default_medqa_memory_from_train(tmp_root: Path) -> None:
    paths = Paths(root=tmp_root)
    rows = _write_train(paths)
    info = load_corpus(paths=paths)
    assert info.key == info.requested == config.CORPUS_MEDQA_MEMORY
    assert not info.fallback and info.warning is None and info.source_split == "train"
    assert len(info.documents) == 12 and len(info.examples) == 13
    assert len(info.example_documents) == len(info.documents)
    for doc, src in zip(info.documents, info.example_documents, strict=True):
        assert src is not None and doc == data.case_memory_passage(info.examples[src])
    assert info.examples[0].question == rows[0]["question"]
    assert available_corpora(paths)[config.CORPUS_MEDQA_MEMORY] is True


def test_HYB_001_fallback_to_demo_memory_without_train(tmp_root: Path) -> None:
    paths = Paths(root=tmp_root)
    info = load_corpus(config.CORPUS_MEDQA_MEMORY, paths)
    assert info.key == config.CORPUS_MEDQA_MEMORY_DEMO and info.requested == config.CORPUS_MEDQA_MEMORY
    assert info.fallback is True and info.source_split == "val-half"
    assert info.warning is not None and "python scripts/download_medqa.py" in info.warning
    assert "data/medqa_raw/train.jsonl" in info.warning
    val = data.load_medqa_split("val", paths=paths)
    assert info.documents == tuple(data.build_case_memory(data.hash_split(val, 0.5)[0]))
    assert len(info.examples) == len(info.documents) > 500
    assert available_corpora(paths) == {
        "medqa-memory": False,
        "medqa-memory-demo": True,
        "med-knowledge": False,
        "demo": True,
    }


def test_HYB_001_key_none_uses_default_and_demo_only_when_asked(tmp_root: Path) -> None:
    paths = Paths(root=tmp_root)
    assert load_corpus(None, paths, default="demo").key == "demo"
    assert load_corpus(None, paths).requested == config.DEFAULT_CORPUS == "medqa-memory"
    demo = load_corpus("demo", paths)
    assert demo.documents == tuple(data.DEMO_DOCUMENTS) and demo.examples == ()
    assert demo.example_documents == (None,) * len(data.DEMO_DOCUMENTS)
    # no default path ever yields the 8-doc demo corpus
    assert load_corpus(None, paths).key != "demo"


def test_HYB_001_med_knowledge_missing_and_examples_join(tmp_root: Path) -> None:
    paths = Paths(root=tmp_root)
    with pytest.raises(CorpusUnavailableError, match="build_medical_datasets.py"):
        load_corpus("med-knowledge", paths)
    corpus_rows = [
        {"id": "card-01", "source": "reference_card", "subject": "Biostatistics", "text": "Sensitivity is TP/(TP+FN)."},
        {"id": "mmq-a1", "source": "medmcqa_train", "subject": "Pharmacology", "text": "Aspirin inhibits COX."},
        {"id": "mmq-b2", "source": "medmcqa_train", "subject": "", "text": "Insulin lowers glucose."},
        {"id": "pqa-123", "source": "pubmedqa_artificial", "subject": "", "text": "A cohort study context."},
    ]
    data.write_jsonl(paths.med_knowledge_corpus, corpus_rows)
    info = load_corpus("med-knowledge", paths)
    assert (
        info.documents[1] == "[Pharmacology] Aspirin inhibits COX." and info.documents[2] == "Insulin lowers glucose."
    )
    assert info.examples == () and info.example_documents == (None,) * 4
    with pytest.raises(CorpusUnavailableError, match="build_medical_datasets.py"):
        load_corpus("med-knowledge", paths, with_examples=True)  # MedMCQA train missing
    mmq = []
    for rid, q in (("zz9", "Unrelated?"), ("b2", "Which hormone lowers glucose?"), ("a1", "Which drug inhibits COX?")):
        row = _medqa_row(0)
        row.update(id=rid, subject="X", question=q)
        mmq.append(row)
    data.write_jsonl(paths.medmcqa_split("train"), mmq)
    info = load_corpus("med-knowledge", paths, with_examples=True)
    assert info.example_documents[0] is None and info.example_documents[3] is None  # card- / pqa-
    assert info.examples[info.example_documents[1]].question == "Which drug inhibits COX?"
    assert info.examples[info.example_documents[2]].question == "Which hormone lowers glucose?"
    assert len(info.examples) == 2  # the unrelated train row is not joined


@pytest.mark.parametrize("bad", ["notes.txt", "../x.txt", "C:/x.txt", "/etc/passwd", "custom-0123456789ab", ""])
def test_HYB_001_paths_are_refused_without_reading(tmp_root: Path, monkeypatch, bad: str) -> None:
    paths = Paths(root=tmp_root)
    (tmp_root / "notes.txt").write_text("a passage\n", encoding="utf-8")

    def forbidden(*a, **k):
        raise AssertionError("a file was read for a non-registry key")

    monkeypatch.setattr(data, "read_jsonl", forbidden)
    monkeypatch.setattr(data, "load_medqa_split", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    if bad == "/etc/passwd":
        bad = str((tmp_root / "notes.txt").resolve())  # an absolute path on every platform
    with pytest.raises(CorpusUnavailableError) as err:
        load_corpus(bad, paths)
    assert "medqa-memory" in str(err.value) and err.value.code.value == "CORPUS_UNAVAILABLE"


def test_HYB_001_custom_corpus_key_and_empty_text() -> None:
    info = load_custom_corpus("first passage\n\nsecond passage\nfirst passage\n")
    assert info.documents == ("first passage", "second passage")
    assert info.key.startswith("custom-") and len(info.key) == len("custom-") + 12
    import re

    assert re.fullmatch(config.CUSTOM_CORPUS_KEY_RE, info.key)
    assert info.warning is not None and "duplicate" in info.warning
    assert load_custom_corpus("second passage\nfirst passage").key != info.key  # order-sensitive content hash
    assert load_custom_corpus("first passage\nsecond passage").key == info.key
    for empty in ("", "   \n\n"):
        with pytest.raises(CorpusUnavailableError):
            load_custom_corpus(empty)


def test_HYB_001_manifest_mismatch_refuses_corpus(tmp_root: Path) -> None:
    paths = Paths(root=tmp_root)
    _write_train(paths)
    train = paths.medqa_split("train")
    import hashlib

    good = {
        "asset_id": "corpus:medqa-memory",
        "kind": "corpus",
        "path": "data/medqa_raw/train.jsonl",
        "sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "size_bytes": train.stat().st_size,
    }
    manifest = {"schema": "harness-lm.manifest.v1", "created_utc": "x", "entries": [good]}
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    assert load_corpus("medqa-memory", paths).key == "medqa-memory"
    manifest["entries"][0] = {**good, "sha256": "0" * 64}
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CorpusUnavailableError) as err:
        load_corpus("medqa-memory", paths)
    assert err.value.details["code"] == "ASSET_CHECKSUM_MISMATCH"


# ================================================================================================ HYB-002
def test_HYB_002_builds_reuses_and_reloads_from_cache(tmp_root: Path) -> None:
    hr, enc = _fake_retriever(tmp_root)
    pipe, info = hr.pipeline_for("demo")
    assert info.key == "demo" and len(pipe.corpus) == 8
    index_dir = Paths(root=tmp_root).index_dir(index_name("demo", "medqa_ft", "hnsw"))
    assert (index_dir / "metadata.json").is_file() and (index_dir / "index.faiss").is_file()
    assert _corpus_encodes(enc, 8) == 1
    again, _ = hr.pipeline_for("demo", "medqa_ft", "hnsw")
    assert again is pipe and _corpus_encodes(enc, 8) == 1  # reused in memory
    assert hr.loaded_indexes() == {"demo/medqa_ft/hnsw": 8}
    report = hr.build_index("demo")
    assert isinstance(report, IndexBuildReport) and report.loaded_from_cache is False
    assert report.index_dir == "outputs/harness_lm/" + index_dir.name
    hr.close()

    hr2, enc2 = _fake_retriever(tmp_root)
    report2 = hr2.build_index("demo")
    assert report2.loaded_from_cache is True and report2.num_documents == 8
    assert enc2.calls == []  # nothing re-encoded
    hr2.close()


def test_HYB_002_corrupt_cache_or_new_signature_rebuilds(tmp_root: Path) -> None:
    hr, _ = _fake_retriever(tmp_root)
    hr.build_index("demo")
    hr.close()
    index_dir = Paths(root=tmp_root).index_dir(index_name("demo", "medqa_ft", "hnsw"))
    (index_dir / "metadata.json").write_text("{not json", encoding="utf-8")
    hr2, enc2 = _fake_retriever(tmp_root)
    rep = hr2.build_index("demo")
    assert rep.loaded_from_cache is False and _corpus_encodes(enc2, 8) == 1
    hr2.close()
    # the rebuilt cache is valid again
    hr3, _ = _fake_retriever(tmp_root)
    assert hr3.build_index("demo").loaded_from_cache is True
    hr3.close()
    # a different encoder signature -> rebuild
    hr4, enc4 = _fake_retriever(tmp_root, ProgressFakeEncoder(dim=32))
    assert hr4.build_index("demo").loaded_from_cache is False and _corpus_encodes(enc4, 8) == 1
    hr4.close()


def test_HYB_002_custom_corpus_lru(tmp_root: Path) -> None:
    hr, _ = _fake_retriever(tmp_root)
    infos = [load_custom_corpus(f"custom passage {i} alpha\ncustom passage {i} beta") for i in range(5)]
    for info in infos[:CUSTOM_CORPUS_CACHE_SIZE]:
        assert hr.register_custom_corpus(info) == info.key
        hr.pipeline_for(info.key)
    hr.pipeline_for(infos[0].key)  # infos[1] becomes the least recently used
    hr.register_custom_corpus(infos[4])
    loaded = hr.loaded_indexes()
    assert f"{infos[1].key}/medqa_ft/hnsw" not in loaded
    assert f"{infos[0].key}/medqa_ft/hnsw" in loaded
    with pytest.raises(CorpusUnavailableError):
        hr.pipeline_for(infos[1].key)  # dropped from the registry
    index_dir = Paths(root=tmp_root).index_dir(index_name(infos[1].key, "medqa_ft", "hnsw"))
    assert (index_dir / "metadata.json").is_file()  # its on-disk cache stays
    hr.pipeline_for(infos[4].key)
    with pytest.raises(CorpusUnavailableError):
        hr.pipeline_for("custom-0123456789ab")  # never registered
    with pytest.raises(ConfigError):
        hr.pipeline_for("demo", encoder="no_such_encoder")
    hr.close()


# ================================================================================================ HYB-003
def test_HYB_003_same_corpus_from_8_threads_encodes_once(tmp_root: Path) -> None:
    hr, enc = _fake_retriever(tmp_root)
    barrier = threading.Barrier(8)
    results: list = []
    errors: list = []

    def worker() -> None:
        try:
            barrier.wait()
            results.append(hr.pipeline_for("demo")[0])
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors and len(results) == 8
    assert all(p is results[0] for p in results)
    assert _corpus_encodes(enc, 8) == 1
    hr.close()


def test_HYB_003_different_corpora_build_concurrently(tmp_root: Path) -> None:
    started, release = threading.Event(), threading.Event()

    def on_row(i: int) -> None:
        if threading.current_thread().name == "slow-build" and i == 0:
            started.set()
            assert release.wait(30)

    hr, _ = _fake_retriever(tmp_root, ProgressFakeEncoder(on_row=on_row))
    slow = threading.Thread(target=hr.build_index, args=("medqa-memory-demo",), name="slow-build")
    slow.start()
    try:
        assert started.wait(30)
        assert hr.building_indexes() == ["medqa-memory-demo/medqa_ft/hnsw"]
        t0 = time.perf_counter()
        rep = hr.build_index("demo")  # must not wait for the medqa-memory-demo build
        assert rep.num_documents == 8 and time.perf_counter() - t0 < 10
        assert hr.building_indexes() == ["medqa-memory-demo/medqa_ft/hnsw"]
        assert "demo/medqa_ft/hnsw" in hr.loaded_indexes()
    finally:
        release.set()
        slow.join(60)
    assert hr.building_indexes() == []
    assert set(hr.loaded_indexes()) == {"demo/medqa_ft/hnsw", "medqa-memory-demo/medqa_ft/hnsw"}
    hr.close()


def test_HYB_003_real_encoder_retrieve_while_other_build_blocked(tmp_root: Path) -> None:
    assets = OfflineAssetManager(EdgeConfig(), paths=Paths(root=tmp_root))
    hr = HybridRetriever(assets, settings=assets.config.retrieval_settings(workers=2))
    blocked, release = threading.Event(), threading.Event()
    seen: list[tuple[int, int]] = []

    def progress(done: int, total: int) -> None:
        seen.append((done, total))
        if done < total and not blocked.is_set():
            blocked.set()
            assert release.wait(120)

    build = threading.Thread(target=hr.build_index, args=("medqa-memory-demo",), kwargs={"progress": progress})
    build.start()
    try:
        assert blocked.wait(120), "the build never reported progress"
        assert hr.building_indexes() == ["medqa-memory-demo/medqa_ft/hnsw"]
        out: list = []
        query = threading.Thread(
            target=lambda: out.append(hr.retrieve(RetrieveRequest(query=DEMO_QUERY, corpus="demo")))
        )
        query.start()
        query.join(60)
        assert not query.is_alive() and out, "retrieve on demo waited for the blocked build"
        assert out[0].corpus == "demo" and out[0].passages
        assert build.is_alive() and hr.building_indexes() == ["medqa-memory-demo/medqa_ft/hnsw"]
    finally:
        release.set()
        build.join(300)
    assert seen[-1][0] == seen[-1][1] == 636
    assert hr.building_indexes() == []
    hr.close()


# ================================================================================================ HYB-004
def test_HYB_004_retrieve_response_fields(tmp_root: Path) -> None:
    hr, _ = _fake_retriever(tmp_root, reranker=FakeReranker())
    resp = hr.retrieve(RetrieveRequest(query=DEMO_QUERY, corpus="demo", top_k=3))
    assert resp.corpus == "demo" and resp.corpus_label and not resp.corpus_fallback
    assert resp.encoder == "medqa_ft" and resp.index_type == "hnsw" and resp.mode == "hybrid"
    assert resp.num_documents == 8 and resp.cold is True and resp.loaded_from_cache is False
    assert [p.rank for p in resp.passages] == [1, 2, 3]
    for p in resp.passages:
        assert 0 <= p.doc_id < 8 and p.text == data.DEMO_DOCUMENTS[p.doc_id]
        assert p.rerank_score is None and p.retrieval_mode == "hybrid"
    assert resp.passages[0].doc_id == 3  # the INT8 quantization sentence
    assert resp.passages[0].bm25_score > 0 and resp.passages[0].semantic_score > 0
    t = resp.timings
    assert t.encode_ms >= 0 and t.search_ms >= 0 and t.rerank_ms == 0 and t.total_ms >= t.encode_ms + t.search_ms
    assert resp.confidence.confident is True
    assert any("uncalibrated confidence thresholds for medqa_ft/demo" in w for w in resp.warnings)

    again = hr.retrieve(RetrieveRequest(query=DEMO_QUERY, corpus="demo", use_reranker=True))
    assert again.cold is False
    assert again.passages and all(p.rerank_score is not None for p in again.passages)
    assert len(again.passages) == hr.rerank_settings.keep
    hr.close()


def test_HYB_004_calibrated_thresholds_flip_the_verdict(tmp_root: Path) -> None:
    strict = ConfidenceThresholds(min_semantic=0.99, min_bm25=40.0, min_coverage=1.0, source="calibrated: test@x")
    hr, _ = _fake_retriever(tmp_root, retriever=RetrieverSection(confidence={"medqa_ft/demo": strict}))
    resp = hr.retrieve(RetrieveRequest(query=DEMO_QUERY, corpus="demo"))
    assert resp.confidence.confident is False
    assert not any("uncalibrated" in w for w in resp.warnings)
    hr.close()
    hr2, _ = _fake_retriever(tmp_root)  # same query under the global defaults -> confident
    assert hr2.retrieve(RetrieveRequest(query=DEMO_QUERY, corpus="demo")).confidence.confident is True
    hr2.close()


def test_HYB_004_default_corpus_fallback_and_reranker_warnings(tmp_root: Path) -> None:
    hr, _ = _fake_retriever(tmp_root, retriever=RetrieverSection(default_corpus="demo"))
    resp = hr.retrieve(RetrieveRequest(query=DEMO_QUERY))  # corpus None -> edge config default_corpus
    assert resp.corpus == "demo"
    resp = hr.retrieve(RetrieveRequest(query=DEMO_QUERY, corpus="demo", use_reranker=True))
    assert any("reranker unavailable" in w for w in resp.warnings)
    assert resp.passages and all(p.rerank_score is None for p in resp.passages)
    hr.close()

    hr2, _ = _fake_retriever(tmp_root)  # default config: medqa-memory -> fallback on a root without train
    resp = hr2.retrieve(RetrieveRequest(query="chest pain radiating to the left arm"))
    assert resp.corpus == "medqa-memory-demo" and resp.corpus_fallback is True
    assert any("python scripts/download_medqa.py" in w for w in resp.warnings)
    assert any("uncalibrated confidence thresholds for medqa_ft/medqa-memory-demo" in w for w in resp.warnings)
    hr2.close()


# ================================================================================================ HYB-005
def test_HYB_005_build_index_forwards_progress(tmp_root: Path) -> None:
    hr, enc = _fake_retriever(tmp_root)
    calls: list[tuple[int, int]] = []
    rep = hr.build_index("medqa-memory-demo", progress=lambda d, t: calls.append((d, t)))
    assert isinstance(rep, IndexBuildReport)
    assert rep.corpus == "medqa-memory-demo" and rep.encoder == "medqa_ft" and rep.index_type == "hnsw"
    assert rep.num_documents == 636 and rep.loaded_from_cache is False and rep.seconds >= 0
    assert rep.fallback is False and rep.warning is None
    assert calls == [(d, t) for d, t, _ in enc.progress_calls] and calls[-1] == (636, 636)
    assert [d for d, _ in calls] == sorted(d for d, _ in calls) and len(calls) > 2
    hr.close()
    # cached load: progress completes once
    hr2, _ = _fake_retriever(tmp_root)
    calls2: list[tuple[int, int]] = []
    assert hr2.build_index("medqa-memory-demo", progress=lambda d, t: calls2.append((d, t))).loaded_from_cache
    assert calls2 == [(636, 636)]
    hr2.close()


def test_HYB_005_real_encoder_parallel_build_equals_sequential(tmp_root: Path) -> None:
    assets = OfflineAssetManager(EdgeConfig(), paths=Paths(root=tmp_root))
    stores = {}
    for workers in (4, 1):
        hr = HybridRetriever(assets, settings=assets.config.retrieval_settings(workers=workers))
        calls: list[tuple[int, int]] = []
        rep = hr.build_index(
            "medqa-memory-demo", index_type="flat", rebuild=True, progress=lambda d, t, c=calls: c.append((d, t))
        )
        assert rep.loaded_from_cache is False and calls[-1] == (636, 636)
        pipe, _ = hr.pipeline_for("medqa-memory-demo", index_type="flat")
        assert pipe.encoder.workers == workers
        stores[workers] = pipe.store.index.reconstruct_n(0, rep.num_documents)
        hr.close()
    assert stores[4].shape == (636, config.EMBEDDING_DIM)
    assert np.array_equal(stores[4], stores[1])


# ================================================================================================ HYB-006
@pytest.mark.data
def test_HYB_006_real_default_corpus_builds_and_answers(monkeypatch) -> None:
    paths = Paths(root=REPO_ROOT)
    if not paths.medqa_split("train").is_file():
        pytest.skip("needs data/medqa_raw/train.jsonl (python scripts/download_medqa.py)")
    monkeypatch.setenv("HARNESS_LM_ROOT", str(REPO_ROOT))
    assets = OfflineAssetManager.from_config(paths=paths)
    hr = HybridRetriever(assets)
    calls: list[tuple[int, int]] = []
    rep = hr.build_index(progress=lambda d, t: calls.append((d, t)))
    assert rep.corpus == "medqa-memory" and not rep.fallback
    assert 10_000 <= rep.num_documents <= 10_400 and calls[-1] == (rep.num_documents, rep.num_documents)
    hr.close()

    hr2 = HybridRetriever(OfflineAssetManager.from_config(paths=paths))
    assert hr2.build_index().loaded_from_cache is True
    train = data.load_medqa_split("train", paths=paths, limit=1)[0]
    resp = hr2.retrieve(RetrieveRequest(query=train.question))
    assert resp.corpus == "medqa-memory" and resp.mode == "hybrid" and len(resp.passages) == 5
    assert resp.confidence.confident is True
    assert resp.passages[0].text == data.case_memory_passage(train)
    resp2 = hr2.retrieve(RetrieveRequest(query=config.IN_DOMAIN_PROBES[0]))
    assert resp2.confidence.confident is True
    hr2.close()


# ================================================================================================ HYB-007
def test_HYB_007_choose_thresholds_rule_and_tie_breaks() -> None:
    mod = _load_script()
    assert mod.SEMANTIC_GRID[0] == 0.30 and mod.SEMANTIC_GRID[-1] == 0.95 and len(mod.SEMANTIC_GRID) == 66
    assert tuple(float(v) for v in range(3, 41)) == mod.BM25_GRID
    assert mod.COVERAGE_GRID == (0.5, 0.6, 0.75, 1.0)
    off = np.array([[0.60, 2.0, 0.0], [0.50, 10.0, 0.5]])
    inn = np.array([[0.70, 0.0, 0.0], [0.65, 0.0, 0.0], [0.62, 20.0, 1.0]])
    # min_semantic must exceed 0.60 (off row 0); off row 1 is lexical-confident only with coverage <= 0.5 and
    # bm25 <= 10. All three in-domain queries stay confident up to min_semantic 0.65 when the third one passes the
    # lexical clause (coverage > 0.5, bm25 <= 20) -> largest min_semantic 0.65, then coverage 1.0, then bm25 20.
    chosen = mod.choose_thresholds(off, inn)
    assert chosen == {"min_semantic": 0.65, "min_bm25": 20.0, "min_coverage": 1.0}
    assert not mod.confident_mask(off, **chosen).any() and mod.confident_mask(inn, **chosen).all()
    # an off-domain query that is confident at every grid point -> no valid choice
    assert mod.choose_thresholds(np.array([[0.99, 50.0, 1.0]]), inn) is None
    # no queries at all -> every point qualifies with 0 in-domain hits; the tie-breaks pick the largest point
    empty = mod.choose_thresholds(np.zeros((0, 3)), np.zeros((0, 3)))
    assert empty == {"min_semantic": 0.95, "min_bm25": 40.0, "min_coverage": 1.0}


def test_HYB_007_calibration_sets_exclude_own_passages(tmp_path: Path) -> None:
    mod = _load_script()
    paths = mod.make_smoke_root(tmp_path / "root")
    train = data.load_medqa_split("train", paths=paths)
    kept, holdout = data.hash_split(train, 0.10)
    docs, queries, source = mod.calibration_set("medqa-memory", paths, 200, 42)
    assert source == "medqa_train_holdout" and queries == [ex.question for ex in holdout]
    assert docs == data.build_case_memory(kept)
    assert not {data.case_memory_passage(ex) for ex in holdout} & set(docs)
    docs, queries2, _ = mod.calibration_set("medqa-memory-demo", paths, 200, 42)
    assert queries2 == queries and tuple(docs) == load_corpus("medqa-memory-demo", paths).documents
    docs, kq, source = mod.calibration_set("med-knowledge", paths, 200, 42)
    assert source == "medmcqa_rationale_val" and kq
    info = load_corpus("med-knowledge", paths, with_examples=True)
    own = {info.documents[d] for d, src in enumerate(info.example_documents) if info.examples[src].question in kq}
    assert own and not own & set(docs) and len(docs) == len(info.documents) - len(own)


@pytest.mark.parametrize("corpus", ["medqa-memory", "medqa-memory-demo", "med-knowledge"])
def test_HYB_007_smoke_run_writes_merged_output(tmp_path: Path, monkeypatch, capsys, corpus: str) -> None:
    mod = _load_script()
    splits: list[str] = []
    real_load = data.load_medqa_split

    def spy_load(split, *a, **k):
        splits.append(split)
        return real_load(split, *a, **k)

    read_paths: list[str] = []
    real_read = data.read_jsonl

    def spy_read(path, *a, **k):
        read_paths.append(Path(path).as_posix())
        return real_read(path, *a, **k)

    monkeypatch.setattr(data, "load_medqa_split", spy_load)
    monkeypatch.setattr(data, "read_jsonl", spy_read)
    out = tmp_path / "calib.json"
    out.write_text(json.dumps({"schema": "old", "distilled/demo-other": {"keep": True}}), encoding="utf-8")
    rc = mod.main(["--smoke", "--encoder", "medqa_ft", "--corpus", corpus, "--output", str(out)])
    printed = capsys.readouterr().out
    assert rc == 0
    # never an evaluation split: no MedQA test, no MedMCQA validation; val only as the demo-memory corpus
    assert "test" not in splits
    assert not any("validation" in p for p in read_paths)
    if corpus == "medqa-memory":
        assert set(splits) == {"train"}
    elif corpus == "medqa-memory-demo":
        assert set(splits) == {"train", "val"}
    else:
        assert splits == []
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema"] == "harness-lm.results.v1" and doc["distilled/demo-other"] == {"keep": True}
    entry = doc[f"medqa_ft/{corpus}"]
    assert set(entry) == {
        "encoder",
        "corpus",
        "calibration_index_documents",
        "off_domain",
        "in_domain",
        "chosen",
        "defaults_result",
    }
    assert entry["off_domain"] == {"n": len(config.OFF_DOMAIN_CALIBRATION_QUERIES), "confident": 0}
    assert len(config.OFF_DOMAIN_CALIBRATION_QUERIES) >= 40
    assert config.OFF_DOMAIN_PROBE in config.OFF_DOMAIN_CALIBRATION_QUERIES
    ind = entry["in_domain"]
    assert ind["n"] > 0 and 0 <= ind["confident"] <= ind["n"] and ind["rate"] == ind["confident"] / ind["n"]
    assert len(ind["ci95"]) == 2 and ind["ci95"][0] <= ind["rate"] <= ind["ci95"][1]
    ch = entry["chosen"]
    assert ch["min_semantic"] in mod.SEMANTIC_GRID and ch["min_bm25"] in mod.BM25_GRID
    assert ch["min_coverage"] in mod.COVERAGE_GRID
    snippet = yaml.safe_load(printed[printed.index("retriever:") :])
    pair = snippet["retriever"]["confidence"][f"medqa_ft/{corpus}"]
    assert ConfidenceThresholds(**pair).min_semantic == ch["min_semantic"]
    assert pair["source"] == f"calibrated: {out.as_posix()}@{doc['created_utc']}"


# ================================================================================================ HYB-008
@pytest.mark.data
def test_HYB_008_committed_calibration_matches_config_and_reruns(tmp_path: Path) -> None:
    paths = Paths(root=REPO_ROOT)
    if not paths.medqa_split("train").is_file():
        pytest.skip("needs data/medqa_raw/train.jsonl (python scripts/download_medqa.py)")
    doc = json.loads(paths.confidence_calibration.read_text(encoding="utf-8"))
    assert doc["schema"] == "harness-lm.results.v1"
    cfg = EdgeConfig.model_validate(yaml.safe_load(paths.edge_config.read_text(encoding="utf-8")))
    source = f"calibrated: results/confidence_calibration.json@{doc['created_utc']}"
    mod = _load_script()
    assets = OfflineAssetManager(cfg, paths=paths)
    encoder = assets.load_encoder("medqa_ft")
    try:
        for corpus in ("medqa-memory", "medqa-memory-demo"):
            entry = doc[f"medqa_ft/{corpus}"]
            assert entry["off_domain"]["confident"] == 0 and entry["off_domain"]["n"] >= 40
            th = cfg.retriever.thresholds_for("medqa_ft", corpus)
            assert (th.min_semantic, th.min_bm25, th.min_coverage) == (
                entry["chosen"]["min_semantic"],
                entry["chosen"]["min_bm25"],
                entry["chosen"]["min_coverage"],
            )
            assert th.source == source
            rerun = mod.calibrate(encoder, "medqa_ft", corpus, paths=paths, config=cfg)
            assert rerun["chosen"] == entry["chosen"]
            assert rerun["off_domain"] == entry["off_domain"] and rerun["in_domain"] == entry["in_domain"]
    finally:
        encoder.close()


def test_HYB_002_corpus_info_is_frozen() -> None:
    info = load_custom_corpus("a\nb")
    assert isinstance(info, CorpusInfo)
    with pytest.raises(AttributeError):
        info.key = "x"  # type: ignore[misc]
