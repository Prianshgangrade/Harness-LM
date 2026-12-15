"""Unit and offline integration tests for hybrid_retriever (F05-F09)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import pytest

from harness.offline_guard import offline_guard_context
from harness_lm.contracts import (
    EdgeRuntimeError,
    ErrorCode,
    RetrieveRequest,
    RetrieveResponse,
)
from harness_lm.hybrid_retriever import (
    DEMO_DOCUMENTS,
    HybridRetriever,
    LocalCrossEncoderReranker,
    OnnxTextEncoder,
    format_medqa_compact_passage,
    load_corpus_documents,
)
from harness_lm.offline_asset_manager import OfflineAssetManager, find_project_root


@pytest.mark.usefixtures("offline_guard")
class TestHybridRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.root = find_project_root()

    def test_f05_onnx_encoding_isolates_torch_and_supports_threads(self) -> None:
        # Subprocess proves pure ONNX encoding never pulls `torch` or `transformers` into sys.modules.
        code = "import sys, time\nfrom harness.offline_guard import offline_guard_context\nfrom harness_lm.hybrid_retriever.encoder import OnnxTextEncoder\nwith offline_guard_context():\n    enc = OnnxTextEncoder(\n        'models/retrievers/medqa_minilm_int8/model_quantized.onnx',\n        'models/retrievers/medqa_minilm_int8/tokenizer.json',\n    )\n    _ = enc.encode(['warmup query'])\n    t0 = time.perf_counter()\n    emb = enc.encode(['What causes mitral stenosis?'])\n    ms = (time.perf_counter() - t0) * 1000\n    assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n    assert emb.shape == (1, 384)\n    enc.close()\n    print(f'ONNX_MS={ms:.2f}')"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            cwd=str(self.root),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        ms = float(proc.stdout.strip().split("ONNX_MS=")[-1])
        self.assertLessEqual(ms, 25.0)

        with offline_guard_context():
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            onnx_p, tok_p = mgr.resolve_retriever_paths()
            with OnnxTextEncoder(onnx_p, tok_p, batch_size=16) as enc:
                errors: list[Exception] = []

                def worker(idx: int) -> None:
                    try:
                        out = enc.encode([f"medical vignette query number {idx}", "ONNX edge inference"])
                        assert out.shape == (2, 384)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])

    def test_f06_index_persistence_sha256_and_corruption_error(self) -> None:
        with offline_guard_context(), tempfile.TemporaryDirectory() as tmpdir:
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            idx_dir = Path(tmpdir) / "demo_cache"
            with HybridRetriever(mgr, strict_cache=True) as retriever:
                _, loaded1 = retriever.get_or_build_store(
                    corpus_id="demo",
                    variant="medqa_ft_int8",
                    index_type="hnsw",
                    documents_override=DEMO_DOCUMENTS,
                    index_dir_override=idx_dir,
                )
                self.assertFalse(loaded1)

                # Fresh instance reloads cleanly without re-encoding
                with HybridRetriever(mgr, strict_cache=True) as retriever2:
                    t0 = time.perf_counter()
                    store2, loaded2 = retriever2.get_or_build_store(
                        corpus_id="demo",
                        variant="medqa_ft_int8",
                        index_type="hnsw",
                        documents_override=DEMO_DOCUMENTS,
                        index_dir_override=idx_dir,
                    )
                    reload_ms = (time.perf_counter() - t0) * 1000.0
                    self.assertTrue(loaded2)
                    self.assertLessEqual(reload_ms, 200.0)
                    self.assertEqual(store2.index.ntotal, len(DEMO_DOCUMENTS))

                # Corrupt index.faiss -> raises deterministic INDEX_CORRUPTED
                (idx_dir / "index.faiss").write_bytes(b"corrupted-faiss-bytes")
                with (
                    HybridRetriever(mgr, strict_cache=True) as retriever3,
                    self.assertRaises(EdgeRuntimeError) as ctx_corrupt,
                ):
                    retriever3.get_or_build_store(
                        corpus_id="demo",
                        variant="medqa_ft_int8",
                        index_type="hnsw",
                        documents_override=DEMO_DOCUMENTS,
                        index_dir_override=idx_dir,
                    )
                self.assertEqual(ctx_corrupt.exception.error.code, ErrorCode.INDEX_CORRUPTED)

    def test_f07_typed_retrieve_response_modes_and_empty_query(self) -> None:
        with offline_guard_context(), tempfile.TemporaryDirectory() as tmpdir:
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            idx_dir = Path(tmpdir) / "demo_hnsw"
            with HybridRetriever(mgr, strict_cache=False) as retriever:
                # Warm build first
                _ = retriever.retrieve(
                    RetrieveRequest(query="ONNX edge quantization", corpus_id="demo", mode="hybrid"),
                    documents_override=DEMO_DOCUMENTS,
                    index_dir_override=idx_dir,
                )
                for mode in ("hybrid", "semantic", "bm25"):
                    resp = retriever.retrieve(
                        RetrieveRequest(query="ONNX edge quantization", corpus_id="demo", mode=mode, top_k=3),
                        documents_override=DEMO_DOCUMENTS,
                        index_dir_override=idx_dir,
                    )
                    self.assertIsInstance(resp, RetrieveResponse)
                    self.assertTrue(resp.index_loaded_from_cache)
                    expected_len = 2 if mode == "bm25" else 3
                    self.assertEqual(len(resp.results), expected_len)
                    self.assertIn("ONNX models", resp.results[0].text)
                    self.assertLessEqual(resp.timings.total_ms, 25.0)

                # Whitespace-only query fails cleanly with VALIDATION_ERROR
                with self.assertRaises(EdgeRuntimeError) as ctx_empty:
                    retriever.retrieve(RetrieveRequest(query="   ", corpus_id="demo"))
                self.assertEqual(ctx_empty.exception.error.code, ErrorCode.VALIDATION_ERROR)

    def test_f07_medqa_test_jsonl_int8_mrr_meets_floor(self) -> None:
        test_file = self.root / "data" / "medqa_raw" / "test.jsonl"
        if not test_file.exists():
            self.skipTest("data/medqa_raw/test.jsonl not present on disk.")

        with offline_guard_context():
            rows = [json.loads(line) for line in test_file.open("r", encoding="utf-8") if line.strip()]
            queries = [r["question"] for r in rows]
            targets = [r["answer"] for r in rows]
            passages = list(dict.fromkeys(targets))
            p2id = {p: i for i, p in enumerate(passages)}
            gold = [p2id[t] for t in targets]

            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            onnx_p, tok_p = mgr.resolve_retriever_paths("medqa_ft_int8")
            with OnnxTextEncoder(onnx_p, tok_p, batch_size=32, max_length=256) as enc:
                from harness_lm.vector_store import FaissVectorStore

                p_emb = enc.encode(passages)
                q_emb = enc.encode(queries)
                store = FaissVectorStore(index_type="flat").build(passages, p_emb)
                mrr = 0.0
                for qi, qv in enumerate(q_emb):
                    hits = store.search(qv, top_k=10, mode="semantic")
                    idxs = [h["index"] for h in hits]
                    if gold[qi] in idxs:
                        mrr += 1.0 / (idxs.index(gold[qi]) + 1)
                final_mrr = mrr / len(queries)
                self.assertGreaterEqual(final_mrr, 0.145, f"MedQA test INT8 MRR@10={final_mrr:.4f} < 0.145")

    def test_f08_local_reranker_lazy_and_offline_safe(self) -> None:
        with offline_guard_context(), tempfile.TemporaryDirectory() as tmpdir:
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            idx_dir = Path(tmpdir) / "demo_hnsw"
            with HybridRetriever(mgr, strict_cache=False) as retriever:
                _ = retriever.retrieve(
                    RetrieveRequest(query="contrastive learning", corpus_id="demo", use_reranker=False),
                    documents_override=DEMO_DOCUMENTS,
                    index_dir_override=idx_dir,
                )
                self.assertIsNone(retriever._reranker)

            # Missing reranker directory raises structured ASSET_MISSING without Hub network call
            missing_reranker = LocalCrossEncoderReranker(Path(tmpdir) / "missing_reranker")
            with self.assertRaises(EdgeRuntimeError) as ctx_miss:
                missing_reranker.score_pairs("test", ["doc"])
            self.assertEqual(ctx_miss.exception.error.code, ErrorCode.ASSET_MISSING)

            # Verify local bundled reranker if present in models/cross_encoder/
            local_ce = mgr.config.resolve_path(mgr.config.retriever.reranker.local_dir, self.root)
            if local_ce.exists():
                with LocalCrossEncoderReranker(local_ce) as rr:
                    scores = rr.score_pairs("contrastive learning", DEMO_DOCUMENTS[:2])
                    self.assertEqual(len(scores), 2)
                    self.assertTrue(rr.is_loaded)

    def test_f09_medqa_compact_corpus_formatting_reduces_token_footprint(self) -> None:
        val_file = self.root / "data" / "medqa_raw" / "val.jsonl"
        if not val_file.exists():
            self.skipTest("data/medqa_raw/val.jsonl not present on disk.")

        with offline_guard_context():
            docs = load_corpus_documents("medqa_val", self.root, compact_medqa=True)
            self.assertEqual(len(docs), 1272)
            # Rough token proxy (~words * 1.35) + character length well below old 628-token 3-doc bloat
            avg_words = sum(len(d.split()) for d in docs) / len(docs)
            self.assertLessEqual(avg_words * 1.35, 120.0)
            sample = format_medqa_compact_passage(
                {"question": "A " + " ".join(["symptom"] * 120) + ". Which drug?", "answer": "Cyproheptadine"}
            )
            self.assertIn("Cyproheptadine", sample)
            self.assertLessEqual(len(sample), 320)

    def test_med_knowledge_and_rationale_retriever_retrieve_study_design(self) -> None:
        knowledge_file = self.root / "data" / "med_knowledge_corpus.jsonl"
        if not knowledge_file.exists():
            self.skipTest("data/med_knowledge_corpus.jsonl not present on disk.")

        with offline_guard_context():
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            with HybridRetriever(mgr, preload_corpora=(), strict_cache=True) as retriever:
                resp = retriever.retrieve(
                    RetrieveRequest(
                        query=(
                            "A study is designed to evaluate the feasibility of acupuncture in children with chronic "
                            "headaches. Sixty children with chronic headaches are recruited for the study. In addition "
                            "to their usual therapy, all children are treated with acupuncture three times a week for "
                            "2 months. Which of the following best describes this study design? "
                            "(A) Case-control (B) Case series (C) Crossover (D) Cross-sectional "
                            "(E) Historical cohort (F) Randomized clinical trial"
                        ),
                        corpus_id="med_knowledge",
                        retriever_variant="med_rationale_int8",
                        mode="hybrid",
                        top_k=10,
                        use_reranker=True,
                        reranker_top_n=3,
                    )
                )
                self.assertTrue(resp.index_loaded_from_cache)
                self.assertEqual(resp.total_indexed_docs, 6511)
                top3_text = " ".join(r.text.lower() for r in resp.results[:3])
                self.assertIn("case series", top3_text)
