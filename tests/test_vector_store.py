"""Unit and integration tests for HARNESS-LM's offline FAISS + BM25 hybrid vector store."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from harness_lm.onnx_utils import encode_onnx_texts, resolve_default_student_paths
from harness_lm.vector_store import (
    BM25Index,
    FaissVectorStore,
    assess_retrieval_confidence,
    build_model_signature,
    l2_normalize,
)


class TestFaissHybridVectorStore(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = [
            "Vector search and dense retrieval use neural representations.",
            "ONNX models with INT8 quantization run fast on edge CPUs.",
            "Mitral stenosis is most commonly caused by rheumatic fever.",
            "Organic farming avoids synthetic pesticides.",
        ]
        self.raw_embeddings = np.array(
            [
                [3.0, 0.0, 0.0, 0.0],
                [0.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 4.0],
            ],
            dtype=np.float32,
        )

    def test_hnsw_and_flat_match_exact_cosine_similarity(self) -> None:
        rng = np.random.default_rng(7)
        docs = [f"doc_{i}" for i in range(250)]
        embs = rng.normal(size=(250, 32)).astype(np.float32) * 10.0
        query = rng.normal(size=(1, 32)).astype(np.float32) * 5.0

        norm_docs = l2_normalize(embs)
        norm_query = l2_normalize(query)
        expected_scores = (norm_query @ norm_docs.T)[0]
        expected_top = int(np.argmax(expected_scores))

        for index_type in ("flat", "hnsw"):
            with self.subTest(index_type=index_type):
                store = FaissVectorStore(index_type=index_type, hnsw_m=32, ef_search=64)
                store.build(docs, embs)
                results = store.search(query, top_k=5)
                self.assertEqual(len(results), 5)
                self.assertEqual(results[0]["index"], expected_top)
                self.assertAlmostEqual(results[0]["score"], float(expected_scores[expected_top]), places=5)
                self.assertGreaterEqual(results[0]["score"], results[1]["score"])

    def test_bm25_and_hybrid_rrf_boosts_exact_medical_terms(self) -> None:
        bm25 = BM25Index().build(self.docs)
        self.assertEqual(bm25.search("rheumatic fever mitral stenosis", top_k=2)[0][0], 2)
        # Stopword-only overlap should yield 0 lexical hits for unrelated medical query.
        self.assertEqual(bm25.search("Tell me about excess serotonin side effects", top_k=3), [])

        store = FaissVectorStore(index_type="hnsw").build(self.docs, self.raw_embeddings)
        # Semantic vector favors doc 0, while lexical BM25 favors doc 2 ("rheumatic fever");
        # RRF combines both signals cleanly and retrieves semantic_score via FAISS reconstruct.
        sem_bias_query = np.array([0.8, 0.0, 0.6, 0.0], dtype=np.float32)
        hybrid_hits = store.search(
            query_embedding=sem_bias_query,
            query_text="rheumatic fever",
            top_k=4,
            mode="hybrid",
        )
        self.assertEqual(hybrid_hits[0]["text"], self.docs[2])
        self.assertGreater(hybrid_hits[0]["bm25_score"], 0.0)
        self.assertAlmostEqual(hybrid_hits[0]["semantic_score"], 0.6, places=5)

    def test_confidence_assessment_flags_out_of_domain_queries(self) -> None:
        low_results = [
            {"text": self.docs[3], "score": 0.25, "semantic_score": 0.25, "bm25_score": 0.0}
        ]
        low_conf = assess_retrieval_confidence(low_results, min_semantic_score=0.40)
        self.assertFalse(low_conf["confident"])

        high_lex = [
            {"text": self.docs[2], "score": 0.30, "semantic_score": 0.30, "bm25_score": 2.4}
        ]
        self.assertTrue(assess_retrieval_confidence(high_lex, min_semantic_score=0.40)["confident"])

    def test_top_k_larger_than_corpus_and_edge_cases(self) -> None:
        store = FaissVectorStore(index_type="hnsw").build(self.docs, self.raw_embeddings)
        results = store.search(np.array([0.0, 0.0, 9.0, 0.0], dtype=np.float32), top_k=20)
        self.assertEqual(len(results), len(self.docs))
        self.assertEqual(results[0]["text"], self.docs[2])
        self.assertAlmostEqual(results[0]["score"], 1.0, places=5)
        self.assertEqual(store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=0), [])

        with self.assertRaises(ValueError):
            FaissVectorStore().build([], np.empty((0, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            store.search(np.array([1.0, 2.0], dtype=np.float32), top_k=1)

        zero_norm = l2_normalize(np.zeros((1, 4), dtype=np.float32))
        self.assertTrue(np.all(np.isfinite(zero_norm)))

    def test_persistence_and_cache_invalidation(self) -> None:
        encode_calls = 0

        def fake_encode(texts):
            nonlocal encode_calls
            encode_calls += 1
            return self.raw_embeddings[: len(texts)]

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "faiss_cache"

            store1, loaded1 = FaissVectorStore.load_or_build(
                documents=self.docs,
                encode_fn=fake_encode,
                index_dir=index_dir,
                index_type="hnsw",
                model_signature="model_v1",
            )
            self.assertFalse(loaded1)
            self.assertEqual(encode_calls, 1)

            store2, loaded2 = FaissVectorStore.load_or_build(
                documents=self.docs,
                encode_fn=fake_encode,
                index_dir=index_dir,
                index_type="hnsw",
                model_signature="model_v1",
            )
            self.assertTrue(loaded2)
            self.assertEqual(encode_calls, 1)
            # Persisted load must also rebuild BM25 automatically.
            bm25_reload = store2.search(query_text="rheumatic fever", mode="bm25", top_k=1)
            self.assertEqual(bm25_reload[0]["text"], self.docs[2])
            self.assertEqual(store1.corpus_hash, store2.corpus_hash)

            _, loaded3 = FaissVectorStore.load_or_build(
                documents=self.docs,
                encode_fn=fake_encode,
                index_dir=index_dir,
                index_type="hnsw",
                model_signature="model_v2",
            )
            self.assertFalse(loaded3)
            self.assertEqual(encode_calls, 2)

    def test_onnx_student_integration(self) -> None:
        default_onnx, default_hf = resolve_default_student_paths()
        variants = [
            ("distilled", Path("outputs/harness_lm/student_onnx/student_encoder_quantized.onnx"), Path("outputs/harness_lm/student_hf/tokenizer.json")),
            ("medqa_ft", Path("outputs/medqa_student_quantized.onnx"), Path("outputs/medqa_student_hf/tokenizer.json")),
        ]
        available = [(name, onnx_p, tok_p) for name, onnx_p, tok_p in variants if onnx_p.exists() and tok_p.exists()]
        if not available:
            self.skipTest("Quantized student ONNX artifacts not present.")
        self.assertTrue(Path(default_onnx).exists())
        self.assertTrue(Path(default_hf).exists())

        for name, onnx_path, tokenizer_json in available:
            with self.subTest(variant=name):
                tokenizer = Tokenizer.from_file(str(tokenizer_json))
                session = ort.InferenceSession(str(onnx_path))

                def encode(texts):
                    return encode_onnx_texts(texts, tokenizer, session, max_length=256)

                with tempfile.TemporaryDirectory() as tmpdir:
                    sig = build_model_signature(onnx_path, tokenizer_json)
                    store, loaded = FaissVectorStore.load_or_build(
                        documents=self.docs,
                        encode_fn=encode,
                        index_dir=tmpdir,
                        index_type="hnsw",
                        model_signature=sig,
                    )
                    self.assertFalse(loaded)
                    query_text = "How do ONNX quantization and edge inference work?"
                    query_emb = encode([query_text])
                    results = store.search(query_emb, query_text=query_text, mode="hybrid", top_k=2)
                    self.assertEqual(results[0]["text"], self.docs[1])

                    reloaded = FaissVectorStore.load(tmpdir)
                    reloaded_results = reloaded.search(query_emb, query_text=query_text, mode="hybrid", top_k=2)
                    self.assertEqual(reloaded_results[0]["text"], self.docs[1])
                    self.assertAlmostEqual(reloaded_results[0]["score"], results[0]["score"], places=5)


if __name__ == "__main__":
    unittest.main()
