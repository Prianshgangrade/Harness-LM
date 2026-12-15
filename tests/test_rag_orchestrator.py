"""Unit and offline integration tests for rag_orchestrator (F14-F17)."""

from __future__ import annotations

import subprocess
import sys
import unittest

import pytest

from harness.offline_guard import offline_guard_context
from harness_lm.contracts import (
    LatencyBreakdown,
    RagQueryRequest,
    RagQueryResponse,
    RetrievedPassage,
    RetrieveRequest,
)
from harness_lm.edge_llm_engine import EdgeLLMEngine
from harness_lm.hybrid_retriever import HybridRetriever
from harness_lm.offline_asset_manager import OfflineAssetManager, find_project_root
from harness_lm.rag_orchestrator import RagOrchestrator, pack_context_within_budget


@pytest.mark.usefixtures("offline_guard")
class TestRagOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self.root = find_project_root()

    def test_f14_abstention_gate_skips_llm_within_budget(self) -> None:
        with offline_guard_context():
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            with (
                HybridRetriever(mgr, preload_corpora=("demo",)) as ret,
                EdgeLLMEngine(mgr, model_id="tinyllama_q4") as eng,
                RagOrchestrator(mgr, ret, eng) as orch,
            ):
                resp = orch.query(
                    RagQueryRequest(
                        query="What is the orbital eccentricity of Neptune's moon Triton?",
                        retrieval=RetrieveRequest(query="triton", corpus_id="demo", top_k=5),
                        abstain_on_low_confidence=True,
                    )
                )
                self.assertTrue(resp.abstained)
                self.assertEqual(resp.latency.llm_generation_ms, 0.0)
                self.assertEqual(resp.citations, [])
                self.assertLessEqual(resp.latency.total_ms, 50.0)

    def test_f15_token_budgeted_context_packing_drops_excess_chunks(self) -> None:
        passages = [
            RetrievedPassage(
                doc_id=i,
                rank=i + 1,
                text=" ".join([f"clinical_token_{i}"] * 120),
                score=0.9 - i * 0.1,
                semantic_score=0.8 - i * 0.1,
                bm25_score=3.0,
                retrieval_mode="hybrid",
            )
            for i in range(4)
        ]

        def fake_count(text: str) -> int:
            return len(text.split())

        prompt, citations, used = pack_context_within_budget(
            query="What is the diagnosis?",
            passages=passages,
            max_prompt_tokens=200,
            count_tokens_fn=fake_count,
        )
        self.assertLessEqual(used, 200)
        self.assertEqual(len(citations), 1)
        self.assertIn("[1]", prompt)

    def test_f16_grounded_citations_and_latency_breakdown(self) -> None:
        with offline_guard_context():
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            with (
                HybridRetriever(mgr, preload_corpora=("demo",)) as ret,
                EdgeLLMEngine(mgr, model_id="tinyllama_q4") as eng,
                RagOrchestrator(mgr, ret, eng) as orch,
            ):
                resp = orch.query(
                    RagQueryRequest(
                        query="How do ONNX models optimize edge inference?",
                        retrieval=RetrieveRequest(query="onnx", corpus_id="demo", top_k=3),
                        max_output_tokens=48,
                        abstain_on_low_confidence=True,
                    )
                )
                self.assertIsInstance(resp, RagQueryResponse)
                self.assertFalse(resp.abstained)
                self.assertGreater(len(resp.citations), 0)
                self.assertRegex(resp.answer, r"\[\d+\]")
                self.assertIsInstance(resp.latency, LatencyBreakdown)
                self.assertGreater(resp.latency.llm_generation_ms, 0.0)
                self.assertGreater(resp.latency.ttft_ms, 0.0)
                self.assertGreater(resp.latency.tokens_per_sec, 0.0)

    def test_f17_cli_rag_pipeline_runs_cleanly_offline(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "rag_pipeline.py",
                "--query",
                "How do ONNX quantization and edge inference work?",
                "--corpus",
                "demo",
                "--max-tokens",
                "48",
                "--force-cpu",
                "--json",
            ],
            check=False,
            cwd=str(self.root),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        parsed = RagQueryResponse.model_validate_json(proc.stdout)
        self.assertFalse(parsed.abstained)
        self.assertGreater(len(parsed.citations), 0)

    def test_chatml_prompt_format_packs_system_user_assistant(self) -> None:
        passage = RetrievedPassage(
            doc_id=0,
            rank=1,
            text="Case series follows treated patients over time with no control group.",
            score=0.95,
            semantic_score=0.9,
            bm25_score=10.0,
            retrieval_mode="hybrid",
        )
        prompt, citations, tok_count = pack_context_within_budget(
            query="Which design is described?",
            passages=[passage],
            max_prompt_tokens=256,
            count_tokens_fn=lambda text: len(text.split()),
            prompt_format="chatml",
        )
        self.assertIn("<|im_start|>system", prompt)
        self.assertIn("<|im_start|>user", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        self.assertEqual(len(citations), 1)
        self.assertGreater(tok_count, 0)
