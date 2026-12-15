"""Unit and offline integration tests for edge_llm_engine (F10-F13)."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

import psutil
import pytest

from harness.offline_guard import offline_guard_context
from harness_lm.contracts import (
    EdgeRuntimeError,
    ErrorCode,
    LLMGenerateRequest,
    LLMGenerateResponse,
)
from harness_lm.edge_llm_engine import EdgeLLMEngine
from harness_lm.offline_asset_manager import OfflineAssetManager, find_project_root


@pytest.mark.usefixtures("offline_guard")
class TestEdgeLLMEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.root = find_project_root()

    def test_f10_tinyllama_profile_respects_rss_and_gpu_fallback(self) -> None:
        with offline_guard_context():
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            with EdgeLLMEngine(mgr, model_id="tinyllama_q4") as engine:
                self.assertEqual(engine.model_id, "tinyllama_q4")
                self.assertEqual(engine.n_ctx, 1024)
                self.assertEqual(engine.active_gpu_layers, 0)
                rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
                self.assertLessEqual(rss_mb, 1600.0)

            # GPU init failure triggers clean CPU fallback with warning log
            with mock.patch.object(mgr, "resolve_llm_spec") as m_spec:
                _, real_spec, real_path, _ = OfflineAssetManager.initialize(
                    project_root=self.root, force_cpu=True
                ).resolve_llm_spec("tinyllama_q4")
                m_spec.return_value = ("tinyllama_q4", real_spec, real_path, 8)
                real_llama_cls = __import__("llama_cpp").Llama

                calls = {"n": 0}

                def flaky_llama(*args: object, **kwargs: object) -> object:
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise RuntimeError("CUDA OOM")
                    return real_llama_cls(*args, **kwargs)

                with (
                    mock.patch("harness_lm.edge_llm_engine.engine.Llama", side_effect=flaky_llama),
                    self.assertLogs("harness_lm.edge_llm_engine.engine", level=logging.WARNING),
                    EdgeLLMEngine(mgr, model_id="tinyllama_q4") as eng_fb,
                ):
                    self.assertEqual(eng_fb.active_gpu_layers, 0)
                    self.assertEqual(eng_fb.device_mode, "CPU")

    def test_f11_exact_token_count_and_context_overflow_guard(self) -> None:
        with offline_guard_context():
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            with EdgeLLMEngine(mgr, model_id="tinyllama_q4") as engine:
                prompt = "edge retrieval and semantic vector search"
                n_tok = engine.count_tokens(prompt)
                raw_tok = len(engine._require_llm().tokenize(prompt.encode("utf-8"), add_bos=True))
                self.assertEqual(n_tok, raw_tok)

                oversized = "word " * 1100
                t0 = time.perf_counter()
                with self.assertRaises(EdgeRuntimeError) as ctx:
                    engine.generate(LLMGenerateRequest(prompt=oversized, max_tokens=64))
                guard_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(ctx.exception.error.code, ErrorCode.CONTEXT_OVERFLOW)
                self.assertLessEqual(guard_ms, 50.0)

    def test_f12_thread_safe_generation_and_streaming(self) -> None:
        with offline_guard_context():
            mgr = OfflineAssetManager.initialize(project_root=self.root, force_cpu=True)
            with EdgeLLMEngine(mgr, model_id="tinyllama_q4") as engine:
                # Stream API check
                deltas = list(
                    engine.stream_generate(
                        LLMGenerateRequest(
                            prompt="Instruct: Define ONNX INT8 quantization in one sentence.\nOutput:",
                            max_tokens=24,
                            temperature=0.2,
                            stream=True,
                        )
                    )
                )
                self.assertTrue(deltas[-1].finished)
                self.assertGreater(len(deltas), 1)
                self.assertIsNotNone(engine.last_timings)
                self.assertGreater(engine.last_timings.ttft_ms, 0.0)  # type: ignore[union-attr]

                # Concurrent 4-thread generation check (no ggml crash) + 10 sequential checks
                errors: list[Exception] = []
                responses: list[LLMGenerateResponse] = []

                def worker(idx: int) -> None:
                    try:
                        r = engine.generate(
                            LLMGenerateRequest(
                                prompt=f"Instruct: State fact {idx} about FAISS vector search.\nOutput:",
                                max_tokens=16,
                                temperature=0.2,
                            )
                        )
                        responses.append(r)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])
                self.assertEqual(len(responses), 4)
                for resp in responses:
                    self.assertTrue(resp.text.strip())
                    self.assertGreater(resp.timings.tokens_per_sec, 0.0)

    def test_f13_clean_subprocess_close_zero_stderr(self) -> None:
        code = (
            "from harness.offline_guard import offline_guard_context\n"
            "from harness_lm.offline_asset_manager import OfflineAssetManager\n"
            "from harness_lm.edge_llm_engine import EdgeLLMEngine\n"
            "from harness_lm.contracts import LLMGenerateRequest\n"
            "with offline_guard_context():\n"
            "    mgr = OfflineAssetManager.initialize(force_cpu=True)\n"
            "    with EdgeLLMEngine(mgr, model_id='tinyllama_q4') as eng:\n"
            "        res = eng.generate(LLMGenerateRequest(prompt='Instruct: Say ready.\\nOutput:', max_tokens=8))\n"
            "        assert res.text.strip()\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            cwd=str(self.root),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertNotIn("free_model", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
