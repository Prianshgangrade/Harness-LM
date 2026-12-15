"""Offline verification tests for edge-dashboard air-gap, API decoupling, AppTest UI, and launch scripts."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import tomllib
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from harness_lm.api import create_app
from harness_lm.contracts import EdgeRuntimeError, ErrorCode
from harness_lm.dashboard_client import LocalApiClient, validate_local_api_url

ROOT = Path(__file__).resolve().parent.parent


class TestDashboard:
    """Air-gapped static and interactive Streamlit AppTest suite for F21-F23."""

    def test_f21_airgap_streamlit_config_and_zero_external_urls(self, offline_guard: None) -> None:
        cfg_path = ROOT / ".streamlit" / "config.toml"
        assert cfg_path.exists()
        parsed_cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        assert parsed_cfg["server"]["fileWatcherType"] == "none"
        assert parsed_cfg["browser"]["gatherUsageStats"] is False

        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        client_src = (ROOT / "src" / "harness_lm" / "dashboard_client.py").read_text(encoding="utf-8")
        combined_lower = (app_src + "\n" + client_src).lower()
        assert "fonts.googleapis.com" not in combined_lower
        assert "fonts.gstatic.com" not in combined_lower
        assert "http://" not in app_src.replace("http://127.0.0.1:8000", "").lower()
        assert "https://" not in app_src.lower()

        with pytest.raises(EdgeRuntimeError) as exc_info:
            validate_local_api_url("https://example.com:8000")
        assert exc_info.value.error.code == ErrorCode.OFFLINE_POLICY_VIOLATION

        # Verify launch scripts exist and declare required offline locks + health poll.
        ps1 = (ROOT / "scripts" / "run_offline.ps1").read_text(encoding="utf-8")
        sh = (ROOT / "scripts" / "run_offline.sh").read_text(encoding="utf-8")
        for script_text in (ps1, sh):
            assert "HF_HUB_OFFLINE" in script_text
            assert "TRANSFORMERS_OFFLINE" in script_text
            assert "/health" in script_text
            assert "127.0.0.1" in script_text

    def test_f22_dashboard_decoupled_from_ml_runtimes_and_low_rss(self, offline_guard: None) -> None:
        forbidden = {"torch", "transformers", "sentence_transformers", "llama_cpp", "onnxruntime", "faiss"}
        for path in (ROOT / "app.py", ROOT / "src" / "harness_lm" / "dashboard_client.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            overlap = imported & forbidden
            assert not overlap, f"{path.name} directly imports forbidden runtime modules: {overlap}"

        # Subprocess import RSS + arrow/torch absence verification
        probe_code = (
            "import psutil, sys; "
            "import harness_lm.dashboard_client as dc; "
            "rss = psutil.Process().memory_info().rss / (1024*1024); "
            "bad = [m for m in ('torch','transformers','llama_cpp','onnxruntime','sentence_transformers') if m in sys.modules]; "
            "print(f'RSS={rss:.2f};BAD={bad}'); "
            "assert not bad and rss <= 450.0"
        )
        env = dict(os.environ)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Dashboard client subprocess failed:\n{proc.stdout}\n{proc.stderr}"

    def test_f23_apptest_offline_graceful_banner_and_live_medqa_streaming_flow(self, offline_guard: None) -> None:
        # 1) Graceful banner when local-api is unreachable (connection refused transport).
        def _refused_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused (simulated offline backend)")

        dead_http = httpx.Client(transport=httpx.MockTransport(_refused_handler), base_url="http://127.0.0.1:8000")
        try:
            at_down = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
            at_down.session_state["_test_httpx_client"] = dead_http
            at_down.run()
            assert not at_down.exception
            assert len(at_down.error) >= 1
            assert "unavailable" in at_down.error[0].value.lower()
        finally:
            dead_http.close()

        # 2) Full AppTest interactive workflow backed by real offline FastAPI TestClient (TinyLlama + Demo + MedQA).
        api_app = create_app(
            force_cpu=True,
            model_id="tinyllama_q4",
            preload_corpora=("demo", "medqa_val"),
        )
        with TestClient(api_app) as test_client:
            # Quick client sanity check against TestClient transport
            api_client = LocalApiClient(client_override=test_client)
            health = api_client.fetch_health()
            assert health.offline_mode is True
            assert "medqa_val:medqa_ft_int8:hnsw" in health.loaded_corpora

            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
            at.session_state["_test_httpx_client"] = test_client
            at.run()
            assert not at.exception
            assert not at.error

            # Submit Demo grounded query
            at.button(key="run_rag_query").click().run(timeout=45)
            assert not at.exception
            assert not at.error
            assert len(at.session_state["query_history"]) == 1
            assert at.session_state["last_response"].abstained is False
            assert len(at.session_state["last_response"].citations) >= 1

            # Switch corpus Demo -> medqa_val and run MedQA query
            at.selectbox(key="corpus_id").select("medqa_val").run(timeout=30)
            at.button(key="run_rag_query").click().run(timeout=45)
            assert not at.exception
            assert not at.error
            assert len(at.session_state["query_history"]) == 2
            assert at.session_state["last_response"].latency.ttft_ms >= 0.0
            assert at.session_state["last_response"].latency.tokens_per_sec >= 0.0
