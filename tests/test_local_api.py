"""Offline tests for FastAPI local-api endpoints, lifespan cleanup, SSE streaming, and metrics."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from harness_lm.api import create_app, validate_bind_host
from harness_lm.contracts import (
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    HealthResponse,
    MetricsResponse,
    RagQueryResponse,
    RetrieveResponse,
)
from harness_lm.offline_asset_manager.config import load_edge_config
from harness_lm.rag_orchestrator import RagOrchestrator


def _parse_sse_events(lines: list[str]) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    current_event = "message"
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload = json.loads(line.split(":", 1)[1].strip())
            events.append((current_event, payload))
    return events


class TestLocalApi:
    """Air-gapped integration and contract suite for F18-F20."""

    def test_f18_loopback_validation_error_mapping_and_clean_lifespan_close(
        self,
        offline_guard: None,
    ) -> None:
        cfg, _ = load_edge_config()
        assert cfg.api.host == "127.0.0.1"
        assert cfg.api.port == 8000
        assert validate_bind_host("127.0.0.1") == "127.0.0.1"

        with pytest.raises(EdgeRuntimeError) as host_exc:
            validate_bind_host("0.0.0.0")
        assert host_exc.value.error.code == ErrorCode.VALIDATION_ERROR

        def _broken_factory() -> RagOrchestrator:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ASSET_MISSING,
                    component="offline-asset-manager",
                    message="Simulated missing offline model.",
                    recoverable=False,
                )
            )

        broken_app = create_app(orchestrator_factory=_broken_factory)
        with TestClient(broken_app) as client:
            health_resp = client.get("/health")
            assert health_resp.status_code == 503
            err = EdgeError.model_validate(health_resp.json())
            assert err.code == ErrorCode.ASSET_MISSING

            invalid_resp = client.post("/retrieve", json={"query": ""})
            assert invalid_resp.status_code == 422
            val_err = EdgeError.model_validate(invalid_resp.json())
            assert val_err.code == ErrorCode.VALIDATION_ERROR

        created_orch: list[RagOrchestrator] = []

        def _tiny_factory() -> RagOrchestrator:
            orch = RagOrchestrator.from_default_config(
                force_cpu=True,
                preload_corpora=("demo",),
                model_id="tinyllama_q4",
            )
            created_orch.append(orch)
            return orch

        live_app = create_app(orchestrator_factory=_tiny_factory)
        with TestClient(live_app) as client:
            assert client.get("/health").status_code == 200
            assert live_app.state.orchestrator is not None

        assert live_app.state.orchestrator is None
        assert len(created_orch) == 1
        assert created_orch[0].llm_engine._llm is None

    def test_f19_health_and_metrics_schemas_latency_and_counters(self, offline_guard: None) -> None:
        app = create_app(
            force_cpu=True,
            model_id="tinyllama_q4",
            preload_corpora=("demo",),
        )
        with TestClient(app) as client:
            # Warm /health latency check
            assert client.get("/health").status_code == 200
            t0 = time.perf_counter()
            health_res = client.get("/health")
            health_ms = (time.perf_counter() - t0) * 1000.0
            assert health_res.status_code == 200
            assert health_ms <= 50.0, f"/health exceeded 50ms ceiling: {health_ms:.2f} ms"

            health = HealthResponse.model_validate(health_res.json())
            assert health.status == "ok"
            assert health.offline_mode is True
            assert health.loaded_retriever == "medqa_ft_int8"
            assert health.retriever_size_mb > 10.0
            assert health.loaded_llm == "tinyllama_q4"
            assert health.llm_quantization == "Q4_K_M"
            assert health.n_ctx == 1024
            assert any(k.startswith("demo:") and v >= 1 for k, v in health.loaded_corpora.items())
            assert health.process_rss_mb <= 4096.0
            assert health.cold_start_ms["total_ms"] > 0.0

            # 1) Grounded query, 2) Out-of-domain abstaining query, 3) Error request
            ok_q = client.post(
                "/query",
                json={
                    "query": "Why use INT8 ONNX Runtime quantization on edge laptops?",
                    "retrieval": {"query": "placeholder", "corpus_id": "demo", "top_k": 3, "mode": "hybrid"},
                    "max_output_tokens": 32,
                    "abstain_on_low_confidence": True,
                    "stream": False,
                },
            )
            assert ok_q.status_code == 200
            assert RagQueryResponse.model_validate(ok_q.json()).abstained is False

            ood_q = client.post(
                "/query",
                json={
                    "query": "What is the orbital eccentricity of Neptune's moon Triton in radians?",
                    "retrieval": {"query": "placeholder", "corpus_id": "demo", "top_k": 3, "mode": "hybrid"},
                    "max_output_tokens": 32,
                    "abstain_on_low_confidence": True,
                    "stream": False,
                },
            )
            assert ood_q.status_code == 200
            assert RagQueryResponse.model_validate(ood_q.json()).abstained is True

            bad_ret = client.post(
                "/retrieve",
                json={"query": "edge quantization", "corpus_id": "nonexistent_corpus", "top_k": 3},
            )
            assert bad_ret.status_code == 422

            metrics_res = client.get("/metrics")
            assert metrics_res.status_code == 200
            metrics = MetricsResponse.model_validate(metrics_res.json())
            assert metrics.requests_total == 2
            assert metrics.abstentions_total == 1
            assert metrics.errors_total >= 1
            assert metrics.warm_latency_p50_ms >= 0.0
            assert metrics.warm_latency_p95_ms >= metrics.warm_latency_p50_ms
            assert metrics.cold_start_total_ms > 0.0
            assert 0.0 < metrics.process_rss_mb <= 4096.0

    def test_f20_retrieve_and_query_json_plus_sse_streaming(self, offline_guard: None) -> None:
        app = create_app(
            force_cpu=True,
            model_id="tinyllama_q4",
            preload_corpora=("demo",),
        )
        with TestClient(app) as client:
            ret_payload = {
                "query": "What is reciprocal rank fusion for hybrid retrieval?",
                "corpus_id": "demo",
                "mode": "hybrid",
                "top_k": 4,
            }
            # Warmup retrieve, then timed warm retrieve
            warm_pre = client.post("/retrieve", json=ret_payload)
            assert warm_pre.status_code == 200

            t0 = time.perf_counter()
            ret_res = client.post("/retrieve", json=ret_payload)
            warm_ret_ms = (time.perf_counter() - t0) * 1000.0
            assert ret_res.status_code == 200
            assert warm_ret_ms <= 35.0, f"Warm POST /retrieve exceeded 35 ms: {warm_ret_ms:.2f} ms"
            parsed_ret = RetrieveResponse.model_validate(ret_res.json())
            assert parsed_ret.index_loaded_from_cache is True
            assert len(parsed_ret.results) >= 1

            # JSON query
            json_res = client.post(
                "/query",
                json={
                    "query": "How does RRF combine dense FAISS and sparse BM25 scores?",
                    "retrieval": {"query": "placeholder", "corpus_id": "demo", "top_k": 3, "mode": "hybrid"},
                    "max_output_tokens": 40,
                    "abstain_on_low_confidence": True,
                    "stream": False,
                },
            )
            assert json_res.status_code == 200
            parsed_q = RagQueryResponse.model_validate(json_res.json())
            assert parsed_q.abstained is False
            assert len(parsed_q.citations) >= 1
            assert parsed_q.latency.total_ms >= parsed_q.latency.retrieval_ms

            # SSE streaming query
            lines: list[str] = []
            with client.stream(
                "POST",
                "/query",
                json={
                    "query": "How does INT8 ONNX Runtime quantization help edge laptops?",
                    "retrieval": {"query": "placeholder", "corpus_id": "demo", "top_k": 3, "mode": "hybrid"},
                    "max_output_tokens": 36,
                    "abstain_on_low_confidence": True,
                    "stream": True,
                },
            ) as stream_res:
                assert stream_res.status_code == 200
                assert "text/event-stream" in stream_res.headers.get("content-type", "")
                for line in stream_res.iter_lines():
                    if line:
                        lines.append(line)

            events = _parse_sse_events(lines)
            event_names = [name for name, _ in events]
            assert event_names[0] == "retrieval"
            assert "delta" in event_names
            assert event_names[-1] == "final"

            RetrieveResponse.model_validate(events[0][1])
            final_payload = RagQueryResponse.model_validate(events[-1][1])
            assert final_payload.abstained is False
            assert len(final_payload.citations) >= 1
            assert final_payload.latency.ttft_ms >= 0.0
