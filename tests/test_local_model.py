"""Hardware tier: real Phi-2 (GGUF via llama-cpp-python) end-to-end tests (features LLM-001..LLM-006).

Every test is marked ``model``. The session fixture ``phi2`` fails (never skips) with setup instructions when
``models/phi-2.Q4_K_M.gguf`` or ``llama_cpp`` is missing, so a feature can never pass vacuously.

Phi-2 is loaded once per session (``GenerationSettings(n_ctx=2048)``) for the library-level tests. The CLI and the
Streamlit app load their own generator, exactly as a user would, against a temporary repo-shaped root whose
artifacts are hard links (copies as a fallback) of the committed files, so nothing is written into the repository.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

from harness_lm import config, data
from harness_lm.config import GenerationSettings, Paths, RetrievalSettings, default_student_variant
from harness_lm.contracts import RagQueryRequest, RagQueryResponse
from harness_lm.prompts import ABSTAIN_MESSAGE, NO_ANSWER_MESSAGE, STOP_FREEFORM, build_freeform_prompt
from harness_lm.vector_store import tokenize_lexical

pytestmark = pytest.mark.model

N_CTX = 2048
SEED = 42
DEMO_QUERY = "How does INT8 quantization shrink models for edge devices?"


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="session")
def phi2(repo_root: Path):
    """The real Phi-2 generator, loaded once. Fails (not skips) with instructions when it cannot exist."""
    paths = Paths(root=repo_root)
    if not paths.phi2_gguf.is_file():
        pytest.fail(
            f"Phi-2 GGUF not found at {paths.phi2_gguf}. The `model` tier needs it: run "
            "`python scripts/download_model.py` (about 1.8 GB), then re-run these tests."
        )
    if importlib.util.find_spec("llama_cpp") is None:
        pytest.fail(
            'llama-cpp-python is not installed. Install the CPU wheel with: pip install "llama-cpp-python>=0.3" '
            "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu"
        )
    from harness_lm.generation import LlamaCppGenerator

    return LlamaCppGenerator(GenerationSettings(n_ctx=N_CTX, seed=SEED), paths=paths)


@pytest.fixture(scope="session")
def student_encoder(repo_root: Path):
    from harness_lm.onnx_utils import OnnxEncoder

    return OnnxEncoder.from_variant(default_student_variant(Paths(root=repo_root)))


@pytest.fixture(scope="session")
def val_halves(repo_root: Path):
    """(case-memory half, question half) of official val, disjoint by construction and checked."""
    val = data.load_medqa_split("val", Paths(root=repo_root))
    memory, questions = data.hash_split(val, 0.5)
    data.assert_disjoint(memory, questions, corpus_name="val memory half", eval_name="val question half")
    assert memory and questions
    return memory, questions


@pytest.fixture(scope="session")
def medqa_pipeline(phi2, student_encoder, val_halves):
    """RAGPipeline with the committed encoder over the case memory of one val half (in-memory index)."""
    from harness_lm.pipeline import RAGPipeline

    memory, _ = val_halves
    pipeline = RAGPipeline(
        student_encoder,
        RetrievalSettings(index_type="flat", mode="hybrid", top_k=3),
        generator=phi2,
        generation_settings=GenerationSettings(n_ctx=N_CTX, seed=SEED),
    )
    from_cache = pipeline.index_corpus(data.build_case_memory(memory), index_dir=None)
    assert from_cache is False
    return pipeline


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


@pytest.fixture(scope="session")
def mirror_root(repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A temporary repo-shaped root with the committed encoders, val.jsonl and the Phi-2 GGUF (hard-linked)."""
    src = Paths(root=repo_root)
    root = tmp_path_factory.mktemp("mirror_root")
    dst = Paths(root=root)
    (root / "pyproject.toml").write_text("[project]\nname='mirror'\n", encoding="utf-8")
    for sub in (dst.outputs_dir, dst.models_dir, dst.medqa_raw_dir, dst.results_dir):
        sub.mkdir(parents=True, exist_ok=True)
    files = [(src.phi2_gguf, dst.phi2_gguf), (src.medqa_split("val"), dst.medqa_split("val"))]
    if src.edge_config.is_file():
        files.append((src.edge_config, dst.edge_config))
    for s_onnx, d_onnx in (
        (src.medqa_onnx_int8, dst.medqa_onnx_int8),
        (src.distilled_onnx_int8, dst.distilled_onnx_int8),
    ):
        if s_onnx.is_file():
            files.append((s_onnx, d_onnx))
    for s_dir, d_dir in ((src.medqa_hf, dst.medqa_hf), (src.distilled_hf, dst.distilled_hf)):
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            if (s_dir / name).is_file():
                files.append((s_dir / name, d_dir / name))
    for s, d in files:
        _link_or_copy(s, d)
    assert dst.phi2_gguf.is_file() and dst.phi2_gguf.stat().st_size == src.phi2_gguf.stat().st_size
    assert default_student_variant(dst).exists()
    return root


@pytest.fixture
def at_mirror(mirror_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point HARNESS_LM_ROOT at the mirror root for code that builds `Paths()` itself (CLI, app)."""
    monkeypatch.setenv("HARNESS_LM_ROOT", str(mirror_root))
    assert Paths().root == mirror_root.resolve()
    return mirror_root


# ------------------------------------------------------------------------------------------------ LLM-001
def test_LLM_001_loads_with_settings_and_greedy_is_deterministic(phi2) -> None:
    assert phi2.n_ctx == N_CTX
    assert phi2._llm.n_ctx() == N_CTX  # the constructor really received n_ctx
    prompt = build_freeform_prompt("What does INT8 quantization store weights as?", [data.DEMO_DOCUMENTS[0]])
    assert phi2.count_tokens(prompt) > 10
    first = phi2.generate(prompt, max_tokens=24, temperature=0.0, stop=STOP_FREEFORM)
    second = phi2.generate(prompt, max_tokens=24, temperature=0.0, stop=STOP_FREEFORM)
    assert first.strip(), "greedy generation returned only whitespace"
    assert first == second, f"greedy decoding is not deterministic: {first!r} != {second!r}"


def test_LLM_001_overflowing_prompt_is_rejected_before_llama(phi2) -> None:
    long_prompt = "word " * (N_CTX + 50)
    assert phi2.count_tokens(long_prompt) > N_CTX
    with pytest.raises(ValueError, match="n_ctx"):
        phi2.generate(long_prompt, max_tokens=16, temperature=0.0, stop=STOP_FREEFORM)
    # the generator is still usable afterwards
    assert phi2.generate("Instruct: Say yes.\nOutput:", max_tokens=4, temperature=0.0, stop=STOP_FREEFORM) is not None


# ------------------------------------------------------------------------------------------------ LLM-002
def test_LLM_002_answer_mcq_parses_letters_on_val_questions(medqa_pipeline, val_halves) -> None:
    from harness_lm.evaluation import sample_examples

    memory, questions = val_halves
    sample = sample_examples(questions, 10, SEED)
    assert len(sample) == 10
    data.assert_disjoint(memory, sample)
    memory_keys = {ex.key for ex in memory}
    parsed: list[str | None] = []
    raws: list[str] = []
    for ex in sample:
        assert ex.key not in memory_keys
        passages = [r["text"] for r in medqa_pipeline.retrieve(ex.question, top_k=2)]
        assert passages and all(p.startswith("Clinical case: ") for p in passages)
        letter, raw = medqa_pipeline.answer_mcq(ex.question, ex.options, passages)
        assert letter is None or letter in {k for k, _ in ex.options}
        parsed.append(letter)
        raws.append(raw)
    n_parsed = sum(1 for p in parsed if p is not None)
    assert n_parsed >= 8, f"only {n_parsed}/10 outputs parsed to a letter; raw outputs: {raws!r}"


# ------------------------------------------------------------------------------------------------ LLM-003
def test_LLM_003_answer_with_25_long_passages_fits_context(medqa_pipeline, val_halves, phi2) -> None:
    _, questions = val_halves
    query = max(questions[:50], key=lambda ex: len(ex.question)).question  # a long clinical vignette
    ans = medqa_pipeline.answer(query, top_k=25, mode="hybrid", abstain_on_low_confidence=False)
    assert len(ans.passages) == 25
    passage_tokens = sum(phi2.count_tokens(r["text"]) for r in ans.passages)
    assert passage_tokens > N_CTX, "the 25 passages must overflow n_ctx for this test to mean anything"
    max_tokens = medqa_pipeline.generation_settings.max_tokens
    assert ans.prompt_tokens is not None
    assert ans.prompt_tokens + max_tokens <= N_CTX
    assert not ans.abstained
    assert ans.text.strip() and ans.text != NO_ANSWER_MESSAGE
    assert ans.timings_ms["generate"] > 0.0


# ------------------------------------------------------------------------------------------------ LLM-004
def test_LLM_004_cli_ask_demo_corpus_full_rag(at_mirror, capsys) -> None:
    from harness_lm.cli import main

    code = main(["ask", DEMO_QUERY, "--corpus", "demo", "--json"])
    out, err = capsys.readouterr()
    assert code == 0, err
    resp = RagQueryResponse.model_validate_json(out)
    assert resp.query == DEMO_QUERY
    assert resp.sources and resp.confidence.confident is True
    assert isinstance(resp.answer, str) and resp.answer.strip()
    assert resp.abstained is False
    assert resp.answer not in (ABSTAIN_MESSAGE, NO_ANSWER_MESSAGE)
    assert "Generation unavailable" not in err
    assert resp.telemetry.generation_ms > 0.0
    # grounded: the answer shares content words with the retrieved passages
    context_terms = set(tokenize_lexical(" ".join(s.text for s in resp.sources)))
    assert context_terms & set(tokenize_lexical(resp.answer)), resp.answer
    # the demo index was persisted under the temporary root, never under the repository
    assert list((at_mirror / "outputs" / "harness_lm").glob("faiss_index_demo_*/index.faiss"))


# ------------------------------------------------------------------------------------------------ LLM-005
def test_LLM_005_cli_eval_medqa_val_half_writes_valid_results(at_mirror, tmp_path, capsys) -> None:
    from harness_lm.cli import main
    from harness_lm.evaluation import predictions_path

    out_path = tmp_path / "medqa_eval.json"
    argv = ["eval-medqa", "--corpus-split", "val-half", "--eval-split", "val", "--limit", "10"]
    argv += ["--configs", "quick", "--output", str(out_path)]
    code = main(argv)
    _, err = capsys.readouterr()
    assert code == 0, err
    doc = json.loads(out_path.read_text(encoding="utf-8"))

    # envelope
    assert doc["schema"] == "harness-lm.results.v1"
    assert doc["created_utc"].endswith("Z")
    prov = doc["provenance"]
    for key in ("command", "git_commit", "python", "platform", "encoder", "generator", "packages"):
        assert key in prov, key
    assert prov["generator"]["n_ctx"] == N_CTX and prov["generator"]["seed"] == SEED
    assert prov["encoder"]["key"] in ("medqa_ft", "distilled")

    # payload
    val = data.load_medqa_split("val", Paths(root=at_mirror))
    memory, questions = data.hash_split(val, 0.5)
    assert doc["eval_split"] == "val" and doc["corpus_split"] == "val-half"
    assert doc["n"] == 10 and doc["limit"] == 10 and doc["seed"] == SEED
    assert doc["leakage_check"]["corpus_questions"] == len(memory)
    assert doc["leakage_check"]["eval_questions"] == 10
    assert doc["leakage_check"]["overlap"] == 0
    result_keys = {"n", "accuracy", "ci95", "parse_failures", "parse_failure_rate", "latency_ms"}
    closed = doc["closed_book"]
    assert result_keys <= set(closed) and closed["n"] == 10
    assert set(doc["configs"]) == {"hybrid_top3"}
    hybrid = doc["configs"]["hybrid_top3"]
    assert result_keys <= set(hybrid) and "gold_in_context_rate" in hybrid and hybrid["n"] == 10
    for res in (closed, hybrid):
        lo, hi = res["ci95"]
        assert 0.0 <= lo <= res["accuracy"] <= hi <= 1.0
        assert res["parse_failure_rate"] == pytest.approx(res["parse_failures"] / 10)
        assert res["latency_ms"]["n"] == 10
        assert "predictions" not in res
    paired = doc["paired_vs_closed_book"]["hybrid_top3"]
    assert {"b_only", "a_only", "p_value"} <= set(paired) and 0.0 <= paired["p_value"] <= 1.0

    # predictions live in the sibling JSONL, one row per question and config, all from the question half
    rows = data.read_jsonl(predictions_path(out_path), required_keys=("config", "key", "gold", "pred", "raw"))
    assert len(rows) == 20
    assert {r["config"] for r in rows} == {"closed_book", "hybrid_top3"}
    question_keys, memory_keys = {ex.key for ex in questions}, {ex.key for ex in memory}
    assert all(r["key"] in question_keys and r["key"] not in memory_keys for r in rows)
    for name, res in (("closed_book", closed), ("hybrid_top3", hybrid)):
        mine = [r for r in rows if r["config"] == name]
        assert sum(r["pred"] is None for r in mine) == res["parse_failures"]
        correct = sum(r["pred"] is not None and r["pred"] == r["gold"] for r in mine)
        assert res["accuracy"] == pytest.approx(correct / 10)


# ------------------------------------------------------------------------------------------------ LLM-006
def test_LLM_006_app_generates_answer_with_phi2(at_mirror, repo_root) -> None:
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(str(repo_root / "app.py"), default_timeout=900).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("LLM: phi2" in str(c.value) for c in at.caption), [c.value for c in at.caption]
    at.selectbox(key="corpus").set_value(config.CORPUS_DEMO).run()
    at.text_area(key="query").input(DEMO_QUERY)
    next(b for b in at.button if b.label == "Search & answer").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert not any("Generation unavailable" in str(i.value) for i in at.info)
    answers = [str(m.value) for m in at.markdown if 'class="answer-text"' in str(m.value)]
    assert len(answers) == 1, "the Local RAG answer column did not render an answer"
    body = answers[0].split('class="answer-text"', 1)[1].split(">", 1)[1].rsplit("</div>", 1)[0]
    assert body.strip(), answers[0]
    assert "Insufficient evidence" not in body and NO_ANSWER_MESSAGE[:20] not in body
    sources = [str(m.value) for m in at.markdown if "Sources:" in str(m.value)]
    assert sources, "expected sources listed separately from the answer"


# ------------------------------------------------------------------------------------------------ LLM-007
def test_LLM_007_edge_llm_engine_stream_parity_tokens_and_reset(repo_root: Path) -> None:
    from harness_lm.edge_llm_engine import EdgeLLMEngine

    paths = Paths(root=repo_root)
    if not paths.phi2_gguf.is_file():
        pytest.fail(f"Phi-2 GGUF missing at {paths.phi2_gguf}")
    prompt = build_freeform_prompt("What does INT8 quantization store weights as?", [data.DEMO_DOCUMENTS[0]])
    with EdgeLLMEngine(paths.phi2_gguf, model_id="phi2", template="phi2", n_ctx=N_CTX, seed=SEED) as engine:
        tok_count = engine.count_tokens(prompt)
        streamed = "".join(engine.stream(prompt, max_tokens=24, temperature=0.0, stop=STOP_FREEFORM))
        stream_stats = engine.last_stats
        generated = engine.generate(prompt, max_tokens=24, temperature=0.0, stop=STOP_FREEFORM)
        gen_stats = engine.last_stats
        assert streamed == generated and streamed.strip()
        assert stream_stats is not None and stream_stats.prompt_tokens == tok_count
        assert gen_stats is not None and gen_stats.prompt_tokens == tok_count

        sampled_1 = engine.generate(prompt, max_tokens=16, temperature=0.7, stop=STOP_FREEFORM)
        sampled_2 = engine.generate(prompt, max_tokens=16, temperature=0.7, stop=STOP_FREEFORM)
        assert sampled_1 == sampled_2


# ------------------------------------------------------------------------------------------------ LLM-008
def test_LLM_008_rag_orchestrator_from_config_phi2_default_corpus(at_mirror: Path) -> None:
    from harness_lm.rag_orchestrator import RagOrchestrator

    orc = RagOrchestrator.from_config(paths=Paths(root=at_mirror))
    try:
        assert orc.model_id == "phi2" and orc.engine is not None
        resp = orc.query(RagQueryRequest(query=config.IN_DOMAIN_PROBES[0]))
        assert not resp.abstained
        assert resp.answer.strip()
        assert resp.sources
        assert [s.index for s in resp.sources] == list(range(1, len(resp.sources) + 1))
        assert all(1 <= idx <= len(resp.sources) for idx in resp.cited_indices)
        assert resp.telemetry.ttft_ms > 0.0
        assert resp.telemetry.tokens_per_s > 0.0
        assert resp.telemetry.peak_rss_mb >= resp.telemetry.rss_mb > 0.0
    finally:
        orc.close()


# ------------------------------------------------------------------------------------------------ LLM-009
def test_LLM_009_eval_clinical_rag_with_real_phi2(
    mirror_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_clinical_rag.py"
    spec = importlib.util.spec_from_file_location("_llm_eval_clinical_rag", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    eval_root = tmp_path / "eval_clinical_phi2"
    mod.make_smoke_root(eval_root)
    src = Paths(root=mirror_root)
    dst = Paths(root=eval_root)
    _link_or_copy(src.phi2_gguf, dst.phi2_gguf)
    _link_or_copy(src.medqa_onnx_int8, dst.medqa_onnx_int8)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if (src.medqa_hf / name).is_file():
            _link_or_copy(src.medqa_hf / name, dst.medqa_hf / name)
    if src.edge_config.is_file():
        _link_or_copy(src.edge_config, dst.edge_config)

    monkeypatch.setenv("HARNESS_LM_ROOT", str(eval_root))
    out_json = tmp_path / "clinical_phi2_smoke.json"
    rc = mod.main(
        ["--limit", "10", "--configs", "phi2_closed,phi2_med_knowledge,phi2_medqa_memory", "--output", str(out_json)]
    )
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["schema"] == "harness-lm.results.v1"
    assert doc["n"] == 10
    for name in ("phi2_closed", "phi2_med_knowledge", "phi2_medqa_memory"):
        cfg_res = doc["configs"][name]
        assert "skipped" not in cfg_res, cfg_res
        assert cfg_res["n"] == 10
        if cfg_res.get("leakage_check"):
            assert cfg_res["leakage_check"]["overlap"] == 0
    assert doc["comparisons"]
    assert all("p_value_holm" in comp for comp in doc["comparisons"])
