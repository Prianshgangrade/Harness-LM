"""Tests for the dashboard: harness_lm.ui helpers (APP-001, APP-002, APP-006) and app.py on the in-process
RagOrchestrator (APP-003..APP-007, Streamlit AppTest on a temporary HARNESS_LM_ROOT)."""

from __future__ import annotations

import re

import pytest

from harness_lm import ui

XSS_PAYLOADS = [
    "<script>alert(1)</script>",
    '<img src=x onerror="alert(1)">',
    "<img src=x onerror=alert(1)>",
    "<5 mg",
    "HbA1c <7%",
    "$x$",
    "**bold**",
    "![x](http://e/x.png)",
    "`code` [link](http://e)",
]

# Raw fragments that must never survive into any helper output.
FORBIDDEN = ["<script", "<img", "<5", "<7", "$", "*", 'onerror="', "![", "](", "`", "[link]"]


def _assert_clean(out: str) -> None:
    for frag in FORBIDDEN:
        assert frag not in out, f"unescaped {frag!r} in {out!r}"


def _item(text: str, **extra) -> dict:
    base = {"index": 0, "text": text, "score": 0.5, "semantic_score": 0.25, "bm25_score": 1.5, "retrieval_mode": "x"}
    base.update(extra)
    return base


# --------------------------------------------------------------------------------------------- APP-001


@pytest.mark.parametrize("payload", XSS_PAYLOADS)
def test_APP_001_esc_neutralises_payloads(payload: str) -> None:
    out = ui.esc(payload)
    _assert_clean(out)
    assert "<" not in out and ">" not in out


def test_APP_001_esc_exact_values() -> None:
    assert ui.esc("<5 mg") == "&lt;5 mg"
    assert ui.esc("$x$") == "&#36;x&#36;"
    assert ui.esc("**bold**") == "&#42;&#42;bold&#42;&#42;"
    assert ui.esc("a_b") == "a_b"  # underscore NOT replaced
    assert ui.esc('"it\'s" & more') == "&quot;it&#x27;s&quot; &amp; more"
    assert ui.esc(3.5) == "3.5"
    assert ui.esc("line1\nline2") == "line1\nline2"  # newlines untouched by esc
    assert ui.esc("![x](u) `c` [n]") == "&#33;&#91;x&#93;(u) &#96;c&#96; &#91;n&#93;"


@pytest.mark.parametrize("payload", XSS_PAYLOADS)
def test_APP_001_result_card_escapes_text(payload: str) -> None:
    out = ui.result_card_html(1, _item(payload))
    _assert_clean(out)
    assert ui.esc(payload) in out


def test_APP_001_result_card_score_line() -> None:
    out = ui.result_card_html(2, _item("doc"))
    assert "Rank 2 | Score 0.5000 | Cosine 0.2500 | BM25 1.50" in out
    assert "Rerank" not in out
    out_rr = ui.result_card_html(1, _item("doc", rerank_score=3.14159))
    assert "BM25 1.50 | Rerank 3.142" in out_rr


@pytest.mark.parametrize("payload", XSS_PAYLOADS)
def test_APP_001_results_block_single_card_string(payload: str) -> None:
    out = ui.results_block_html([_item(payload), _item("second <b>")])
    assert isinstance(out, str)
    _assert_clean(out)
    assert "<b>" not in out
    assert out.startswith('<div class="card">') and out.endswith("</div>")
    assert out.count('<div class="card">') == 1
    assert out.count("<div") == out.count("</div>")  # balanced: the card really wraps the items
    assert out.count('class="result-item"') == 2
    assert "Rank 1 " in out and "Rank 2 " in out


def test_APP_001_results_block_empty() -> None:
    out = ui.results_block_html([])
    assert out.startswith('<div class="card">') and out.endswith("</div>")
    assert "No matching documents found." in out
    custom = ui.results_block_html([], empty_text="<i>none</i> $")
    assert "&lt;i&gt;none&lt;/i&gt; &#36;" in custom
    _assert_clean(custom)


@pytest.mark.parametrize("payload", XSS_PAYLOADS)
def test_APP_001_passages_block_escapes(payload: str) -> None:
    out = ui.passages_block_html([payload, "HbA1c <7%"])
    assert isinstance(out, str)
    _assert_clean(out)
    assert out.startswith('<div class="card">') and out.endswith("</div>")
    assert out.count('<div class="card">') == 1
    assert out.count("<div") == out.count("</div>")
    assert ui.esc(payload) in out


@pytest.mark.parametrize("payload", XSS_PAYLOADS)
def test_APP_001_answer_block_escapes_model_output(payload: str) -> None:
    out = ui.answer_block_html(f"Answer: {payload}\nsecond line")
    _assert_clean(out)
    assert out.startswith('<div class="card">') and out.endswith("</div>")
    assert out.count("<div") == out.count("</div>")
    assert "second line" in out
    assert ui.esc(payload) + "<br>second line" in out
    assert "\n" not in out


def test_APP_001_answer_block_newlines_become_br() -> None:
    out = ui.answer_block_html("a\nb\r\nc")
    assert "a<br>b<br>c" in out
    # Other blocks encode line breaks as an entity: no raw blank line can end the HTML block in Markdown.
    passages = ui.passages_block_html(["x\n\ny"])
    assert "<br>" not in passages and "\n" not in passages and "x&#10;&#10;y" in passages
    card = ui.results_block_html([_item("p\n\n**q**")])
    assert "\n" not in card and "&#42;&#42;q&#42;&#42;" in card


def test_APP_001_latency_badge_classes_and_text() -> None:
    fast = ui.latency_badge_html("Retrieval", 12.3456)
    assert fast == '<div class="latency-badge">Retrieval: 12.35 ms</div>'
    slow = ui.latency_badge_html("Teacher", 300, slow=True)
    assert 'class="latency-badge latency-badge-slow"' in slow
    assert "Teacher: 300.00 ms" in slow
    evil = ui.latency_badge_html("<script>x</script>*$", 1.0)
    _assert_clean(evil)


def test_APP_001_header_escapes() -> None:
    out = ui.header_html("<b>T</b>", "$sub*")
    _assert_clean(out)
    assert "<b>" not in out


def test_APP_001_css_is_static_and_offline() -> None:
    css = ui.APP_CSS
    assert "@import" not in css
    assert "url(" not in css and "http" not in css
    assert "system-ui" in css
    for cls in (".card", ".latency-badge", ".latency-badge-slow", ".result-item", ".score-text"):
        assert cls in css
    assert "#0E1117" in css  # dark theme


def test_APP_001_render_helpers_use_streamlit_param() -> None:
    calls: list[tuple[str, dict]] = []

    class FakeSt:
        def markdown(self, body, **kwargs):
            calls.append((body, kwargs))

    st = FakeSt()
    block = ui.results_block_html([_item("<script>alert(1)</script>")])
    ui.render_html(st, block)
    ui.render_css(st)
    assert calls[0] == (block, {"unsafe_allow_html": True})
    assert calls[1] == (ui.APP_CSS, {"unsafe_allow_html": True})
    assert len(calls) == 2  # one call per block: the card is never split across calls


def test_APP_001_ui_module_is_pure() -> None:
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(ui))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"streamlit", "torch", "numpy", "transformers"}


# --------------------------------------------------------------------------------------------- APP-002


def test_APP_002_index_name_format() -> None:
    assert ui.index_name("demo", "medqa_ft", "hnsw") == "demo_medqa-ft_hnsw"
    assert ui.index_name("abc123", "distilled", "flat") == "abc123_distilled_flat"


def test_APP_002_index_name_sensitive_to_every_part() -> None:
    base = ui.index_name("demo", "distilled", "hnsw")
    assert ui.index_name("demo", "distilled", "flat") != base  # audit: index type was missing
    assert ui.index_name("medqa-memory", "distilled", "hnsw") != base
    assert ui.index_name("demo", "medqa_ft", "hnsw") != base
    names = {ui.index_name(c, e, t) for c in ("demo", "x") for e in ("a", "b") for t in ("hnsw", "flat")}
    assert len(names) == 8


def test_APP_002_index_name_sanitised() -> None:
    name = ui.index_name("../../etc", "enc/../x", "hnsw flat")
    assert re.fullmatch(r"[A-Za-z0-9-]+_[A-Za-z0-9-]+_[A-Za-z0-9-]+", name)
    assert "/" not in name and "." not in name and " " not in name
    assert name.count("_") == 2


def test_APP_002_corpus_cache_key_stable() -> None:
    docs = ["alpha", "beta", "gamma <5 mg"]
    k1 = ui.corpus_cache_key(docs)
    assert re.fullmatch(r"[0-9a-f]{16}", k1)
    assert ui.corpus_cache_key(list(docs)) == k1
    assert ui.corpus_cache_key(tuple(docs)) == k1
    assert ui.corpus_cache_key([]) == ui.corpus_cache_key([])


def test_APP_002_corpus_cache_key_content_sensitive() -> None:
    base = ui.corpus_cache_key(["ab", "c"])
    assert ui.corpus_cache_key(["a", "bc"]) != base  # length prefix prevents boundary collisions
    assert ui.corpus_cache_key(["abc"]) != base
    assert ui.corpus_cache_key(["c", "ab"]) != base  # order matters
    assert ui.corpus_cache_key(["ab", "c "]) != base
    assert ui.corpus_cache_key(["ab", "c", ""]) != base
    assert ui.corpus_cache_key([]) != ui.corpus_cache_key([""])
    assert ui.corpus_cache_key(["ab", "C"]) != base


def test_APP_002_corpus_cache_key_stable_across_processes() -> None:
    import subprocess
    import sys

    code = "from harness_lm import ui; print(ui.corpus_cache_key(['alpha', 'beta']))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.strip() == ui.corpus_cache_key(["alpha", "beta"])


# --------------------------------------------------------------------------------------------- APP-006 (ui part)
MODEL_OUTPUT_PAYLOADS = ["![x](http://e/x.png)", "<img src=x onerror=alert(1)>", "$x$", "**b**"]


def _assert_inert(out: str) -> None:
    """None of the APP-006 payloads can render as an image, HTML element, LaTeX or emphasis."""
    for frag in ("![", "](", "<img", "$", "**", "\n"):
        assert frag not in out, f"live {frag!r} in {out!r}"


@pytest.mark.parametrize("payload", MODEL_OUTPUT_PAYLOADS)
def test_APP_006_answer_text_html_is_escaped_plain_text(payload: str) -> None:
    out = ui.answer_text_html(f"Answer [1]: {payload}\n\nsecond paragraph")
    _assert_inert(out)
    assert out.startswith('<div class="answer-text"') and out.endswith("</div>")
    assert "white-space: pre-wrap" in out
    assert out.count("<div") == out.count("</div>") == 1
    assert ui.esc(payload) in out
    assert "&#10;&#10;second paragraph" in out  # blank line kept as text, not as a Markdown paragraph break


def test_APP_006_answer_text_html_exact() -> None:
    assert ui.answer_text_html("a < b\r\nc") == (
        '<div class="answer-text" style="white-space: pre-wrap">a &lt; b&#10;c</div>'
    )


@pytest.mark.parametrize("payload", MODEL_OUTPUT_PAYLOADS)
def test_APP_006_sources_and_results_blocks_inert(payload: str) -> None:
    sources = [
        {
            "index": 1,
            "doc_id": 3,
            "text": f"corpus {payload}",
            "semantic_score": 0.5,
            "bm25_score": 2.0,
            "rerank_score": None,
            "cited": True,
        },
        {
            "index": 2,
            "doc_id": 7,
            "text": f"other\n\n{payload}",
            "semantic_score": 0.25,
            "bm25_score": 1.0,
            "rerank_score": 1.5,
            "cited": False,
        },
    ]
    out = ui.sources_block_html(sources)
    _assert_inert(out)
    assert out.startswith('<div class="card">') and out.endswith("</div>")
    assert out.count('<div class="card">') == 1 and out.count("<div") == out.count("</div>")
    assert "&#91;1&#93;" in out and "&#91;2&#93;" in out  # numbered as in the prompt
    assert out.count("cited by the model") == 1 and out.count("not cited") == 1
    assert "Rerank 1.500" in out
    _assert_inert(ui.results_block_html([_item(payload)]))
    _assert_inert(ui.warning_html(f"warning {payload}\n\nx"))


def test_APP_006_sources_block_empty_and_warning_box() -> None:
    assert "No sources." in ui.sources_block_html([])
    box = ui.warning_html("<b>x</b>")
    assert box == '<div class="warning-box">&lt;b&gt;x&lt;/b&gt;</div>'


# --------------------------------------------------------------------------------------------- APP-007 (ui part)


def test_APP_007_progress_text_format() -> None:
    assert ui.progress_text(1234, 10178) == "Indexing 1,234 / 10,178 (12%)"
    assert ui.progress_text(0, 636) == "Indexing 0 / 636 (0%)"
    assert ui.progress_text(636, 636) == "Indexing 636 / 636 (100%)"
    assert ui.progress_text(0, 0) == "Indexing 0 / 0 (100%)"
    assert ui.progress_text(999, 1000) == "Indexing 999 / 1,000 (99%)"  # rounded down: never 100% early


# --------------------------------------------------------------------------------------------- AppTest helpers
# Streamlit AppTest runs app.py in-process against the shared `tmp_root` (val.jsonl + committed INT8 encoders, no
# train.jsonl, no GGUF, no edge config), so nothing is written into the repository. The default corpus
# `medqa-memory` therefore falls back to `medqa-memory-demo` (636 val-half cases, a few seconds to index).

APP_TIMEOUT = 180
DEMO_INDEX = "faiss_index_medqa-memory-demo_medqa-ft_hnsw"


@pytest.fixture
def app_root(tmp_root):
    """`tmp_root` with clean Streamlit caches (the orchestrator cache is process-global)."""
    import streamlit as st

    from harness_lm.config import Paths

    paths = Paths(root=tmp_root)
    assert not paths.medqa_split("train").exists() and not paths.phi2_gguf.exists()
    st.cache_resource.clear()
    st.cache_data.clear()
    yield tmp_root
    st.cache_resource.clear()
    st.cache_data.clear()


def _app(repo_root):
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(repo_root / "app.py"), default_timeout=APP_TIMEOUT)


def _ok(at) -> None:
    assert not at.exception, [e.value for e in at.exception]


def _markdown_bodies(at) -> list[str]:
    return [m.value for m in at.markdown]


def _result_cards(at) -> list[str]:
    return [body for body in _markdown_bodies(at) if 'class="result-item"' in body]


def _all_text(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


def _held_out_half(root):
    from harness_lm.config import Paths
    from harness_lm.data import hash_split, load_medqa_split

    memory, held_out = hash_split(load_medqa_split("val", Paths(root=root)), 0.5)
    return {ex.question for ex in memory}, {ex.question for ex in held_out}


def _submit(at) -> None:
    next(b for b in at.button if b.label == "Search & answer").click()
    at.run()


# --------------------------------------------------------------------------------------------- APP-003


def test_APP_003_defaults_to_medqa_case_memory_with_fallback_retrieval_only(app_root, repo_root) -> None:
    at = _app(repo_root).run()
    _ok(at)
    assert at.selectbox(key="corpus").value == "medqa-memory"
    warnings = _all_text(at.warning)
    assert "MedQA train split not found" in warnings and "python scripts/download_medqa.py" in warnings
    cards = _result_cards(at)
    assert len(cards) == 1 and cards[0].count('class="result-item"') == 5  # edge-config top_k
    assert "Rank 1 " in cards[0]
    info = _all_text(at.info)
    assert "Generation unavailable" in info and "python scripts/download_model.py" in info
    assert "not medical advice" in _all_text(at.caption)
    # The default question is a held-out val question (never a case of the memory it searches).
    memory_q, held_q = _held_out_half(app_root)
    default_q = at.text_area(key="query").value
    assert default_q in held_q and default_q not in memory_q
    # The fallback index was persisted under the temp root (corpus, encoder and index type in the folder name).
    assert (app_root / "outputs" / "harness_lm" / DEMO_INDEX / "index.faiss").is_file()


def test_APP_003_submit_without_llm_stays_retrieval_only(app_root, repo_root) -> None:
    at = _app(repo_root).run()
    at.text_area(key="query").input("A 45-year-old man presents with crushing chest pain radiating to the left arm.")
    _submit(at)
    _ok(at)
    cards = _result_cards(at)
    assert cards and "Rank 1 " in cards[0]
    assert "Generation unavailable" in _all_text(at.info)
    assert any(m.label == "Mode" and m.value == "retrieval_only" for m in at.metric)
    ram = [m for m in at.metric if "RAM" in m.label]
    assert ram and ram[0].value.endswith("MB")


# --------------------------------------------------------------------------------------------- APP-004


def _app_source(repo_root) -> str:
    return (repo_root / "app.py").read_text(encoding="utf-8")


def _imported_modules(tree, *, top_level_only: bool) -> set[str]:
    import ast

    names: set[str] = set()
    nodes = []
    if top_level_only:

        def collect(body) -> None:
            for node in body:
                nodes.append(node)
                if isinstance(node, (ast.Try, ast.If, ast.With)):  # module-level blocks still run at import time
                    collect(node.body)
                    for handler in getattr(node, "handlers", []):
                        collect(handler.body)
                    collect(getattr(node, "orelse", []))
                    collect(getattr(node, "finalbody", []))

        collect(tree.body)
    else:
        nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_APP_004_no_unsafe_html_urls_or_deprecated_params(repo_root) -> None:
    src = _app_source(repo_root)
    assert "unsafe_allow_html" not in src
    assert "http://" not in src and "https://" not in src
    assert "@import" not in src and "fonts.googleapis" not in src
    assert "use_container_width" not in src and "use_column_width" not in src
    assert "Correct Answer" not in src  # rule B4: answer-bearing format lives only in data.py
    assert "float8_" + "e8m0fnu" not in src  # the old torch monkey-patch is gone
    assert "from_pretrained" not in src and "teacher" not in src.lower()  # no live teacher tab (D21)


def test_APP_004_no_heavy_top_level_imports_no_http_client(repo_root) -> None:
    import ast

    tree = ast.parse(_app_source(repo_root))
    heavy = {
        "torch", "transformers", "sentence_transformers", "llama_cpp", "datasets", "onnxruntime", "faiss", "numpy",
        "psutil", "fastapi", "uvicorn",
    }  # fmt: skip
    top = _imported_modules(tree, top_level_only=True)
    top_roots = {n.split(".")[0] for n in top}
    assert "streamlit" in top_roots
    assert not top_roots & heavy, top_roots & heavy
    # harness_lm imports at top level are the light L0 modules only (the orchestrator is loaded on first use).
    assert not any(
        n.startswith(("harness_lm.rag_orchestrator", "harness_lm.training", "harness_lm.pipeline")) for n in top
    )
    everything = _imported_modules(tree, top_level_only=False)
    banned = ("httpx", "requests", "urllib.request", "http.client", "harness_lm." + "dashboard_client", "transformers")
    assert not [n for n in everything if n.startswith(banned)], everything
    assert ("dashboard_" + "client") not in _app_source(repo_root)


def test_APP_004_app_import_stays_light(repo_root) -> None:
    """The modules app.py imports at top level do not pull in onnxruntime / faiss / torch / llama_cpp."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from harness_lm import offline, ui\n"
        "from harness_lm.config import Paths\n"
        "from harness_lm.contracts import DISCLAIMER, RagQueryRequest, RetrieveRequest\n"
        "from harness_lm.corpora import available_corpora, corpus_label\n"
        "from harness_lm.errors import HarnessError\n"
        "from harness_lm.offline_asset_manager import load_edge_config\n"
        "print(sorted(m for m in ('onnxruntime', 'faiss', 'torch', 'transformers', 'llama_cpp', 'httpx')"
        " if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert out.stdout.strip() == "[]"


# --------------------------------------------------------------------------------------------- APP-005


def test_APP_005_medqa_option_labelled_case_memory_with_split(app_root, repo_root) -> None:
    at = _app(repo_root).run()
    _ok(at)
    box = at.selectbox(key="corpus")
    medqa = [o for o in box.options if "MedQA" in o]
    assert len(medqa) == 1  # without train.jsonl, medqa-memory IS the val-half demo memory
    label = medqa[0]
    assert "case memory" in label and "split" in label
    assert "train" in label and "val" in label and "demo" in label
    assert box.options[0] == label  # the default (first) option
    assert any(o.startswith("Demo corpus") for o in box.options) and any(o.startswith("Custom") for o in box.options)
    # Sample questions come only from the held-out half of val.
    samples = at.selectbox(key="sample_question").options
    memory_q, held_q = _held_out_half(app_root)
    assert len(samples) > 5
    for shown in samples[1:6]:
        full = next(q for q in held_q if q.startswith(shown[:150])) if shown.endswith("...") else shown
        assert full in held_q and full not in memory_q


def test_APP_005_empty_custom_corpus_warns_and_stops(app_root, repo_root, monkeypatch) -> None:
    from harness_lm.rag_orchestrator import RagOrchestrator

    registered: list[object] = []
    original = RagOrchestrator.register_custom_corpus
    monkeypatch.setattr(
        RagOrchestrator, "register_custom_corpus", lambda self, text: registered.append(text) or original(self, text)
    )
    at = _app(repo_root).run()
    assert _result_cards(at)  # case-memory results before switching
    at.selectbox(key="corpus").set_value("custom").run()
    _ok(at)
    at.text_area(key="custom_text").input("   \n\n  ").run()
    _ok(at)
    warnings = _all_text(at.warning)
    assert "No passages found" in warnings and "custom corpus is empty" in warnings
    assert not _result_cards(at), "an empty custom corpus must not search the demo (or any other) corpus"
    assert "Generation unavailable" not in _all_text(at.info)  # the script stopped before the live tab
    assert registered == []  # nothing was registered for empty text


def test_APP_005_custom_corpus_registered_as_text_and_searched_alone(app_root, repo_root, monkeypatch) -> None:
    from harness_lm.rag_orchestrator import RagOrchestrator

    registered: list[object] = []
    original = RagOrchestrator.register_custom_corpus
    monkeypatch.setattr(
        RagOrchestrator, "register_custom_corpus", lambda self, text: registered.append(text) or original(self, text)
    )
    text = "Aspirin <5 mg irreversibly inhibits COX-1.\nAspirin <5 mg irreversibly inhibits COX-1."
    at = _app(repo_root).run()
    at.selectbox(key="corpus").set_value("custom").run()
    at.text_area(key="custom_text").input(text).run()
    _ok(at)
    assert registered and all(r == text for r in registered)  # the text itself, never a path
    assert "1 duplicate passage(s) were removed." in _all_text(at.warning)
    at.text_area(key="query").input("What does aspirin inhibit?")
    _submit(at)
    _ok(at)
    cards = _result_cards(at)
    assert cards and cards[0].count('class="result-item"') == 1
    assert "&lt;5 mg" in cards[0] and "<5 mg" not in cards[0]
    assert "INT8" not in cards[0]  # demo documents are not mixed in


# --------------------------------------------------------------------------------------------- APP-006 (app part)


def test_APP_006_app_renders_model_output_inert_and_labels_uncited(app_root, repo_root, monkeypatch) -> None:
    from conftest import FakeGenerator

    from harness_lm.rag_orchestrator import RagOrchestrator

    payload = "Likely MI. ![x](http://e/x.png) <img src=x onerror=alert(1)> $x$ **b**\n\nNo markers."
    original = RagOrchestrator.from_config
    engines: list[FakeGenerator] = []

    def with_fake_engine(*args, **kwargs):
        orc = original(*args, **{**kwargs, "load_llm": False})
        engines.append(FakeGenerator(replies=[payload], n_ctx=4096))
        return RagOrchestrator(orc.assets, orc.retriever, engines[-1])

    monkeypatch.setattr(RagOrchestrator, "from_config", staticmethod(with_fake_engine))
    at = _app(repo_root).run()
    _ok(at)
    assert "Generation unavailable" not in _all_text(at.info)
    at.checkbox(key="abstain").uncheck().run()
    _submit(at)
    _ok(at)
    assert engines and engines[-1].calls and engines[-1].calls[-1]["stream"] is True  # in-process streaming
    bodies = _markdown_bodies(at)
    answers = [b for b in bodies if 'class="answer-text"' in b]
    assert len(answers) == 1
    answer = answers[0]
    _assert_inert(answer)
    assert "&#33;&#91;x&#93;(http://e/x.png)" in answer and "&lt;img src=x onerror=alert(1)&gt;" in answer
    assert "&#36;x&#36;" in answer and "&#42;&#42;b&#42;&#42;" in answer
    assert "model gave no citation" in _all_text(at.caption)
    sources = [b for b in bodies if "Sources:" in b]
    assert sources and "not cited" in sources[0] and "cited by the model" not in sources[0]
    for body in bodies:  # nothing rendered anywhere carries a live payload
        assert "<img" not in body and "![x]" not in body


def test_APP_006_app_renders_model_output_only_via_ui(repo_root) -> None:
    src = _app_source(repo_root)
    assert "ui.answer_text_html(" in src and "ui.sources_block_html(" in src
    assert "st.write(" not in src and "st.markdown(" not in src  # all HTML goes through ui.render_html
    assert "localhost" not in src and "127.0.0.1" not in src  # in-process: no API process / client
    assert "RagOrchestrator" in src


# --------------------------------------------------------------------------------------------- APP-007 (app part)


def test_APP_007_progress_and_cached_orchestrator_lifecycle(app_root, repo_root, monkeypatch) -> None:
    from harness_lm import ui as ui_mod
    from harness_lm.rag_orchestrator import RagOrchestrator

    progress: list[tuple[int, int]] = []
    real_progress_text = ui_mod.progress_text
    monkeypatch.setattr(ui_mod, "progress_text", lambda d, t: progress.append((d, t)) or real_progress_text(d, t))
    factory_calls: list[tuple] = []
    original = RagOrchestrator.from_config

    def spy(*args, **kwargs):
        factory_calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(RagOrchestrator, "from_config", staticmethod(spy))
    index_dir = app_root / "outputs" / "harness_lm" / DEMO_INDEX
    assert not index_dir.exists()  # uncached: the first run encodes the 636-case demo memory

    at = _app(repo_root).run()
    _ok(at)
    assert progress, "the index build never reported progress"
    assert progress[-1][0] == progress[-1][1] > 0  # finished with (total, total)
    assert [d for d, _ in progress] == sorted(d for d, _ in progress)
    assert _result_cards(at)
    assert (index_dir / "index.faiss").is_file()
    n_progress = len(progress)

    at.run()  # rerun 2
    at.text_area(key="query").input("Which drug inhibits COX-1?")
    _submit(at)  # rerun 3 (form submit)
    _ok(at)
    assert len(factory_calls) == 1, "the orchestrator must be created once and reused across reruns"
    assert len(progress) == n_progress  # the in-memory index is reused, not rebuilt
    assert _result_cards(at)
    args, kwargs = factory_calls[0]
    assert kwargs.get("paths") is not None and str(args[0]).endswith("edge_config.yaml")

    # A config edit (new mtime) yields a fresh orchestrator (the cache key is path + mtime + model).
    cfg = app_root / "config" / "edge_config.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("{}\n", encoding="utf-8")
    at.run()
    _ok(at)
    assert len(factory_calls) == 2
    assert _result_cards(at)
