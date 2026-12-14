"""Tests for the dashboard: harness_lm.ui helpers (APP-001, APP-002) and app.py (APP-003+)."""

from __future__ import annotations

import re

import pytest

from harness_lm import ui

XSS_PAYLOADS = [
    "<script>alert(1)</script>",
    '<img src=x onerror="alert(1)">',
    "<5 mg",
    "HbA1c <7%",
    "$x$",
    "**bold**",
]

# Raw fragments that must never survive into any helper output.
FORBIDDEN = ["<script", "<img", "<5", "<7", "$", "*", 'onerror="']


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
    # Only the answer block converts newlines; other blocks keep them as text.
    assert "<br>" not in ui.passages_block_html(["x\ny"])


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


# --------------------------------------------------------------------------------------------- APP-003..005
# Streamlit AppTest runs app.py in-process against a temporary HARNESS_LM_ROOT holding copies of the committed
# encoder files (and val.jsonl) but no Phi-2 GGUF, so nothing is written into the repository.

APP_TIMEOUT = 120


@pytest.fixture
def app_root(tmp_root, repo_root):
    import shutil

    from harness_lm.config import Paths

    src, dst = Paths(root=repo_root), Paths(root=tmp_root)
    dst.medqa_hf.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src.medqa_onnx_int8, dst.medqa_onnx_int8)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(src.medqa_hf / name, dst.medqa_hf / name)
    shutil.copy2(src.medqa_split("val"), dst.medqa_split("val"))
    assert not dst.phi2_gguf.exists()
    return tmp_root


def _app(repo_root):
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(repo_root / "app.py"), default_timeout=APP_TIMEOUT)


def _markdown_bodies(at) -> list[str]:
    return [m.value for m in at.markdown]


def _result_cards(at) -> list[str]:
    return [body for body in _markdown_bodies(at) if 'class="result-item"' in body]


def _all_text(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


def test_APP_003_runs_without_phi2_shows_results_and_notice(app_root, repo_root) -> None:
    at = _app(repo_root).run()
    assert not at.exception, [e.value for e in at.exception]
    cards = _result_cards(at)
    assert cards, "student retrieval results were not rendered"
    assert "Rank 1 " in cards[0]
    assert "quantiz" in cards[0].lower()  # default demo query is about INT8 quantization
    assert "Generation unavailable" in _all_text(at.info)
    assert "python scripts/download_model.py" in _all_text(at.info)
    assert "not medical advice" in _all_text(at.caption)
    # The index was persisted under the temp root, with the index type in the folder name.
    assert list((app_root / "outputs" / "harness_lm").glob("faiss_index_demo_medqa-ft_hnsw/index.faiss"))

    # Submitting the form without a generator still works (retrieval-only) and the RAM metric renders in MiB.
    at.text_area[0].input("Which ingredients and cooking times do recipes use?")
    next(b for b in at.button if b.label == "Search & answer").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    cards = _result_cards(at)
    assert cards and "recipes" in cards[0].split("</div>")[0].lower()  # the submitted query was searched
    assert "Generation unavailable" in _all_text(at.info)
    ram = [m for m in at.metric if "RAM" in m.label]
    assert ram and ram[0].value.endswith("MiB")


def test_APP_003_flat_index_and_context_slider(app_root, repo_root) -> None:
    at = _app(repo_root).run()
    at.radio(key="index_type").set_value("flat").run()
    at.slider(key="context_n").set_value(5).run()
    assert not at.exception, [e.value for e in at.exception]
    cards = _result_cards(at)
    assert cards and cards[0].count('class="result-item"') == 5  # slider applies without re-ranking
    assert list((app_root / "outputs" / "harness_lm").glob("faiss_index_demo_medqa-ft_flat/index.faiss"))


def _app_source(repo_root) -> str:
    return (repo_root / "app.py").read_text(encoding="utf-8")


def test_APP_004_no_unsafe_html_urls_or_deprecated_params(repo_root) -> None:
    src = _app_source(repo_root)
    assert "unsafe_allow_html" not in src
    assert "http://" not in src and "https://" not in src
    assert "@import" not in src
    assert "use_container_width" not in src and "use_column_width" not in src
    assert "Correct Answer" not in src  # rule B4: answer-bearing format lives only in data.py
    assert "float8_" + "e8m0fnu" not in src  # the old torch monkey-patch is gone


def test_APP_004_no_top_level_heavy_imports(repo_root) -> None:
    import ast

    heavy = {"torch", "transformers", "sentence_transformers", "llama_cpp", "datasets", "onnxruntime", "psutil"}
    tree = ast.parse(_app_source(repo_root))

    def top_level_imports(body) -> set[str]:
        names: set[str] = set()
        for node in body:
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
            elif isinstance(node, (ast.Try, ast.If)):  # module-level try/if blocks still run at import time
                names |= top_level_imports(node.body)
                if isinstance(node, ast.Try):
                    for handler in node.handlers:
                        names |= top_level_imports(handler.body)
                names |= top_level_imports(getattr(node, "orelse", []))
        return names

    found = top_level_imports(tree.body)
    assert "streamlit" in found
    assert not found & heavy, found & heavy
    # harness_lm.training imports torch at top level, so the app may only import it lazily.
    assert not any(n.startswith("harness_lm.training") for n in _module_level_from_imports(tree))


def _module_level_from_imports(tree) -> list[str]:
    import ast

    out = []
    for node in tree.body:
        nodes = [node] + (node.body if isinstance(node, ast.Try) else [])
        out += [n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module]
    return out


def test_APP_005_empty_custom_corpus_warns_and_stops(app_root, repo_root) -> None:
    at = _app(repo_root).run()
    assert _result_cards(at)  # demo results before switching
    custom = next(o for o in at.selectbox(key="corpus").options if o.startswith("Custom"))
    at.selectbox(key="corpus").set_value(custom).run()
    assert not at.exception, [e.value for e in at.exception]
    at.text_area(key="custom_text").input("   \n\n  ").run()
    assert not at.exception, [e.value for e in at.exception]
    warnings = _all_text(at.warning)
    assert "No passages found" in warnings
    assert "custom corpus is empty" in warnings
    assert not _result_cards(at), "an empty custom corpus must not search the demo corpus"
    assert "Generation unavailable" not in _all_text(at.info)  # the script stopped before the live tab


def test_APP_005_custom_corpus_searches_only_pasted_text(app_root, repo_root) -> None:
    at = _app(repo_root).run()
    custom = next(o for o in at.selectbox(key="corpus").options if o.startswith("Custom"))
    at.selectbox(key="corpus").set_value(custom).run()
    at.text_area(key="custom_text").input(
        "Aspirin <5 mg irreversibly inhibits COX-1.\nAspirin <5 mg irreversibly inhibits COX-1."
    ).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "1 duplicate passage(s) were removed." in _all_text(at.warning)
    cards = _result_cards(at)
    assert cards and cards[0].count('class="result-item"') == 1
    assert "&lt;5 mg" in cards[0] and "<5 mg" not in cards[0]
    assert "INT8" not in cards[0]  # demo documents are not mixed in


def test_APP_005_medqa_option_labelled_case_memory_with_split(app_root, repo_root) -> None:
    at = _app(repo_root).run()
    options = at.selectbox(key="corpus").options
    medqa = [o for o in options if "MedQA" in o]
    assert len(medqa) == 1
    label = medqa[0]
    assert "case memory" in label and "split" in label
    assert "val" in label and "demo" in label  # only val.jsonl in the temp root -> labelled demo fallback

    at.selectbox(key="corpus").set_value(label).run()
    assert not at.exception, [e.value for e in at.exception]
    samples = at.selectbox(key="sample_question").options
    assert len(samples) > 1
    from harness_lm.config import Paths
    from harness_lm.data import hash_split, load_medqa_split

    memory, held_out = hash_split(load_medqa_split("val", Paths(root=app_root)), 0.5)
    memory_q = {ex.question for ex in memory}
    held_q = {ex.question for ex in held_out}
    for shown in samples[1:6]:
        full = next(q for q in held_q if q.startswith(shown.rstrip(".")[:150])) if shown.endswith("...") else shown
        assert full in held_q and full not in memory_q  # sample questions come only from the held-out half
