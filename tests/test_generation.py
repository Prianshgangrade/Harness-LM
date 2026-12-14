"""Tests for harness_lm.prompts, harness_lm.generation and harness_lm.rerank (features GEN-001..GEN-005)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from harness_lm import generation, prompts, rerank
from harness_lm.config import GenerationSettings, Paths
from harness_lm.generation import (
    GeneratorUnavailableError,
    LlamaCppGenerator,
    parse_option_letter,
    parse_yes_no_maybe,
)
from harness_lm.prompts import (
    STOP_FREEFORM,
    STOP_MCQ,
    build_freeform_prompt,
    build_mcq_prompt,
    fit_passages_to_budget,
    format_context,
)

OPTIONS = (
    ("A", "Chloramphenicol"),
    ("B", "Gentamicin"),
    ("C", "Ciprofloxacin"),
    ("D", "Ceftriaxone"),
    ("E", "Trimethoprim"),
)
OPTIONS_DICTS = [{"key": k, "value": v} for k, v in OPTIONS]


# ------------------------------------------------------------------------------------------------ GEN-001
GEN_001_CASES = [
    # (text, options, letters, expected)
    ("The answer is D", None, "ABCDE", "D"),  # old parser returned 'E' (from "THE A")
    ("Answer: C", None, "ABCDE", "C"),  # old parser returned 'A'
    ("D. Ceftriaxone", OPTIONS, "ABCDE", "D"),
    ("(B)", None, "ABCDE", "B"),
    ("[C] because...", None, "ABCDE", "C"),
    ("B) Gentamicin", OPTIONS, "ABCDE", "B"),
    ("E: Trimethoprim", OPTIONS, "ABCDE", "E"),
    ("D", None, "ABCDE", "D"),
    ("  C  \n", None, "ABCDE", "C"),
    ("A 45-year-old man presents with fever.", None, "ABCDE", None),  # article, not an answer
    ("A 45-year-old man should get Ceftriaxone", OPTIONS, "ABCDE", "D"),  # article skipped, option text wins
    ("Based on the context, D", None, "ABCDE", None),  # old parser returned 'B'
    ("Ceftriaxone", OPTIONS, "ABCDE", "D"),  # bare option text; old parser returned 'C'
    ("ceftriaxone is the best choice of therapy", OPTIONS_DICTS, "ABCDE", "D"),  # dict options, casing
    ("Gentamicin, not Ceftriaxone", OPTIONS, "ABCDE", "B"),  # two options mentioned: earliest wins
    ("Start with Ceftriaxone; Gentamicin is second line", OPTIONS, "ABCDE", "D"),  # earliest, not first listed
    ("", OPTIONS, "ABCDE", None),
    ("   \n  ", OPTIONS, "ABCDE", None),
    ("E", None, "ABCD", None),  # letter outside the allowed set
    ("The answer is E", None, "ABCD", None),
    ("Option E is correct", None, "ABCDE", "E"),
    ("Option E is correct", None, "ABCD", None),
    ("(C) Ciprofloxacin", OPTIONS, "ABCDE", "C"),
    ("Answer: (B)", None, "ABCDE", "B"),
    ("Let me think about this case.\nThe correct choice is B.", None, "ABCDE", "B"),  # cue on second line
    ("d)", None, "ABCDE", None),  # rule 1 is for capital letters only (documented)
    ("d", None, "ABCDE", None),
    ("the answer is a beta blocker", None, "ABCDE", None),  # lowercase 'a' after a cue is an article
    ("answer = C", None, "ABCDE", "C"),
    ("Chloramphenicol-resistant strains need Ciprofloxacin", OPTIONS, "ABCDE", "A"),  # whole-word, '-' is a boundary
    ("Gentamicins are aminoglycosides", OPTIONS, "ABCDE", None),  # not a whole-word match
    ("I am not sure", OPTIONS, "ABCDE", None),
    ("Ceftriaxone", OPTIONS, "ABC", None),  # matching option key not allowed
]


@pytest.mark.parametrize(("text", "options", "letters", "expected"), GEN_001_CASES)
def test_GEN_001_parse_option_letter_table(text, options, letters, expected) -> None:
    assert parse_option_letter(text, options, letters=letters) == expected


def test_GEN_001_table_has_at_least_20_cases() -> None:
    assert len(GEN_001_CASES) >= 20


def test_GEN_001_same_start_position_is_ambiguous() -> None:
    opts = [("A", "Penicillin"), ("B", "Penicillin G"), ("C", "Vancomycin")]
    # "Penicillin" and "Penicillin G" both start at position 0 -> None
    assert parse_option_letter("Penicillin G is preferred", opts) is None
    # only one option matches -> its key
    assert parse_option_letter("Vancomycin", opts) == "C"


def test_GEN_001_rule_order_leading_letter_beats_cue_and_text() -> None:
    assert parse_option_letter("B. The answer is not C, Ceftriaxone is wrong", OPTIONS) == "B"
    assert parse_option_letter("I would pick Ceftriaxone. Final answer: B", OPTIONS) == "B"


def test_GEN_001_option_values_with_regex_characters_are_escaped() -> None:
    opts = [("A", "Vitamin B12 (cobalamin)"), ("B", "C++")]
    assert parse_option_letter("Give vitamin b12 (cobalamin) now", opts) == "A"


def test_GEN_001_default_options_none_and_default_letters() -> None:
    assert parse_option_letter("Ceftriaxone") is None
    assert parse_option_letter("E.") == "E"


# ------------------------------------------------------------------------------------------------ GEN-002
def test_GEN_002_stop_sequences() -> None:
    assert STOP_FREEFORM == ("<|endoftext|>", "\nInstruct:", "\nQuestion:", "[Document", "[END OF DOCUMENTS]")
    assert STOP_MCQ == ("<|endoftext|>", "\nInstruct:", "\nQuestion:", "\n\n")
    assert "\n\n" not in STOP_FREEFORM
    assert all(s.strip() for s in STOP_FREEFORM)


def test_GEN_002_messages_are_non_empty_and_distinct() -> None:
    assert prompts.ABSTAIN_MESSAGE.startswith("Insufficient evidence in the indexed corpus to answer this reliably")
    assert prompts.NO_ANSWER_MESSAGE.strip()
    assert prompts.NO_ANSWER_MESSAGE != prompts.ABSTAIN_MESSAGE


def test_GEN_002_format_context() -> None:
    assert format_context(["alpha", "beta"]) == "[Document 1]\nalpha\n\n[Document 2]\nbeta\n\n[END OF DOCUMENTS]"
    assert format_context([]) == "[END OF DOCUMENTS]"


def test_GEN_002_freeform_prompt_format() -> None:
    p = build_freeform_prompt("What is INT8 quantization?", ["Doc one text.", "Doc two text."])
    assert p.startswith("Instruct: ")
    assert p.endswith("\nOutput:")
    assert "Context:\n[Document 1]\nDoc one text.\n\n[Document 2]\nDoc two text.\n\n[END OF DOCUMENTS]" in p
    assert "\nQuestion: What is INT8 quantization?\nOutput:" in p
    assert p.index("[END OF DOCUMENTS]") < p.index("Question:")
    low = build_freeform_prompt("What is INT8 quantization?", ["Doc one text."], confident=False)
    assert low != build_freeform_prompt("What is INT8 quantization?", ["Doc one text."], confident=True)
    assert "do not cover" in low
    assert "[Document 1]" in low


def test_GEN_002_mcq_prompt_with_context_and_closed_book() -> None:
    q = "A 23-year-old woman has meningitis. Which drug?"
    rag = build_mcq_prompt(q, OPTIONS, passages=["Clinical case: ...\nCorrect answer: Ceftriaxone"])
    assert rag.startswith("Instruct: ")
    assert rag.endswith("\nOutput:")
    assert "Context:\n[Document 1]\n" in rag and "[END OF DOCUMENTS]" in rag
    assert (
        "Options:\nA. Chloramphenicol\nB. Gentamicin\nC. Ciprofloxacin\nD. Ceftriaxone\nE. Trimethoprim\nOutput:" in rag
    )
    assert f"Question: {q}\n" in rag

    closed = build_mcq_prompt(q, OPTIONS)
    assert "Context" not in closed
    assert "[Document" not in closed and "[END OF DOCUMENTS]" not in closed
    assert closed.startswith("Instruct: ") and closed.endswith("\nOutput:")
    assert f"Question: {q}\nOptions:\nA. Chloramphenicol" in closed
    # dict options give the same prompt as tuple options
    assert build_mcq_prompt(q, OPTIONS_DICTS) == closed
    assert build_mcq_prompt(q, OPTIONS_DICTS, ("x",)) == build_mcq_prompt(q, OPTIONS, ["x"])


def test_GEN_002_mcq_prompt_letters_follow_options() -> None:
    p = build_mcq_prompt("Q?", [("A", "x"), ("B", "y"), ("C", "z"), ("D", "w")])
    assert "(A, B, C, D)" in p
    assert "E." not in p
    with pytest.raises(ValueError):
        build_mcq_prompt("Q?", [])


# ------------------------------------------------------------------------------------------------ GEN-003
def _wc(text: str) -> int:
    return len(text.split())


def _words(n: int, tag: str) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def test_GEN_003_all_fit_keeps_everything_in_order() -> None:
    ps = [_words(10, "a"), _words(10, "b"), _words(10, "c")]
    assert fit_passages_to_budget(ps, _wc, 30) == ps


def test_GEN_003_drops_lower_ranked_and_truncates_last_on_word_boundary() -> None:
    ps = [_words(40, "a"), _words(40, "b"), _words(40, "c")]
    out = fit_passages_to_budget(ps, _wc, 100, min_passage_tokens=10)
    assert out[:2] == ps[:2]
    assert len(out) == 3
    assert out[2] == _words(20, "c")  # truncated to the 20 remaining tokens, whole words only
    assert sum(_wc(p) for p in out) == 100


def test_GEN_003_no_truncation_when_too_little_budget_remains() -> None:
    ps = [_words(40, "a"), _words(40, "b"), _words(5, "c")]
    out = fit_passages_to_budget(ps, _wc, 50, min_passage_tokens=32)
    # 10 tokens remain (< 32): passage 2 is dropped, and the short passage 3 never displaces it
    assert out == [ps[0]]


def test_GEN_003_first_passage_larger_than_budget_is_truncated() -> None:
    p = _words(500, "w")
    out = fit_passages_to_budget([p, "short"], _wc, 64, min_passage_tokens=32)
    assert out == [_words(64, "w")]
    assert p.startswith(out[0])


def test_GEN_003_never_exceeds_budget_with_a_char_tokenizer() -> None:
    def chars(text: str) -> int:  # crude ~4-chars-per-token tokenizer, not word aligned
        return (len(text) + 3) // 4

    ps = ["The quick brown fox jumps over the lazy dog. " * k for k in (3, 7, 2, 9, 1)]
    for budget in (0, 1, 10, 31, 32, 33, 50, 77, 120, 400, 10_000):
        out = fit_passages_to_budget(ps, chars, budget, min_passage_tokens=8)
        assert sum(chars(p) for p in out) <= budget
        # rank order preserved: every kept passage is a prefix of the passage with the same rank
        for i, kept in enumerate(out):
            assert ps[i].strip().startswith(kept)
            # word boundary: a truncated passage ends exactly at the end of a word
            assert kept == ps[i].strip() or ps[i].strip()[len(kept)] == " "


def test_GEN_003_edge_cases() -> None:
    assert fit_passages_to_budget([], _wc, 100) == []
    assert fit_passages_to_budget(["a b c"], _wc, 0) == []
    assert fit_passages_to_budget(["a b c"], _wc, -5) == []
    assert fit_passages_to_budget(["", "   ", "x y"], _wc, 10) == ["x y"]
    # a single word longer than the remaining budget cannot be truncated -> dropped
    assert fit_passages_to_budget(["supercalifragilistic"], lambda t: len(t), 10, min_passage_tokens=1) == []


# ------------------------------------------------------------------------------------------------ GEN-004
class _FakeLlama:
    instances: list[_FakeLlama] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.calls: list[dict] = []
        self.tokenize_calls: list[tuple] = []
        self.raise_on_complete: Exception | None = None
        _FakeLlama.instances.append(self)

    def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
        assert isinstance(text, bytes)
        self.tokenize_calls.append((text, add_bos))
        return list(range(len(text.split()) + (1 if add_bos else 0)))

    def create_completion(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        if self.raise_on_complete is not None:
            raise self.raise_on_complete
        return {"choices": [{"text": " D. Ceftriaxone\n"}]}


@pytest.fixture
def fake_llama_cpp(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    _FakeLlama.instances = []
    module = types.ModuleType("llama_cpp")
    module.Llama = _FakeLlama  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    return module


@pytest.fixture
def gguf(tmp_root: Path) -> Path:
    path = Paths().phi2_gguf
    path.write_bytes(b"GGUF fake")
    return path


def test_GEN_004_missing_gguf_raises_file_not_found(tmp_root: Path, fake_llama_cpp) -> None:
    with pytest.raises(FileNotFoundError) as info:
        LlamaCppGenerator()
    assert "python scripts/download_model.py" in str(info.value)
    assert str(Paths().phi2_gguf) in str(info.value)
    assert _FakeLlama.instances == []


def test_GEN_004_missing_llama_cpp_raises_generator_unavailable(gguf: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", None)  # makes `import llama_cpp` raise ImportError
    with pytest.raises(GeneratorUnavailableError) as info:
        LlamaCppGenerator()
    msg = str(info.value)
    assert "pip install" in msg and "llama-cpp-python" in msg
    assert "https://abetlen.github.io/llama-cpp-python/whl/cpu" in msg
    assert isinstance(info.value, RuntimeError)


def test_GEN_004_broken_native_library_raises_generator_unavailable(gguf: Path, monkeypatch) -> None:
    """llama-cpp-python raises RuntimeError/OSError when its DLL/.so cannot load; that must degrade, not crash."""

    class _BrokenFinder:
        def find_spec(self, name, path=None, target=None):
            if name == "llama_cpp":
                raise RuntimeError("Failed to load shared library 'llama.dll'")
            return None

    monkeypatch.delitem(sys.modules, "llama_cpp", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BrokenFinder(), *sys.meta_path])
    with pytest.raises(GeneratorUnavailableError) as info:
        LlamaCppGenerator()
    assert "failed to load" in str(info.value)
    assert "https://abetlen.github.io/llama-cpp-python/whl/cpu" in str(info.value)


def test_GEN_004_constructor_receives_runtime_settings_and_no_temperature(gguf: Path, fake_llama_cpp) -> None:
    settings = GenerationSettings(n_ctx=1024, n_threads=3, n_gpu_layers=0, seed=7, temperature=0.9)
    gen = LlamaCppGenerator(settings)
    (llm,) = _FakeLlama.instances
    assert llm.kwargs == {
        "model_path": str(gguf),
        "n_ctx": 1024,
        "n_threads": 3,
        "n_gpu_layers": 0,
        "seed": 7,
        "verbose": False,
    }
    assert "temperature" not in llm.kwargs
    assert gen.n_ctx == 1024
    assert isinstance(gen, generation.Generator)


def test_GEN_004_explicit_model_path_and_paths_argument(tmp_path: Path, fake_llama_cpp) -> None:
    other = tmp_path / "custom.gguf"
    other.write_bytes(b"x")
    LlamaCppGenerator(GenerationSettings(model_path=other))
    assert _FakeLlama.instances[-1].kwargs["model_path"] == str(other)

    root = tmp_path / "root"
    p = Paths(root=root)
    p.models_dir.mkdir(parents=True)
    p.phi2_gguf.write_bytes(b"x")
    LlamaCppGenerator(paths=p)
    assert _FakeLlama.instances[-1].kwargs["model_path"] == str(p.phi2_gguf)


def test_GEN_004_generate_passes_per_call_sampling(gguf: Path, fake_llama_cpp) -> None:
    gen = LlamaCppGenerator(GenerationSettings(n_ctx=512))
    llm = _FakeLlama.instances[-1]
    out = gen.generate("Instruct: hi\nOutput:", max_tokens=16, temperature=0.0, stop=STOP_MCQ)
    assert out == " D. Ceftriaxone\n"
    assert llm.calls == [
        {
            "prompt": "Instruct: hi\nOutput:",
            "max_tokens": 16,
            "temperature": 0.0,
            "stop": list(STOP_MCQ),
            "echo": False,
        }
    ]
    gen.generate("free form", max_tokens=256, temperature=0.2, stop=STOP_FREEFORM)
    assert llm.calls[-1]["temperature"] == 0.2
    assert llm.calls[-1]["max_tokens"] == 256
    assert llm.calls[-1]["stop"] == list(STOP_FREEFORM)
    assert isinstance(llm.calls[-1]["stop"], list)


def test_GEN_004_count_tokens_uses_model_tokenizer_without_bos(gguf: Path, fake_llama_cpp) -> None:
    gen = LlamaCppGenerator()
    llm = _FakeLlama.instances[-1]
    assert gen.count_tokens("one two three") == 3
    assert llm.tokenize_calls[-1] == (b"one two three", False)
    assert gen.count_tokens("") == 0
    assert gen.count_tokens("héllo wörld") == 2


def test_GEN_004_context_overflow_is_a_clear_value_error(gguf: Path, fake_llama_cpp) -> None:
    gen = LlamaCppGenerator(GenerationSettings(n_ctx=256))
    llm = _FakeLlama.instances[-1]
    with pytest.raises(ValueError, match="n_ctx=256"):
        gen.generate("word " * 250, max_tokens=16, temperature=0.0, stop=STOP_MCQ)
    assert llm.calls == []  # rejected before calling llama.cpp

    llm.raise_on_complete = ValueError("Requested tokens (300) exceed context window of 256")
    with pytest.raises(ValueError, match="context window") as info:
        gen.generate("short prompt", max_tokens=16, temperature=0.0, stop=STOP_MCQ)
    assert "n_ctx=256" in str(info.value)

    llm.raise_on_complete = ValueError("something else")
    with pytest.raises(ValueError, match="something else"):
        gen.generate("short prompt", max_tokens=16, temperature=0.0, stop=STOP_MCQ)


def test_GEN_004_invalid_generate_arguments(gguf: Path, fake_llama_cpp) -> None:
    gen = LlamaCppGenerator()
    with pytest.raises(ValueError):
        gen.generate("x", max_tokens=0, temperature=0.0, stop=())
    with pytest.raises(ValueError):
        gen.generate("x", max_tokens=4, temperature=-1.0, stop=())


def test_GEN_004_model_load_failure_is_generator_unavailable(gguf: Path, monkeypatch) -> None:
    module = types.ModuleType("llama_cpp")

    def _boom(**kwargs):
        raise ValueError("Failed to load model from file")

    module.Llama = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    with pytest.raises(GeneratorUnavailableError, match="Failed to load model"):
        LlamaCppGenerator()


def test_GEN_004_module_imports_light() -> None:
    import importlib

    for name in ("harness_lm.prompts", "harness_lm.generation", "harness_lm.rerank"):
        src = Path(importlib.import_module(name).__file__).read_text(encoding="utf-8")
        for heavy in ("llama_cpp", "sentence_transformers", "torch"):
            assert f"\nimport {heavy}" not in src and f"\nfrom {heavy}" not in src


# reranker (lazy optional backend, same pattern as the generator)
class _FakeCrossEncoder:
    instances: list[_FakeCrossEncoder] = []

    def __init__(self, model_name_or_path, device=None, **kwargs) -> None:
        self.model = model_name_or_path
        self.device = device
        self.predict_calls: list = []
        _FakeCrossEncoder.instances.append(self)

    def predict(self, pairs, **kwargs):
        import numpy as np

        self.predict_calls.append((list(pairs), kwargs))
        return np.array([float(len(p)) for _, p in pairs], dtype=np.float32)


@pytest.fixture
def fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    _FakeCrossEncoder.instances = []
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = _FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return module


def test_GEN_004_reranker_model_resolution(tmp_root: Path, fake_sentence_transformers) -> None:
    from harness_lm.config import RERANKER_MODEL

    r = rerank.CrossEncoderReranker()
    assert r.model_name == RERANKER_MODEL  # no local copy -> HF id
    assert _FakeCrossEncoder.instances[-1].device == "cpu"

    local = Paths().reranker_local_dir
    local.mkdir(parents=True)
    r = rerank.CrossEncoderReranker()
    assert r.model_name == RERANKER_MODEL  # empty / partial local folder is ignored
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (local / name).write_bytes(b"{}")
    r = rerank.CrossEncoderReranker()
    assert r.model_name == str(local)  # complete local copy wins

    r = rerank.CrossEncoderReranker(model=Path("some/explicit"), device="cuda")
    assert r.model_name == str(Path("some/explicit"))
    assert _FakeCrossEncoder.instances[-1].device == "cuda"


def test_GEN_004_reranker_score_returns_python_floats(tmp_root: Path, fake_sentence_transformers) -> None:
    r = rerank.CrossEncoderReranker()
    scores = r.score("q", ["ab", "abcd", "a"])
    assert scores == [2.0, 4.0, 1.0]
    assert all(type(s) is float for s in scores)
    assert _FakeCrossEncoder.instances[-1].predict_calls[-1][0] == [("q", "ab"), ("q", "abcd"), ("q", "a")]
    assert r.score("q", []) == []
    assert isinstance(r, rerank.Reranker)


def test_GEN_004_reranker_missing_dependency(tmp_root: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="rerank"):
        rerank.CrossEncoderReranker()


def test_GEN_004_rerank_helper_copies_sorts_stably_and_truncates() -> None:
    results = [{"index": i, "text": f"t{i}"} for i in range(5)]
    out = rerank.rerank(results, [0.1, 0.9, 0.5, 0.9, -1.0], keep=3)
    assert [r["index"] for r in out] == [1, 3, 2]  # tie 0.9: original order kept
    assert [r["rerank_score"] for r in out] == [0.9, 0.9, 0.5]
    assert all("rerank_score" not in r for r in results)  # inputs untouched
    assert out[0] is not results[1]
    assert rerank.rerank(results, [0.0] * 5, keep=10) == [dict(r, rerank_score=0.0) for r in results]
    assert rerank.rerank([], [], keep=3) == []
    with pytest.raises(ValueError):
        rerank.rerank(results, [1.0], keep=3)


# ------------------------------------------------------------------------------------------------ GEN-005
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("yes", "yes"),
        ("Yes.", "yes"),
        ("NO", "no"),
        ("Maybe, the evidence is mixed.", "maybe"),
        ("  no, because the trial was underpowered", "no"),
        ("Answer: yes", "yes"),
        ("answer - No", "no"),
        ("The answer is maybe.", "maybe"),
        ("Final answer: YES", "yes"),
        ("Output: no", "no"),
        ("**Yes**, the results support it", "yes"),
        ('"maybe"', "maybe"),
        ("(No)", "no"),
        ("Yes, but maybe not always", "yes"),
        ("", None),
        ("   ", None),
        ("Nothing conclusive", None),  # 'no' must be a whole word
        ("Not sure", None),
        ("Yesterday it rained", None),
        ("The study shows no difference", None),  # unrelated text that merely contains 'no'
        ("I cannot tell", None),
        ("Possibly", None),
    ],
)
def test_GEN_005_parse_yes_no_maybe(text: str, expected: str | None) -> None:
    assert parse_yes_no_maybe(text) == expected
