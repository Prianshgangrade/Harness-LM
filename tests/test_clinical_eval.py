"""Tests for harness_lm.clinical_eval and scripts/eval_clinical_rag.py (CEV-001..004)."""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from pathlib import Path

import pytest
from conftest import FakeEncoder, FakeGenerator, FakeReranker

from harness_lm import clinical_eval as ce
from harness_lm import data
from harness_lm import evaluation as ev
from harness_lm.config import Paths
from harness_lm.corpora import CorpusInfo, load_corpus
from harness_lm.data import LeakageError, MedQAExample
from harness_lm.errors import AssetError, CorpusUnavailableError
from harness_lm.offline import socket_guard
from harness_lm.pipeline import RAGPipeline

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "eval_clinical_rag.py"
_WORDS = re.compile(r"[a-z]+")


def _load_script():
    spec = importlib.util.spec_from_file_location("_script_eval_clinical_rag", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _ex(question: str, options: list[str], gold: str) -> MedQAExample:
    opts = tuple(("ABCD"[i], v) for i, v in enumerate(options))
    return MedQAExample(question=question, answer=dict(opts)[gold], answer_idx=gold, options=opts, meta_info="X")


def _row(rid: str, ex: MedQAExample, **extra) -> dict:
    return {
        "id": rid,
        "subject": "X",
        "meta_info": "X",
        "question": ex.question,
        "answer": ex.answer,
        "answer_idx": ex.answer_idx,
        "options": ex.options_dicts(),
        **extra,
    }


# Synthetic evaluation items: generated pseudo-word stems, gold option named in a corpus passage.
_RNG = random.Random(7)
_VOCAB = sorted({"".join(_RNG.choice("bdfgklmnprstvz") + _RNG.choice("aeiou") for _ in range(3)) for _ in range(300)})


def _items(n: int, seed: int = 1) -> list[MedQAExample]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        stem = " ".join(rng.sample(_VOCAB, 9))
        opts = rng.sample(_VOCAB, 4)
        out.append(_ex(stem, opts, "ABCD"[rng.randrange(4)]))
    return out


def _context_answer(prompt: str, style: str = "letter") -> str:
    """Fake model: the option named in the context, else 'A' (closed book)."""
    options = re.findall(r"^([A-D])\. (.+)$", prompt, flags=re.MULTILINE)
    context = prompt.split("Question:")[0]
    letter = next((k for k, v in options if f" {v} " in f" {context} "), "A")
    return f"Thinking.\nFinal Answer: {letter}" if style == "rationale" else letter


def _engines() -> dict[str, FakeGenerator]:
    return {
        "phi2": FakeGenerator(_context_answer, model_id="phi2"),
        "qwen_med": FakeGenerator(
            lambda p: _context_answer(p, "rationale"),
            template="chatml",
            mcq_style="rationale",
            mcq_max_tokens=256,
            model_id="qwen_med",
        ),
    }


def _settings_for(model: str):
    from harness_lm.offline_asset_manager import EdgeConfig

    return EdgeConfig().generation_settings(model)


def _knowledge(eval_items: list[MedQAExample], corpus_examples=(), example_documents=None, extra_docs=()):
    docs = [f"{' '.join(ex.question.split()[:2])} points to {ex.answer} today" for ex in eval_items[::2]]
    docs += list(extra_docs)
    mapping = tuple(example_documents) if example_documents is not None else (None,) * len(docs)
    return CorpusInfo(
        key="med-knowledge",
        requested="med-knowledge",
        label="k",
        documents=tuple(docs),
        fallback=False,
        warning=None,
        source_split=None,
        examples=tuple(corpus_examples),
        example_documents=mapping,
    )


# ------------------------------------------------------------------------------------------------ CEV-001
def _write_validation(root: Path) -> list[MedQAExample]:
    paths = Paths(root=root)
    good = _items(12, seed=3)
    rows = [_row(f"v{i}", ex) for i, ex in enumerate(good)]
    five = MedQAExample(
        question="five option pseudo item zz", answer="e1", answer_idx="E",
        options=(("A", "a1"), ("B", "b1"), ("C", "c1"), ("D", "d1"), ("E", "e1")),
    )  # fmt: skip
    dup = _ex("duplicate option pseudo item yy", ["same", "Same ", "other", "fourth"], "C")
    rows += [
        _row("multi", _items(1, seed=99)[0], choice_type="multi"),
        _row("five", five),
        _row("dup", dup),
    ]
    data.write_jsonl(paths.medmcqa_split("validation"), rows)
    return good


def test_CEV_001_loads_validation_keeps_single_4opt(tmp_root):
    good = _write_validation(tmp_root)
    examples, population = ce.load_medmcqa_validation(Paths(root=tmp_root))
    assert population == {"validation_rows": 15, "eligible_single_4opt": 12}
    assert [ex.key for ex in examples] == [ex.key for ex in good]
    assert all("".join(k for k, _ in ex.options) == "ABCD" for ex in examples)


def test_CEV_001_missing_validation_is_an_error(tmp_root):
    with pytest.raises(CorpusUnavailableError, match="build_medical_datasets"):
        ce.load_medmcqa_validation(Paths(root=tmp_root))
    mod = _load_script()
    assert mod.main(["--configs", "phi2_closed", "--output", str(tmp_root / "o.json")]) == 1


def test_CEV_001_script_seeded_sample_offline(tmp_root):
    good = _write_validation(tmp_root)
    mod = _load_script()
    args = mod.build_parser().parse_args([])
    assert (args.limit, args.seed, args.configs) == (500, 42, "all")
    assert mod.build_parser().parse_args(["--limit", "7"]).limit == 7
    out = tmp_root / "clin.json"
    with socket_guard():  # no network: the split is read from disk; no GGUF -> the config is recorded as skipped
        rc = mod.main(["--configs", "phi2_closed", "--limit", "5", "--seed", "3", "--output", str(out)])
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["n"] == 5 and doc["limit"] == 5 and doc["seed"] == 3
    assert doc["population"] == {"validation_rows": 15, "eligible_single_4opt": 12}
    assert "phi2" in doc["configs"]["phi2_closed"]["skipped"]
    expected = ev.sample_examples(good, 5, 3)
    assert len(expected) == 5
    assert ev.sample_examples(good, 5, 3) == expected  # seeded, reproducible
    assert not (tmp_root / "results" / "clinical_rag_eval.json").exists()


def test_CEV_001_no_hand_picked_items():
    for path in [*(REPO / "scripts").glob("*.py"), *(REPO / "src").rglob("*.py")]:
        text = path.read_text(encoding="utf-8").casefold()
        assert "acupuncture" not in text, path
    for path in (SCRIPT, REPO / "src" / "harness_lm" / "clinical_eval.py"):
        text = path.read_text(encoding="utf-8")
        for banned in ("year-old", "Which of the following", "expected_letter", "datasets.load_dataset", "CASE ="):
            assert banned not in text, (path, banned)
    assert "with_examples=True" in SCRIPT.read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ CEV-002
def test_CEV_002_configs_differ_by_one_factor():
    by_name = {c["name"]: c for c in ce.CLINICAL_CONFIGS}
    assert set(by_name) == {
        "phi2_closed",
        "phi2_med_knowledge",
        "phi2_medqa_memory",
        "phi2_med_knowledge_rerank",
        "qwen_med_closed",
        "qwen_med_med_knowledge",
    }
    assert by_name["phi2_medqa_memory"]["baseline"] == "phi2_med_knowledge"
    assert by_name["phi2_medqa_memory"]["factor"] == "corpus"
    for cfg in ce.CLINICAL_CONFIGS:
        if cfg["corpus"] is not None:
            assert (cfg["encoder"], cfg["top_k"], cfg["mode"]) == ("medqa_ft", 3, "hybrid")
        if cfg["baseline"] is None:
            continue
        base = by_name[cfg["baseline"]]
        diff = {f for f in ce.COMPARED_FIELDS if cfg[f] != base[f]}
        assert diff == ce.FACTOR_FIELDS[cfg["factor"]], cfg["name"]
    assert {c["factor"] for c in ce.CLINICAL_CONFIGS} - {None} == set(ce.FACTORS)
    assert [c["name"] for c in ce.select_configs("phi2")] == [
        "phi2_closed",
        "phi2_med_knowledge",
        "phi2_medqa_memory",
        "phi2_med_knowledge_rerank",
    ]
    with pytest.raises(ValueError):
        ce.select_configs("nope")


def _snapshot(obj) -> dict:
    return {k: v for k, v in vars(obj).items() if k not in ("calls", "last_stats", "_lock")}


def test_CEV_002_comparisons_skips_and_no_mutation():
    items = _items(16)
    engines = _engines()
    pipeline = RAGPipeline(FakeEncoder())  # no reranker -> the rerank config is skipped
    before_engines = {k: _snapshot(e) for k, e in engines.items()}
    before_pipeline = dict(vars(pipeline))

    def corpus_for(key: str):
        if key == "medqa-memory":
            raise CorpusUnavailableError("medqa train split missing")
        return _knowledge(items)

    configs = [dict(c) for c in ce.CLINICAL_CONFIGS]
    out = ce.evaluate_clinical_rag(
        items,
        configs,
        engine_for=engines.get,
        pipeline_for=lambda cfg: pipeline,
        corpus_for=corpus_for,
        settings_for=_settings_for,
    )
    assert configs == [dict(c) for c in ce.CLINICAL_CONFIGS]
    res = out["configs"]
    assert list(res) == [c["name"] for c in ce.CLINICAL_CONFIGS]  # nothing silently dropped
    assert "medqa train split missing" in res["phi2_medqa_memory"]["skipped"]
    assert "reranker" in res["phi2_med_knowledge_rerank"]["skipped"]
    assert out["letters"] == "ABCD" and out["chance_accuracy"] == 0.25
    for name in ("phi2_closed", "phi2_med_knowledge", "qwen_med_closed", "qwen_med_med_knowledge"):
        assert res[name]["n"] == 16 and res[name]["letters"] == "ABCD"
    assert res["qwen_med_closed"]["template"] == "chatml" and res["qwen_med_closed"]["mcq_max_tokens"] == 256

    pairs = {(c["a"], c["b"]): c for c in out["comparisons"]}
    assert set(pairs) == {
        ("phi2_med_knowledge", "phi2_closed"),
        ("qwen_med_closed", "phi2_closed"),
        ("qwen_med_med_knowledge", "qwen_med_closed"),
    }
    model = pairs[("qwen_med_closed", "phi2_closed")]
    assert model["factor"] == "model"
    for part in ("phi2", "template phi2", "letter", "16", "qwen_med", "template chatml", "rationale", "256"):
        assert part in model["factor_detail"]
    raw = [c["mcnemar"]["p_value"] for c in out["comparisons"]]
    assert [c["p_value_holm"] for c in out["comparisons"]] == ev.holm_adjust(raw)
    for (a, b), comp in pairs.items():
        ca = [p["pred"] == p["gold"] for p in res[a]["predictions"]]
        cb = [p["pred"] == p["gold"] for p in res[b]["predictions"]]
        assert comp["mcnemar"] == ev.mcnemar_exact(ca, cb)
    assert {(c["a"], c["b"]) for c in out["comparisons_not_run"]} == {
        ("phi2_medqa_memory", "phi2_med_knowledge"),
        ("phi2_med_knowledge_rerank", "phi2_med_knowledge"),
    }
    # retrieval helped the fake model (gold named in the context) -> discordant pairs exist
    assert pairs[("phi2_med_knowledge", "phi2_closed")]["mcnemar"]["a_only"] > 0

    # engines and the shared pipeline were never mutated
    assert {k: _snapshot(e) for k, e in engines.items()} == before_engines
    assert dict(vars(pipeline)) == before_pipeline and pipeline.store is None
    assert all(call["temperature"] == 0.0 for e in engines.values() for call in e.calls)


def test_CEV_002_unavailable_model_and_reranker_config_runs():
    items = _items(6)
    phi2 = _engines()["phi2"]

    def engine_for(model: str):
        if model == "qwen_med":
            raise AssetError("Model qwen_med is not installed (llms/qwen.gguf missing).")
        return phi2

    reranking = RAGPipeline(FakeEncoder(), reranker=FakeReranker())
    out = ce.evaluate_clinical_rag(
        items,
        ce.CLINICAL_CONFIGS,
        engine_for=engine_for,
        pipeline_for=lambda cfg: reranking,
        corpus_for=lambda key: _knowledge(items),
        settings_for=_settings_for,
    )
    res = out["configs"]
    assert "not installed" in res["qwen_med_closed"]["skipped"]
    assert "qwen_med" in res["qwen_med_med_knowledge"]["skipped"]
    assert "skipped" not in res["phi2_med_knowledge_rerank"] and res["phi2_med_knowledge_rerank"]["use_reranker"]
    assert "cross-encoder rerank" in next(c for c in out["comparisons"] if c["factor"] == "rerank")["factor_detail"]
    assert {c["a"] for c in out["comparisons_not_run"]} == {"qwen_med_closed", "qwen_med_med_knowledge"}

    out_none = ce.evaluate_clinical_rag(
        items,
        ce.select_configs("qwen_med_closed"),
        engine_for=lambda m: None,
        pipeline_for=lambda cfg: None,
        corpus_for=lambda key: _knowledge(items),
        settings_for=_settings_for,
    )
    assert "qwen_med" in out_none["configs"]["qwen_med_closed"]["skipped"]


# ------------------------------------------------------------------------------------------------ CEV-003
class _SpyEncoder(FakeEncoder):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] = []

    def encode(self, texts, *, progress=None):
        self.seen.extend(texts)
        return self._encode(texts)


def _run_guarded(items, corpus: CorpusInfo, encoder=None):
    encoder = encoder or _SpyEncoder()
    engines = _engines()
    out = ce.evaluate_clinical_rag(
        items,
        ce.select_configs("phi2_closed,phi2_med_knowledge"),
        engine_for=engines.get,
        pipeline_for=lambda cfg: RAGPipeline(encoder),
        corpus_for=lambda key: corpus,
        settings_for=_settings_for,
    )
    return out, encoder, engines


def test_CEV_003_exact_overlap_raises():
    items = _items(5)
    corpus = _knowledge(items, corpus_examples=[items[2]], example_documents=[0, None, None])
    with pytest.raises(LeakageError):
        _run_guarded(items, corpus)


def test_CEV_003_rule_q_and_p_remove_passages():
    items = _items(6)
    long_eval = items[1]  # 9 pseudo-words: "long" stem
    # source question equal to an eval question up to punctuation (different question_key, rule Q q2)
    same_q = _ex(long_eval.question.replace(" ", ", ", 1) + "?", [o for _, o in long_eval.options], "B")
    assert same_q.key != long_eval.key
    short_eval = _ex("bami kodu feru lisa tano", ["opt one", "opt two", "opt three", "opt four"], "A")
    variant = _ex("bami kodu feru lisa pemo", ["opt one", "opt two", "other x", "other y"], "B")  # q3
    eval_items = [*items, short_eval]
    leak_q = "Explanation mentioning nothing of its question but zeta marker."
    leak_v = "Variant explanation about unrelated pseudo words only."
    leak_p = f"Note: {long_eval.question} indeed."  # rule P p1 (8-gram containment)
    base = _knowledge(eval_items)
    docs = (*base.documents, leak_q, leak_v, leak_p)
    corpus = CorpusInfo(
        key="med-knowledge",
        requested="med-knowledge",
        label="k",
        documents=docs,
        fallback=False,
        warning=None,
        source_split=None,
        examples=(same_q, variant),
        example_documents=(*(None,) * len(base.documents), 0, 1, None),
    )
    out, encoder, engines = _run_guarded(eval_items, corpus)
    check = out["configs"]["phi2_med_knowledge"]["leakage_check"]
    assert check["overlap"] == 0 and check["question_level"] is True
    assert check["near_dup_questions_removed"] == 2
    assert check["near_duplicates_removed"] == 1
    assert check["corpus_documents"] == len(docs) and check["eval_questions"] == len(eval_items)
    for leaked in (leak_q, leak_v, leak_p):
        assert leaked not in encoder.seen
        assert all(leaked not in call["prompt"] for call in engines["phi2"].calls)
    assert out["n"] == len(eval_items)  # the eval set is never altered


def test_CEV_003_registry_corpus_with_examples(tmp_root):
    """corpus_for = corpora.load_corpus(key, with_examples=True): train rows are joined by id for rule Q."""
    paths = Paths(root=tmp_root)
    items = _items(6)
    long_eval = items[0]
    near = _ex(long_eval.question + " ?", [o for _, o in long_eval.options], "C")
    other = _items(1, seed=50)[0]
    data.write_jsonl(
        paths.medmcqa_split("train"), [_row("n1", near, explanation="e"), _row("o1", other, explanation="e")]
    )
    corpus_rows = [
        {"id": "mmq-n1", "source": "medmcqa_train", "subject": "", "text": "zeta marker explanation only"},
        {"id": "mmq-o1", "source": "medmcqa_train", "subject": "", "text": f"{items[1].answer} is described"},
    ]
    data.write_jsonl(paths.med_knowledge_corpus, corpus_rows)
    info = load_corpus("med-knowledge", paths, with_examples=True)
    out, encoder, _ = _run_guarded(items, info)
    check = out["configs"]["phi2_med_knowledge"]["leakage_check"]
    assert check["near_dup_questions_removed"] == 1
    assert "zeta marker explanation only" not in encoder.seen


# ------------------------------------------------------------------------------------------------ CEV-004
def _strip(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k != "created_utc"}


def test_CEV_004_smoke_results_schema_and_determinism(tmp_root):
    mod = _load_script()
    out = tmp_root / "results" / "smoke.json"
    assert mod.main(["--smoke", "--output", str(out)]) == 0
    first = json.loads(out.read_text(encoding="utf-8"))
    preds_first = (tmp_root / "results" / "smoke.predictions.jsonl").read_text(encoding="utf-8")
    assert mod.main(["--smoke", "--output", str(out)]) == 0
    second = json.loads(out.read_text(encoding="utf-8"))
    assert _strip(first) == _strip(second)
    assert (tmp_root / "results" / "smoke.predictions.jsonl").read_text(encoding="utf-8") == preds_first

    doc = first
    assert doc["schema"] == "harness-lm.results.v1" and "created_utc" in doc
    assert set(doc["provenance"]["generator"]) == {"phi2", "qwen_med"}
    assert doc["dataset"] == "medmcqa" and doc["eval_split"] == "validation"
    assert doc["letters"] == "ABCD" and doc["chance_accuracy"] == 0.25
    assert set(doc["majority_letter"]) == {"letter", "accuracy"} and doc["majority_letter"]["letter"] in "ABCD"
    assert set(doc["population"]) == {"validation_rows", "eligible_single_4opt"}
    assert set(doc["knowledge_build"]) == {"manifest_sha256", "corpus_rows"}
    assert re.fullmatch(r"[0-9a-f]{64}", doc["knowledge_build"]["manifest_sha256"])
    assert set(doc["configs"]) == {c["name"] for c in ce.CLINICAL_CONFIGS}
    common = {
        "model", "template", "mcq_style", "mcq_max_tokens", "corpus", "encoder", "use_reranker", "top_k", "n",
        "accuracy", "ci95", "parse_failures", "parse_failure_rate", "context_overflows", "letters", "latency_ms",
        "query_truncated", "mean_passages_in_prompt", "passages_dropped_total",
    }  # fmt: skip
    for name, cfg in doc["configs"].items():
        assert common <= set(cfg), name
        assert cfg["n"] == doc["n"] and "predictions" not in cfg
        lo, hi = cfg["ci95"]
        assert 0.0 <= lo <= cfg["accuracy"] <= hi <= 1.0
        if cfg["corpus"] is not None:
            assert {"leakage_check", "gold_in_context_rate"} <= set(cfg)
            assert cfg["leakage_check"]["overlap"] == 0
            assert cfg["mean_passages_in_prompt"] > 0
    assert len(doc["comparisons"]) == 5
    for comp in doc["comparisons"]:
        assert {"a", "b", "factor", "factor_detail", "mcnemar", "p_value_holm"} <= set(comp)
        assert {"b_only", "a_only", "p_value"} <= set(comp["mcnemar"])
        assert comp["p_value_holm"] >= comp["mcnemar"]["p_value"]
    rows = [json.loads(line) for line in preds_first.splitlines()]
    assert len(rows) == 6 * doc["n"] and {r["config"] for r in rows} == set(doc["configs"])


def test_CEV_004_smoke_default_output_is_synthetic(tmp_root):
    mod = _load_script()
    assert mod.main(["--smoke", "--limit", "5", "--configs", "phi2_closed"]) == 0
    results = tmp_root / "results"
    assert (results / "clinical_rag_eval_synthetic.json").is_file()
    assert not (results / "clinical_rag_eval.json").exists()
