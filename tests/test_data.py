"""Tests for harness_lm.data and the MedQA download/preprocess scripts (features DAT-001..DAT-009)."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from harness_lm import data
from harness_lm.config import Paths
from harness_lm.data import (
    DEMO_DOCUMENTS,
    DataError,
    LeakageError,
    MedQAExample,
    assert_disjoint,
    build_case_memory,
    case_memory_passage,
    hash_split,
    load_medqa_split,
    make_retriever_examples,
    parse_custom_corpus,
    parse_medqa_row,
    question_key,
    read_jsonl,
    write_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ helpers
def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _row(i: int, answer_idx: str = "B", prefix: str = "q") -> dict:
    options = [{"key": k, "value": f"{prefix}{i}-option-{k}"} for k in "ABCDE"]
    answer = next(o["value"] for o in options if o["key"] == answer_idx)
    return {
        "meta_info": "step1",
        "question": f"Question {prefix} number {i}: which drug?",
        "answer_idx": answer_idx,
        "answer": answer,
        "options": options,
    }


def _example(i: int, prefix: str = "q", answer_idx: str = "B") -> MedQAExample:
    return parse_medqa_row(_row(i, answer_idx, prefix))


# ------------------------------------------------------------------------------------------------ DAT-001
def test_DAT_001_write_read_roundtrip_utf8(tmp_path: Path) -> None:
    rows = [{"a": "Café – β-blocker ✓", "n": 1}, {"a": "日本語", "n": 2}]
    path = tmp_path / "sub" / "rows.jsonl"
    assert write_jsonl(path, rows) == 2
    raw = path.read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    assert "Café".encode() in raw  # not \u-escaped
    assert read_jsonl(path) == rows
    assert read_jsonl(path, required_keys=["a", "n"]) == rows


def test_DAT_001_read_jsonl_errors_name_path_and_line(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"a": 1}\n\n{"a": 2\n', encoding="utf-8")
    with pytest.raises(DataError) as e:
        read_jsonl(bad_json)
    assert f"{bad_json}:3:" in str(e.value)

    missing = tmp_path / "missing.jsonl"
    missing.write_text('{"a": 1, "b": 2}\n{"a": 1}\n', encoding="utf-8")
    with pytest.raises(DataError) as e:
        read_jsonl(missing, required_keys=("a", "b"))
    assert f"{missing}:2:" in str(e.value) and "'b'" in str(e.value)

    not_obj = tmp_path / "list.jsonl"
    not_obj.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(DataError, match=":1:"):
        read_jsonl(not_obj)
    assert issubclass(DataError, ValueError)


def test_DAT_001_write_jsonl_is_atomic_on_failure(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    write_jsonl(path, [{"keep": True}])
    original = path.read_bytes()

    def rows():
        yield {"x": 1}
        yield {"x": 2}
        raise RuntimeError("boom mid-stream")

    with pytest.raises(RuntimeError):
        write_jsonl(path, rows())
    assert path.read_bytes() == original
    with pytest.raises(TypeError):
        write_jsonl(path, [{"x": 1}, {"x": object()}])
    assert path.read_bytes() == original
    # a failed first write leaves no file at all, and no temp files are left behind
    fresh = tmp_path / "fresh.jsonl"
    with pytest.raises(TypeError):
        write_jsonl(fresh, [{"x": object()}])
    assert not fresh.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.jsonl"]


# ------------------------------------------------------------------------------------------------ DAT-002
def test_DAT_002_parse_medqa_row_valid() -> None:
    row = _row(1, "D")
    row["options"] = list(reversed(row["options"]))
    ex = parse_medqa_row(row)
    assert ex.answer_idx == "D" and ex.answer == "q1-option-D"
    assert [k for k, _ in ex.options] == list("ABCDE")  # sorted by key
    assert ex.options_dicts()[0] == {"key": "A", "value": "q1-option-A"}
    assert ex.meta_info == "step1"
    assert ex.key == question_key(ex.question)
    # whitespace differences around the answer are tolerated (exact match after strip)
    row2 = _row(2, "A")
    row2["answer"] = "  q2-option-A "
    assert parse_medqa_row(row2).answer == "q2-option-A"


@pytest.mark.parametrize(
    ("mutate", "problem"),
    [
        (lambda r: r.update(question="   "), "empty question"),
        (lambda r: r.update(answer=""), "empty answer"),
        (lambda r: r.update(answer_idx="F"), "answer_idx"),
        (lambda r: r.update(answer_idx="E"), "does not match"),
        (lambda r: r.update(answer="Something else"), "does not match"),
        (lambda r: r["options"].__setitem__(1, {"key": "A", "value": r["answer"]}), "duplicate"),
        (lambda r: r.pop("options"), "options"),
        (lambda r: r.update(options="A) foo"), "options"),
        (lambda r: r.update(options=[]), "no options"),
    ],
)
def test_DAT_002_parse_medqa_row_rejects_invalid(mutate, problem: str) -> None:
    row = _row(7, "B")
    mutate(row)
    with pytest.raises(DataError) as e:
        parse_medqa_row(row, where="x.jsonl:7")
    assert str(e.value).startswith("x.jsonl:7: ")
    assert problem in str(e.value)


def test_DAT_002_committed_val_loads_completely(paths: Paths) -> None:
    val = load_medqa_split("val", paths)
    assert len(val) == 1272
    assert all(isinstance(ex, MedQAExample) for ex in val)
    assert all(dict(ex.options)[ex.answer_idx] == ex.answer for ex in val)
    assert len({ex.key for ex in val}) == 1272
    assert set(Counter(ex.answer_idx for ex in val)) == set("ABCDE")
    assert len(load_medqa_split("val", paths, limit=5)) == 5
    assert load_medqa_split("val", paths, limit=5) == val[:5]


def test_DAT_002_missing_split_names_download_command(tmp_root: Path) -> None:
    with pytest.raises(FileNotFoundError) as e:
        load_medqa_split("train", Paths(root=tmp_root))
    assert "scripts/download_medqa.py" in str(e.value)
    with pytest.raises(FileNotFoundError, match="download_medqa"):
        load_medqa_split("test")  # Paths() honours HARNESS_LM_ROOT
    with pytest.raises(ValueError):
        load_medqa_split("dev", Paths(root=tmp_root))


def test_DAT_002_bad_row_in_split_names_path_and_line(tmp_root: Path) -> None:
    p = Paths(root=tmp_root)
    rows = [_row(1), _row(2), _row(3)]
    rows[2]["answer_idx"] = "Z"
    write_jsonl(p.medqa_split("test"), rows)
    with pytest.raises(DataError) as e:
        load_medqa_split("test", p)
    assert f"{p.medqa_split('test')}:3:" in str(e.value)


def test_DAT_002_demo_documents_unchanged() -> None:
    assert isinstance(DEMO_DOCUMENTS, tuple) and len(DEMO_DOCUMENTS) == 8
    assert DEMO_DOCUMENTS[3] == "Dynamic quantization converts weights to INT8 to save model size and memory usage."
    assert len(set(DEMO_DOCUMENTS)) == 8


# ------------------------------------------------------------------------------------------------ DAT-003
def test_DAT_003_question_key_normalisation() -> None:
    a = question_key("A 45-year-old man   presents\nwith Fever.")
    assert a == question_key("  a 45-YEAR-OLD MAN presents with fever. ")
    assert a != question_key("A 45-year-old man presents with fever")
    assert len(a) == 16 and all(c in "0123456789abcdef" for c in a)


def test_DAT_003_hash_split_deterministic_disjoint_and_fraction() -> None:
    examples = [_example(i) for i in range(2000)]
    kept, holdout = hash_split(examples, 0.10)
    kept2, holdout2 = hash_split(list(reversed(examples)), 0.10)
    assert {e.key for e in holdout} == {e.key for e in holdout2}  # independent of order
    assert hash_split(examples, 0.10) == (kept, holdout)
    assert {e.key for e in kept}.isdisjoint({e.key for e in holdout})
    assert len(kept) + len(holdout) == len(examples)
    assert 0.08 <= len(holdout) / len(examples) <= 0.12
    # a different salt gives a different split; extremes behave
    assert {e.key for e in hash_split(examples, 0.10, salt="other")[1]} != {e.key for e in holdout}
    assert hash_split(examples, 0.0) == (examples, [])
    assert hash_split(examples, 1.0) == ([], examples)
    with pytest.raises(ValueError):
        hash_split(examples, 1.5)


def test_DAT_003_hash_split_keeps_duplicate_questions_together() -> None:
    examples = [_example(i) for i in range(300)]
    dups = [parse_medqa_row({**_row(i), "question": _row(i)["question"].upper() + "  "}) for i in range(300)]
    kept, holdout = hash_split(examples + dups, 0.5)
    assert {e.key for e in kept}.isdisjoint({e.key for e in holdout})


def test_DAT_003_assert_disjoint_raises_with_count() -> None:
    corpus = [_example(i) for i in range(10)]
    assert_disjoint(corpus, [_example(i, prefix="other") for i in range(5)])
    evaluation = [_example(i, prefix="other") for i in range(5)] + [
        parse_medqa_row({**_row(2), "question": "  QUESTION q NUMBER 2: which drug? "}),
        _example(3),
        _example(3),  # duplicate eval question counted once
    ]
    with pytest.raises(LeakageError) as e:
        assert_disjoint(iter(corpus), iter(evaluation), corpus_name="train memory", eval_name="test")
    msg = str(e.value)
    assert "2 " in msg and "train memory" in msg and "test" in msg
    assert issubclass(LeakageError, RuntimeError)


# ------------------------------------------------------------------------------------------------ DAT-004
def test_DAT_004_case_memory_format_and_dedup() -> None:
    ex = _example(1, answer_idx="C")
    assert case_memory_passage(ex) == f"Clinical case: {ex.question}\nCorrect answer: {ex.answer}"
    dup = parse_medqa_row({**_row(1, "A"), "question": ex.question.lower()})
    memory = build_case_memory([ex, _example(2), dup, _example(3), _example(2)])
    assert memory == [case_memory_passage(ex), case_memory_passage(_example(2)), case_memory_passage(_example(3))]
    assert build_case_memory([]) == []


def test_DAT_004_retriever_examples_never_use_positive_as_negative() -> None:
    row = _row(1, "A")
    row["options"][0]["value"] = row["answer"] = "Beta blocker"
    row["options"][1]["value"] = "beta   BLOCKER"  # same as positive after normalisation
    row["options"][2]["value"] = "Aspirin"
    row["options"][3]["value"] = "aspirin"  # duplicate negative
    row["options"][4]["value"] = "Heparin"
    ex = parse_medqa_row(row)
    (rec,) = make_retriever_examples([ex], num_negatives=3, seed=42)
    assert set(rec) == {"query", "positive", "negatives", "qkey"}
    assert rec["query"] == ex.question and rec["positive"] == "Beta blocker" and rec["qkey"] == ex.key
    norm = [" ".join(n.casefold().split()) for n in rec["negatives"]]
    assert "beta blocker" not in norm
    assert len(norm) == len(set(norm)) == 2  # only Aspirin + Heparin remain


def test_DAT_004_retriever_examples_seeded() -> None:
    examples = [_example(i, answer_idx="ABCDE"[i % 5]) for i in range(50)]
    a = make_retriever_examples(examples, num_negatives=3, seed=42)
    assert a == make_retriever_examples(examples, num_negatives=3, seed=42)
    assert a != make_retriever_examples(examples, num_negatives=3, seed=7)
    assert all(len(r["negatives"]) == 3 for r in a)
    assert all(r["positive"] not in r["negatives"] for r in a)
    assert all(len(r["negatives"]) == 4 for r in make_retriever_examples(examples, num_negatives=10))
    assert all(r["negatives"] == [] for r in make_retriever_examples(examples, num_negatives=0))
    # sampling of one question does not depend on which other questions are present
    assert make_retriever_examples(examples[10:11])[0] == a[10]


# ------------------------------------------------------------------------------------------------ DAT-005
def test_DAT_005_custom_corpus_basic() -> None:
    docs, warnings = parse_custom_corpus("  first passage  \n\n\nsecond passage\r\nfirst passage\n   \n")
    assert docs == ["first passage", "second passage"]
    assert any("duplicate" in w for w in warnings)


def test_DAT_005_custom_corpus_truncates_and_caps() -> None:
    long_line = "word " * 1000
    docs, warnings = parse_custom_corpus(long_line + "\nshort", max_chars=50)
    assert len(docs[0]) <= 50 and docs[1] == "short"
    assert any("truncated" in w for w in warnings)
    text = "\n".join(f"doc {i}" for i in range(20))
    docs, warnings = parse_custom_corpus(text, max_docs=5)
    assert docs == [f"doc {i}" for i in range(5)]
    assert any("15" in w for w in warnings)
    docs, warnings = parse_custom_corpus("\n".join(f"doc {i}" for i in range(5)), max_docs=5)
    assert len(docs) == 5 and warnings == []


@pytest.mark.parametrize("text", ["", "   \n\n \t\n", None])
def test_DAT_005_empty_input_never_falls_back_to_demo(text) -> None:
    docs, warnings = parse_custom_corpus(text)
    assert docs == []
    assert warnings and not set(docs) & set(DEMO_DOCUMENTS)


# ------------------------------------------------------------------------------------------------ DAT-006
class _FakeHub:
    """Fake parquet fetcher returning pandas-like rows (options as numpy object arrays)."""

    def __init__(self, sizes=None, fail_on=None, bad_row_in=None, overlap=False) -> None:
        self.sizes = sizes or {"train": 30, "validation": 8, "test": 9}
        self.fail_on = fail_on
        self.bad_row_in = bad_row_in
        self.overlap = overlap
        self.calls: list[str] = []

    def __call__(self, hf_split: str):
        self.calls.append(hf_split)
        if hf_split == self.fail_on:
            raise ConnectionError("network down")
        rows = []
        for i in range(self.sizes[hf_split]):
            r = _row(i, "ABCDE"[i % 5], prefix=hf_split if not (self.overlap and hf_split == "test") else "train")
            r["options"] = np.array(r["options"], dtype=object)
            rows.append(r)
        if hf_split == self.bad_row_in:
            rows[-1]["answer"] = "not an option"
        return rows


def test_DAT_006_parquet_source_and_split_mapping() -> None:
    mod = _load_script("download_medqa")
    assert mod.parquet_filename("validation") == "med_qa_en_source/validation-00000-of-00001.parquet"
    src = (REPO_ROOT / "scripts" / "download_medqa.py").read_text(encoding="utf-8")
    assert "trust_remote_code=" not in src and "load_dataset(" not in src
    assert "hf_hub_download" in src and 'repo_type="dataset"' in src


def test_DAT_006_download_writes_schema_with_fake_fetcher(empty_root: Path, capsys) -> None:
    mod = _load_script("download_medqa")
    fake = _FakeHub()
    assert mod.main([], fetch_split=fake) == 0
    assert sorted(fake.calls) == ["test", "train", "validation"]
    p = Paths(root=empty_root)
    for split, n in (("train", 30), ("val", 8), ("test", 9)):
        rows = read_jsonl(p.medqa_split(split))
        assert len(rows) == n
        assert list(rows[0]) == ["meta_info", "question", "answer_idx", "answer", "options"]
        assert rows[0]["options"][0] == {"key": "A", "value": rows[0]["options"][0]["value"]}
        assert isinstance(rows[0]["options"], list)
        assert len(load_medqa_split(split, p)) == n
    assert "validation" in read_jsonl(p.medqa_split("val"))[0]["question"]
    out = capsys.readouterr().out
    assert "30" in out and "A=" in out


def test_DAT_006_skip_existing_unless_force(empty_root: Path) -> None:
    mod = _load_script("download_medqa")
    p = Paths(root=empty_root)
    write_jsonl(p.medqa_split("val"), [_row(0, prefix="sentinel")])
    sentinel = p.medqa_split("val").read_bytes()
    fake = _FakeHub()
    assert mod.main(["--splits", "val", "test"], fetch_split=fake) == 0
    assert fake.calls == ["test"]
    assert p.medqa_split("val").read_bytes() == sentinel
    assert not p.medqa_split("train").exists()
    fake2 = _FakeHub()
    assert mod.main(["--splits", "val"], fetch_split=fake2) == 0 and fake2.calls == []
    assert mod.main(["--splits", "val", "--force"], fetch_split=fake2) == 0
    assert fake2.calls == ["validation"]
    assert len(read_jsonl(p.medqa_split("val"))) == 8


@pytest.mark.parametrize(
    "fake",
    [_FakeHub(fail_on="test"), _FakeHub(bad_row_in="validation"), _FakeHub(overlap=True)],
    ids=["fetch-error", "invalid-row", "cross-split-overlap"],
)
def test_DAT_006_failure_exits_1_and_writes_nothing(empty_root: Path, fake, capsys) -> None:
    mod = _load_script("download_medqa")
    p = Paths(root=empty_root)
    write_jsonl(p.medqa_split("val"), [_row(0, prefix="sentinel")])
    sentinel = p.medqa_split("val").read_bytes()
    assert mod.main(["--force"], fetch_split=fake) == 1
    assert "ERROR" in capsys.readouterr().err
    assert p.medqa_split("val").read_bytes() == sentinel
    assert not p.medqa_split("train").exists() and not p.medqa_split("test").exists()
    assert sorted(x.name for x in p.medqa_raw_dir.iterdir()) == ["val.jsonl"]


def test_DAT_006_existing_split_on_disk_is_checked_for_overlap(empty_root: Path, capsys) -> None:
    """The committed val.jsonl is skipped on a fresh clone but must still be compared with fetched train/test."""
    mod = _load_script("download_medqa")
    p = Paths(root=empty_root)
    write_jsonl(p.medqa_split("val"), [_row(3, prefix="train")])  # same question as fetched train row 3
    sentinel = p.medqa_split("val").read_bytes()
    assert mod.main(["--splits", "train", "test"], fetch_split=_FakeHub()) == 1
    err = capsys.readouterr().err
    assert "shared between" in err and "val" in err
    assert p.medqa_split("val").read_bytes() == sentinel
    assert not p.medqa_split("train").exists() and not p.medqa_split("test").exists()


# ------------------------------------------------------------------------------------------------ DAT-007
def _write_official(p: Paths, train_n: int = 400, val_rows=None, test_rows=None) -> None:
    write_jsonl(p.medqa_split("train"), [_row(i, "ABCDE"[i % 5], prefix="train") for i in range(train_n)])
    if val_rows is not False:
        write_jsonl(p.medqa_split("val"), val_rows or [_row(i, prefix="val") for i in range(40)])
    if test_rows is not False:
        write_jsonl(p.medqa_split("test"), test_rows or [_row(i, prefix="test") for i in range(40)])


def test_DAT_007_preprocess_builds_train_only_split_and_manifest(empty_root: Path) -> None:
    mod = _load_script("preprocess_medqa")
    p = Paths(root=empty_root)
    _write_official(p)
    assert mod.main([]) == 0
    tr = read_jsonl(p.retriever_split("train"), required_keys=("query", "positive", "negatives", "qkey"))
    va = read_jsonl(p.retriever_split("val"), required_keys=("query", "positive", "negatives", "qkey"))
    train_examples = load_medqa_split("train", p)
    exp_train, exp_val = hash_split(train_examples, 0.10, salt="harness-lm")
    assert tr == make_retriever_examples(exp_train, seed=42)
    assert va == make_retriever_examples(exp_val, seed=42)
    assert len(tr) + len(va) == 400 and 20 <= len(va) <= 60
    assert {r["qkey"] for r in tr}.isdisjoint({r["qkey"] for r in va})
    assert all(r["query"].startswith("Question train") for r in tr + va)  # nothing from val/test
    manifest = json.loads((p.data_dir / "medqa_retriever_manifest.json").read_text(encoding="utf-8"))
    for key, value in {
        "source_split": "train",
        "holdout_fraction": 0.1,
        "salt": "harness-lm",
        "train": len(tr),
        "val": len(va),
        "overlap_with_official_val": 0,
        "overlap_with_official_test": 0,
        "near_duplicates_removed": 0,
        "near_dup_rule": {"ngram": 8, "threshold": 0.5, "stem_jaccard": 0.5, "min_shared_options": 2},
    }.items():
        assert manifest[key] == value
    assert set(manifest["sha256"]) >= {"train", "val"}
    # deterministic: a second run produces identical bytes
    before = p.retriever_split("train").read_bytes()
    assert mod.main([]) == 0
    assert p.retriever_split("train").read_bytes() == before


def test_DAT_007_preprocess_removes_rule_q_near_duplicates(empty_root: Path, capsys) -> None:
    mod = _load_script("preprocess_medqa")
    p = Paths(root=empty_root)
    stem = "A 45 year old man presents with crushing chest pain radiating to the left arm since this morning"
    values = ("Aspirin", "Heparin", "Morphine", "Nitrate", "Oxygen")
    options = [{"key": k, "value": v} for k, v in zip("ABCDE", values, strict=True)]
    near = {"meta_info": "step1", "question": stem.replace("45", "46"), "answer_idx": "A", "answer": "Aspirin",
            "options": options}  # fmt: skip
    test_rows = [_row(i, prefix="test") for i in range(40)]
    test_rows.append({**near, "question": stem})
    train_rows = [_row(i, "ABCDE"[i % 5], prefix="train") for i in range(400)] + [near]
    write_jsonl(p.medqa_split("train"), train_rows)
    write_jsonl(p.medqa_split("val"), [_row(i, prefix="val") for i in range(40)])
    write_jsonl(p.medqa_split("test"), test_rows)
    assert mod.main([]) == 0
    tr, va = read_jsonl(p.retriever_split("train")), read_jsonl(p.retriever_split("val"))
    assert len(tr) + len(va) == 400
    assert all("chest pain" not in r["query"] for r in tr + va)
    manifest = json.loads((p.data_dir / "medqa_retriever_manifest.json").read_text(encoding="utf-8"))
    assert manifest["near_duplicates_removed"] == 1
    assert manifest["overlap_with_official_test"] == 0
    assert "near-duplicate" in capsys.readouterr().out


def test_DAT_007_preprocess_exits_1_on_overlap(empty_root: Path, capsys) -> None:
    mod = _load_script("preprocess_medqa")
    p = Paths(root=empty_root)
    leaked = [_row(i, prefix="test") for i in range(40)] + [_row(5, prefix="train")]
    _write_official(p, test_rows=leaked)
    assert mod.main([]) == 1
    err = capsys.readouterr().err
    assert "overlap" in err.lower() or "leakage" in err.lower()
    assert not p.retriever_split("train").exists() and not p.retriever_split("val").exists()
    assert not (p.data_dir / "medqa_retriever_manifest.json").exists()


def test_DAT_007_missing_official_split_recorded_as_null(empty_root: Path, capsys) -> None:
    mod = _load_script("preprocess_medqa")
    p = Paths(root=empty_root)
    _write_official(p, test_rows=False)
    assert mod.main([]) == 0
    assert "WARNING" in capsys.readouterr().out
    manifest = json.loads((p.data_dir / "medqa_retriever_manifest.json").read_text(encoding="utf-8"))
    assert manifest["overlap_with_official_val"] == 0
    assert manifest["overlap_with_official_test"] is None


def test_DAT_007_missing_train_exits_1(empty_root: Path, capsys) -> None:
    mod = _load_script("preprocess_medqa")
    assert mod.main([]) == 1
    assert "download_medqa.py" in capsys.readouterr().err
    assert not Paths(root=empty_root).retriever_split("train").exists()


# ------------------------------------------------------------------------------------------------ DAT-008
@pytest.mark.network
def test_DAT_008_live_download_matches_committed_val(empty_root: Path) -> None:
    mod = _load_script("download_medqa")
    assert mod.main([]) == 0
    p = Paths(root=empty_root)
    splits = {s: load_medqa_split(s, p) for s in ("train", "val", "test")}
    assert {s: len(v) for s, v in splits.items()} == {"train": 10178, "val": 1272, "test": 1273}
    keys = {s: {ex.key for ex in v} for s, v in splits.items()}
    assert keys["train"].isdisjoint(keys["val"])
    assert keys["train"].isdisjoint(keys["test"])
    assert keys["val"].isdisjoint(keys["test"])
    assert_disjoint(splits["train"], splits["test"])

    fields = ("question", "answer", "answer_idx", "options")
    downloaded = read_jsonl(p.medqa_split("val"))
    committed = read_jsonl(Paths(root=REPO_ROOT).medqa_split("val"))
    assert len(downloaded) == len(committed)
    for i, (a, b) in enumerate(zip(downloaded, committed, strict=True)):
        assert {f: a[f] for f in fields} == {f: b[f] for f in fields}, f"val row {i + 1} differs"
    assert data.read_jsonl(p.medqa_split("train"))[0].keys() == committed[0].keys()


# ------------------------------------------------------------------------------------------------ DAT-009
_LONG = [f"w{i}" for i in range(17)]  # 17-word eval stem -> 10 eight-grams


def _mcq(question: str, options: Sequence[str], answer: int = 0) -> MedQAExample:
    opts = [{"key": k, "value": v} for k, v in zip("ABCDE", options, strict=False)]
    return parse_medqa_row(
        {
            "meta_info": "t",
            "question": question,
            "answer_idx": "ABCDE"[answer],
            "answer": options[answer],
            "options": opts,
        }  # fmt: skip
    )


def test_DAT_009_normalize_and_shingles() -> None:
    assert data.normalize_for_overlap("Héllo, WORLD!! foo_bar--baz  9") == ["héllo", "world", "foo", "bar", "baz", "9"]
    assert data.normalize_for_overlap("...") == []
    assert data.word_shingles(_LONG[:7]) == frozenset()
    eight = data.word_shingles(_LONG[:8])
    assert eight == frozenset({" ".join(_LONG[:8])})
    ten = data.word_shingles(_LONG[:10])
    assert len(ten) == 3 and " ".join(_LONG[2:10]) in ten
    assert all(len(s.split()) == 8 for s in data.word_shingles(_LONG))
    assert data.contains_phrase(["b", "c"], ["a", "b", "c"]) and not data.contains_phrase(["c", "b"], ["a", "b", "c"])
    assert not data.contains_phrase([], ["a"])
    assert data.option_set([("A", "Beta-Blocker"), ("B", " "), ("C", "beta blocker")]) == frozenset({"beta blocker"})
    assert data.option_set([{"key": "A", "value": "X y"}, "Z"]) == frozenset({"x y", "z"})


@pytest.mark.parametrize(("k", "expected"), [(11, None), (12, 0.5), (13, 0.6)])
def test_DAT_009_rule_p1_containment_threshold(k: int, expected: float | None) -> None:
    index = data.NearDupIndex([" ".join(_LONG).upper() + "?"])
    passage = "Some filler words here. " + " ".join(_LONG[:k]) + " and more unrelated filler text."
    hit = index.passage_hit(passage)
    if expected is None:
        assert hit is None
    else:
        assert hit is not None and hit.rule == "p1" and hit.eval_index == 0 and hit.index == -1
        assert hit.score == pytest.approx(expected)


def test_DAT_009_rule_p2_short_stem_needs_two_options() -> None:
    ev = _mcq("Drug of choice for absence?", ["Ethosuximide", "Valproate", "Phenytoin", "Carbamazepine"])
    index = data.NearDupIndex([ev])
    base = "In children the drug of choice for absence seizures is ethosuximide"
    assert index.passage_hit(base) is None  # only 1 option present
    hit = index.passage_hit(base + "; valproate is an alternative.")
    assert hit is not None and (hit.rule, hit.score, hit.eval_index) == ("p2", 1.0, 0)
    assert index.passage_hit("Drug of choice: for absence, ethosuximide or valproate.") is not None  # punctuation
    assert index.passage_hit("Drug of first choice for absence: ethosuximide, valproate") is None  # not contiguous
    no_opts = data.NearDupIndex(["Drug of choice for absence?"])
    assert no_opts.passage_hit("The drug of choice for absence seizures.").rule == "p2"
    assert no_opts.passage_hit("Choice of drug for absence seizures.") is None


def test_DAT_009_rule_q_clauses() -> None:
    opts4 = ["Aspirin", "Heparin", "Morphine", "Nitroglycerin"]
    words = ["A", "60", "year", "old", "man", "has", "sudden", "crushing", "chest", "pain", "and", "diaphoresis"]
    stem12 = " ".join(words)
    ev = [
        _mcq(stem12, opts4),
        _mcq("Drug of choice for absence", ["Ethosuximide", "Valproate", "Phenytoin", "Carbamazepine"]),
        _mcq("All of the following are true except", ["Alpha", "Beta", "Gamma", "Delta"]),
        _mcq(" ".join(_LONG), ["p", "q", "r", "s"]),
    ]
    index = data.NearDupIndex(ev)
    # q1: exact key, case and whitespace insensitive, options irrelevant
    hit = index.question_hit("  " + stem12.upper().replace(" ", "   ") + "  ")
    assert hit is not None and (hit.rule, hit.eval_index, hit.score) == ("q1", 0, 1.0)
    # q2: containment >= 0.5 of the long eval stem (12 of 17 words -> 5/10)
    hit = index.question_hit(" ".join(_LONG[:12]) + " plus extra words")
    assert hit is not None and hit.rule == "q2" and hit.eval_index == 3 and hit.score == pytest.approx(0.5)
    assert index.question_hit(" ".join(_LONG[:11]) + " plus extra words") is None
    # q3: 12-word stem with one word changed (kills every shared 8-gram) and the same 4 options
    changed = words.copy()
    changed[6] = "dull"
    assert data.word_shingles(changed) & data.word_shingles(words) == frozenset()
    hit = index.question_hit(" ".join(changed), [("A", o) for o in reversed(opts4)])
    assert hit is not None and (hit.rule, hit.eval_index) == ("q3", 0)
    assert index.question_hit(" ".join(changed), [("A", "Aspirin")]) is None  # 1 shared option
    assert index.question_hit(" ".join(changed)) is None  # no options on the source side
    # q3: 5-word stem, one word changed, 2 shared options
    hit = index.question_hit("Drug of choice for myoclonic", ["valproate", "ETHOSUXIMIDE", "Lamotrigine"])
    assert hit is not None and (hit.rule, hit.eval_index) == ("q3", 1)
    # generic 7-word stem with 0-1 shared options never hits
    generic = "All of the following are false except"
    assert index.question_hit(generic, ["Alpha", "One", "Two", "Three"]) is None
    assert index.question_hit(generic, ["One", "Two", "Three", "Four"]) is None
    assert index.question_hit(generic, ["Alpha", "Beta", "Two", "Three"]).rule == "q3"
    assert index.question_hit("Something entirely unrelated to all of these", opts4[:1]) is None


def test_DAT_009_lowest_eval_index_and_order_independence() -> None:
    q = "What is the first line treatment of uncomplicated hypertension in adults"
    ev = [_mcq("unrelated question number one about kidneys and stones", ["a", "b"]), _mcq(q, ["x", "y"])]
    ev.append(_mcq(q.upper() + "?", ["x", "y"]))
    index = data.NearDupIndex(ev)
    hit = index.question_hit(q)
    assert hit is not None and hit.eval_index == 1 and hit.rule == "q1"
    passages = [
        "Totally unrelated passage text about bones.",
        "Note: " + q + " is a thiazide.",
        "Another harmless sentence with several words in it for sure.",
        q,
    ]
    hits = index.passage_hits(passages)
    assert [(h.index, h.eval_index, h.rule) for h in hits] == [(1, 1, "p1"), (3, 1, "p1")]
    kept, removed = data.filter_near_duplicates(passages, ev)
    assert kept == [passages[0], passages[2]]
    assert removed == [
        {"index": 1, "eval_index": 1, "rule": "p1", "score": 1.0},
        {"index": 3, "eval_index": 1, "rule": "p1", "score": 1.0},
    ]
    # order independence: permuting eval items / passages changes indices only, never which texts are removed
    for perm_ev in (ev[::-1], [ev[2], ev[0], ev[1]]):
        k2, r2 = data.filter_near_duplicates(passages[::-1], perm_ev)
        assert set(k2) == set(kept) and len(r2) == 2
        assert {passages[::-1][r["index"]] for r in r2} == {passages[1], passages[3]}
        lowest = min(i for i, e in enumerate(perm_ev) if e is not ev[0])  # ev[1] and ev[2] both match
        assert all(r["eval_index"] == lowest for r in r2)


def test_DAT_009_filter_questions_and_assert() -> None:
    ev = [_mcq("Drug of choice for absence", ["Ethosuximide", "Valproate", "Phenytoin"])]
    train = [
        _mcq("Drug of choice for absence", ["One", "Two", "Three"]),  # q1
        _mcq("Drug of choice for status", ["Ethosuximide", "Valproate", "Lorazepam"]),  # q3
        _mcq("Mechanism of action of aspirin", ["Ethosuximide", "Valproate", "Lorazepam"]),  # unrelated stem
    ]
    kept, removed = data.filter_question_near_duplicates(train, ev)
    assert kept == [train[2]]
    assert removed == [
        {"index": 0, "eval_index": 0, "rule": "q1", "score": 1.0},
        {"index": 1, "eval_index": 0, "rule": "q3", "score": 1.0},
    ]
    assert data.NearDupIndex(ev).question_hits(["drug of CHOICE for absence", "other"]) == [
        data.NearDupHit(index=0, eval_index=0, rule="q1", score=1.0)
    ]
    data.assert_no_near_duplicates(["Harmless text about bones."], ev)
    texts = [
        "drug of choice for absence: ethosuximide, valproate",
        "ok",
        "Drug of choice for absence valproate phenytoin",
    ]
    with pytest.raises(LeakageError) as e:
        data.assert_no_near_duplicates(texts, ev, name="kb", eval_name="medqa val")
    msg = str(e.value)
    assert "2 of 3" in msg and "kb[0]" in msg and "medqa val[0]" in msg
    assert data.eval_question_texts(ev) == ["Drug of choice for absence"]
