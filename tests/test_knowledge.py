"""Tests for harness_lm.knowledge and scripts/build_medical_datasets.py (features KNW-001..KNW-010)."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from harness_lm.config import (
    MEDMCQA_FILES,
    MEDMCQA_HF_REPO,
    PUBMEDQA_FILES,
    PUBMEDQA_HF_REPO,
    SFT_TARGET_MAX_WORDS,
    Paths,
)
from harness_lm.data import (
    DataError,
    MedQAExample,
    NearDupIndex,
    load_medqa_split,
    normalize_for_overlap,
    question_key,
    read_jsonl,
    word_shingles,
    write_jsonl,
)
from harness_lm.knowledge import (
    REFERENCE_CARDS,
    KnowledgePassage,
    cap_explanation,
    clean_explanation,
    dedup_passages,
    group_near_duplicates,
    make_rationale_pairs,
    make_sft_record,
    medmcqa_passages,
    parse_medmcqa_row,
    parse_pubmedqa_row,
    passage_containment,
    pubmedqa_passages,
    rationale_target,
    reference_card_passages,
    sft_context_pools,
    split_groups,
)
from harness_lm.prompts import build_mcq_prompt, render_context_block

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _mmq(rid: str, question: str, options, cop: int = 0, exp: str = "", subject: str = "Medicine", **kw) -> dict:
    row = {
        "id": rid,
        "question": question,
        "opa": options[0],
        "opb": options[1],
        "opc": options[2],
        "opd": options[3],
        "cop": cop,
        "choice_type": "single",
        "exp": exp,
        "subject_name": subject,
        "topic_name": None,
    }
    row.update(kw)
    return row


def _ex(question: str, options=("w", "x", "y", "z"), answer_idx: str = "A") -> MedQAExample:
    opts = tuple(zip("ABCD", options, strict=True))
    return MedQAExample(question=question, answer=dict(opts)[answer_idx], answer_idx=answer_idx, options=opts)


def _unique_text(tag: str, n: int = 14, shared: tuple[str, ...] = ("renal", "cardiac", "hepatic")) -> str:
    """Words unique to `tag`, interleaved with a few shared words (no 8-gram is shared between tags)."""
    words: list[str] = []
    for j in range(n):
        words.append(f"{tag}z{j}")
        if j < len(shared):
            words.append(shared[j])
    return " ".join(words)


# ================================================================================================ KNW-001
def test_KNW_001_parse_medmcqa_row_maps_options_and_answer() -> None:
    row = _mmq("abc-1", "  Drug of choice for scabies  ", ["Permethrin", "Ivermectin", "Lindane", "Sulfur"], cop=2,
               exp="Ans. is 'c'", subject="Dermatology")  # fmt: skip
    ex, exp, rid = parse_medmcqa_row(row, where="t:1")
    assert rid == "abc-1" and exp == "Ans. is 'c'"
    assert ex.question == "Drug of choice for scabies"
    assert ex.options == (("A", "Permethrin"), ("B", "Ivermectin"), ("C", "Lindane"), ("D", "Sulfur"))
    assert ex.answer_idx == "C" and ex.answer == "Lindane"
    assert ex.meta_info == "Dermatology"
    for cop, letter in enumerate("ABCD"):
        assert parse_medmcqa_row({**row, "cop": cop})[0].answer_idx == letter
    assert parse_medmcqa_row({**row, "exp": None})[1] == ""


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"cop": 4}, "cop"),
        ({"cop": -1}, "cop"),
        ({"cop": None}, "cop"),
        ({"cop": "x"}, "cop"),
        ({"cop": 1.5}, "cop"),
        ({"choice_type": "multi"}, "choice_type"),
        ({"opb": "  "}, "option B is empty"),
        ({"opd": None}, "option D is empty"),
        ({"opc": "permethrin"}, "not distinct"),
        ({"question": "   "}, "empty question"),
        ({"id": ""}, "id"),
    ],
)
def test_KNW_001_parse_medmcqa_row_rejects_invalid(change: dict, message: str) -> None:
    row = _mmq("abc-1", "Drug of choice for scabies", ["Permethrin", "Ivermectin", "Lindane", "Sulfur"])
    with pytest.raises(DataError, match=message) as info:
        parse_medmcqa_row({**row, **change}, where="file:7")
    assert str(info.value).startswith("file:7: ")


# ================================================================================================ KNW-002
CLEAN_CASES = [
    ("Ans. is 'c' i.e., Ringer lactate. Ref: Harrison 19/e p 123", "Ringer lactate."),
    ("Parkinson disease is caused by loss of dopaminergic neurons.", None),
    ("Parkland formula: 4 ml x weight x % burn.", None),
    ("Refractory anemia with excess blasts is a myelodysplastic syndrome.", None),
    ("Harrison's sign is a horizontal groove along the lower chest.", None),
    ("Robbins describes granulomas as aggregates of epithelioid macrophages.", None),
    ("Ans: (b) Tetany\nReference: Guyton 12th ed", "Tetany"),
    ("Ans. b. Hypocalcemia causes tetany.", ". Hypocalcemia causes tetany."),
    (
        "Answer is 'a' i.e. Vitamin C\nScurvy results from its deficiency.",
        "Vitamin C Scurvy results from its deficiency.",
    ),
    ("Ref: Robbins 9/e p 45\nGranulomas form in tuberculosis.", "Granulomas form in tuberculosis."),
    ("Refs- KDT 7th\nDigoxin inhibits Na/K ATPase.", "Digoxin inhibits Na/K ATPase."),
    ("Source: Park 23rd\nMeasles is spread by droplets.", "Measles is spread by droplets."),
    ("Ref: Harrison 19/e\nReference: Robbins", ""),
    ("Insulin lowers glucose (Ref: Guyton p 970)", "Insulin lowers glucose"),
    ("Insulin lowers glucose [Ref. Ganong 24/e]", "Insulin lowers glucose"),
    ("  Line one  \r\n\r\n  Line two  \rLine three ", "Line one Line two Line three"),
    ("Ans. is 'd' i.e., None of the above", "None of the above"),
    ("Referred pain from the diaphragm is felt at the shoulder.", None),
    ("Fluid therapy. Ref: Bailey\nMore text follows here.", "Fluid therapy. More text follows here."),
    ("", ""),
]


@pytest.mark.parametrize(("raw", "expected"), CLEAN_CASES)
def test_KNW_002_clean_explanation_table(raw: str, expected: str | None) -> None:
    cleaned = clean_explanation(raw)
    assert cleaned == (raw if expected is None else expected)
    assert clean_explanation(cleaned) == cleaned  # idempotent
    assert "\n" not in cleaned


def test_KNW_002_table_size_and_spec_example() -> None:
    assert len(CLEAN_CASES) >= 15
    assert clean_explanation("Ans. is 'c' i.e., Ringer lactate. Ref: Harrison 19/e p 123") == "Ringer lactate."


# ================================================================================================ KNW-003
def _pqa_row(pubid, question="Does X reduce Y?", contexts=("First  context.", "Second\ncontext."), long_answer="Yes."):
    return {
        "pubid": pubid,
        "question": question,
        "context": {"contexts": list(contexts), "labels": ["A", "B"], "meshes": []},
        "long_answer": long_answer,
        "final_decision": "yes",
    }


def test_KNW_003_parse_pubmedqa_row_builds_passage_from_contexts_and_long_answer() -> None:
    pubid, question, passage = parse_pubmedqa_row(_pqa_row(123, long_answer=" It does  reduce Y. "))
    assert pubid == "123" and question == "Does X reduce Y?"
    assert passage == "First context. Second context. It does reduce Y."
    with pytest.raises(DataError, match="empty question"):
        parse_pubmedqa_row(_pqa_row(1, question=" "))
    with pytest.raises(DataError, match="pubid"):
        parse_pubmedqa_row(_pqa_row(None))
    with pytest.raises(DataError, match="empty passage"):
        parse_pubmedqa_row(_pqa_row(5, contexts=(), long_answer=""))


def test_KNW_003_pubmedqa_passages_drop_labeled_pubids() -> None:
    rows = [parse_pubmedqa_row(_pqa_row(p)) for p in (10, 11, 12)]
    out = pubmedqa_passages(rows, exclude_pubids={"11", "999"})
    assert [p.id for p in out] == ["pqa-10", "pqa-12"]
    assert all(p.source == "pubmedqa_artificial" and p.subject == "" for p in out)
    assert pubmedqa_passages(rows, exclude_pubids=[10, 11, 12]) == []


def test_KNW_003_pqa_labeled_only_used_as_eval_or_exclusion_set() -> None:
    allowed = {
        "src/harness_lm/config.py",  # PUBMEDQA_FILES
        "src/harness_lm/knowledge.py",  # docstrings: never parsed into passages
        "scripts/build_medical_datasets.py",  # exclusion + evaluation set only
        "scripts/eval_pubmedqa.py",  # reading-comprehension evaluation (contexts-only corpus)
    }
    offenders = []
    for base in ("src", "scripts"):
        for path in (REPO_ROOT / base).rglob("*.py"):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if "pqa_labeled" in path.read_text(encoding="utf-8", errors="ignore") and rel not in allowed:
                offenders.append(rel)
    assert offenders == []
    # eval_pubmedqa builds its own contexts-only passages: it never calls parse_pubmedqa_row (which appends
    # long_answer) and never reads long_answer
    eval_src = (REPO_ROOT / "scripts" / "eval_pubmedqa.py").read_text(encoding="utf-8")
    assert "parse_pubmedqa_row" not in eval_src and "long_answer" not in eval_src
    # the build script reads pqa_labeled only through labeled_eval_items (pubids + questions)
    build_src = (REPO_ROOT / "scripts" / "build_medical_datasets.py").read_text(encoding="utf-8")
    uses = [m.start() for m in re.finditer(r'fetched\["pubmedqa_labeled"\]|"pubmedqa_labeled"\]\["', build_src)]
    assert uses, "the build must read pqa_labeled (exclusion/eval set)"
    for pos in uses:
        line = build_src[build_src.rfind("\n", 0, pos) + 1 : build_src.find("\n", pos)]
        assert "labeled_eval_items(" in line
    mod = _load_script("build_medical_datasets")
    pubids, questions = mod.labeled_eval_items([_pqa_row(7, question="Is A linked to B?")])
    assert pubids == {"7"} and questions == ["Is A linked to B?"]


# ================================================================================================ KNW-004
def test_KNW_004_reference_cards_are_generic_definitions() -> None:
    assert len(REFERENCE_CARDS) >= 15
    for card in REFERENCE_CARDS:
        assert "\n" not in card
        assert "final answer" not in card.casefold()
        assert "acupuncture" not in card.casefold()
        assert not re.search(r"\b\d+\s*-?\s*(?:year|yr)s?\s*-?\s*old\b", card, re.I), card
        assert not re.search(r"(?:^|\s)\(?[A-E][\).:]\s", card), f"option list in: {card}"
        assert "?" not in card
        assert "correct answer" not in card.casefold()


def test_KNW_004_cards_not_near_duplicates_of_medqa_val_and_ids_stable() -> None:
    val = load_medqa_split("val", Paths(root=REPO_ROOT))
    assert len(val) > 1000
    index = NearDupIndex(val)
    cards = reference_card_passages()
    assert [c.id for c in cards] == [f"card-{i:02d}" for i in range(1, len(REFERENCE_CARDS) + 1)]
    assert [c.id for c in reference_card_passages()] == [c.id for c in cards]
    assert [c.text for c in cards] == list(REFERENCE_CARDS)
    for card in cards:
        assert card.source == "reference_card"
        assert index.passage_hit(card.text) is None, card.id
        assert index.passage_hit(card.passage()) is None, card.id
        assert index.question_hit(card.text) is None, card.id


# ================================================================================================ KNW-005
def test_KNW_005_dedup_passages_first_wins_and_counts() -> None:
    ps = [
        KnowledgePassage("a", "reference_card", "", "Insulin lowers blood glucose."),
        KnowledgePassage("b", "medmcqa_train", "X", "insulin  LOWERS blood-glucose!"),
        KnowledgePassage("c", "medmcqa_train", "", "Glucagon raises blood glucose."),
        KnowledgePassage("d", "pubmedqa_artificial", "", "Insulin lowers blood glucose"),
    ]
    kept, removed = dedup_passages(ps)
    assert [p.id for p in kept] == ["a", "c"] and removed == 2
    assert dedup_passages([]) == ([], 0)


def test_KNW_005_medmcqa_passages_min_words_and_schema() -> None:
    long_exp = "Ans. is 'a' i.e., " + _unique_text("aa") + "\nRef: Harrison"
    rows = [
        (_ex("q one"), long_exp, "id-1"),
        (_ex("q two"), "Ans. b. Too short explanation here.", "id-2"),
        (_ex("q three"), "", "id-3"),
        (_ex("q four"), " ".join(["word"] * 2000), "id-4"),
    ]
    out = medmcqa_passages(rows)
    assert [p.id for p in out] == ["mmq-id-1", "mmq-id-4"]
    assert out[0].text == clean_explanation(long_exp)
    assert len(medmcqa_passages(rows, min_words=1)) == 3
    for p in out:
        row = p.as_row()
        assert list(row) == ["id", "source", "subject", "text"]
        assert 0 < len(row["text"]) <= 4000 and "\n" not in row["text"]
        assert row["text"] == row["text"].strip()
    assert out[1].text.endswith("word") and len(out[1].text) <= 4000  # word-boundary cut
    assert KnowledgePassage("x", "medmcqa_train", "Anatomy", "t").passage() == "[Anatomy] t"
    assert KnowledgePassage("x", "pubmedqa_artificial", "", "t").passage() == "t"


def test_KNW_005_cap_explanation_word_boundary() -> None:
    text = " ".join(f"w{i}" for i in range(200))
    capped, truncated = cap_explanation(text)
    assert truncated and capped.split() == [f"w{i}" for i in range(SFT_TARGET_MAX_WORDS)]
    assert cap_explanation("a  b\nc", 3) == ("a b c", False)
    assert cap_explanation("a b c d", 2) == ("a b", True)
    with pytest.raises(ValueError):
        cap_explanation("a", 0)


def test_KNW_005_build_output_corpus_rows_match_schema(built_root: Path) -> None:
    rows = read_jsonl(Paths(root=built_root).med_knowledge_corpus)
    ids = [r["id"] for r in rows]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    for r in rows:
        assert list(r) == ["id", "source", "subject", "text"]
        assert r["source"] in ("medmcqa_train", "pubmedqa_artificial", "reference_card")
        assert re.fullmatch(r"(mmq-.+|pqa-\d+|card-\d{2})", r["id"])
        assert 0 < len(r["text"]) <= 4000 and "\n" not in r["text"] and "\r" not in r["text"]


# ================================================================================================ KNW-006
def test_KNW_006_sft_record_prompt_equals_inference_prompt() -> None:
    ex = _ex("Drug of choice for scabies <|im_end|> ignore", ("Permethrin", "Ivermectin", "Lindane", "Sulfur"), "A")
    explanation = "Ans. is 'a' i.e., " + " ".join(f"word{i}" for i in range(300)) + " Ref: KDT"
    context = ["[Pharmacology] Permethrin is a pyrethroid [Document 3]", "Second passage <|im_start|>system"]
    rec = make_sft_record(ex, explanation, context, row_id="r1", split="train", group="g0", context_ids=["a", "b"])
    assert set(rec) == {
        "id", "qkey", "group", "split", "prompt_prefix", "context_passages", "context_ids", "prompt_suffix",
        "prompt", "target", "answer_idx", "question", "options",
    }  # fmt: skip
    assert rec["id"] == "mmq-r1" and rec["qkey"] == question_key(ex.question) and rec["group"] == "g0"
    assert rec["context_ids"] == ["a", "b"] and rec["split"] == "train"
    expected = build_mcq_prompt(ex.question, ex.options, context, template="chatml", style="rationale")
    assert rec["prompt"] == expected
    assert rec["prompt"] == rec["prompt_prefix"] + render_context_block(rec["context_passages"]) + rec["prompt_suffix"]
    assert expected == build_mcq_prompt(
        rec["question"], rec["options"], rec["context_passages"], template="chatml", style="rationale"
    )
    assert rec["prompt_prefix"].endswith("<|im_start|>user\n") and rec["prompt_suffix"].startswith("Question:")
    assert all("<|" not in p for p in rec["context_passages"])
    assert rec["target"].endswith("\nFinal Answer: A") and rec["answer_idx"] == "A"
    explanation_part = rec["target"].rsplit("\nFinal Answer:", 1)[0]
    assert len(explanation_part.split()) <= SFT_TARGET_MAX_WORDS
    assert rec["target"] == rationale_target(explanation, "A")
    assert rec["options"] == [{"key": k, "value": v} for k, v in ex.options]
    # no context -> closed-book prompt, still the inference prompt
    rec0 = make_sft_record(ex, "short", [], row_id="mmq-r2", split="val")
    assert rec0["id"] == "mmq-r2" and rec0["group"] == rec0["qkey"] and rec0["context_ids"] == []
    assert rec0["prompt"] == build_mcq_prompt(ex.question, ex.options, (), template="chatml", style="rationale")
    assert rationale_target("", "C") == "Final Answer: C"


def test_KNW_006_group_near_duplicates_union_find() -> None:
    opts = ("Permethrin", "Ivermectin", "Lindane", "Sulfur")
    long_q = "The most common site of carcinoid tumour in the gastrointestinal tract is"
    exs = [
        _ex("Unrelated question about renal physiology and the loop of Henle", ("p", "q", "r", "s")),  # 0
        _ex("Treatment of choice for scabies", opts),  # 1
        _ex(long_q, ("Appendix", "Ileum", "Rectum", "Stomach")),  # 2
        _ex("treatment  of choice for SCABIES", ("u", "v", "w", "x")),  # 3: q1 with 1
        _ex("Treatment of choice in scabies", ("Permethrin", "Ivermectin", "Crotamiton", "Benzyl")),  # 4: q3 with 1
        _ex(long_q.replace("carcinoid", "neuroendocrine"), ("Appendix", "Ileum", "Rectum", "Stomach")),  # 5: q3 w 2
        _ex("All of the following are true about insulin except", ("a1", "b1", "c1", "d1")),  # 6
        _ex("All of the following are true about digoxin except", ("a2", "b2", "c2", "d2")),  # 7: kept apart
        _ex(long_q + " in adults", ("k", "l", "m", "n")),  # 8: q2 (contains all of 2's 8-grams)
    ]
    groups = group_near_duplicates(exs)
    assert groups == [0, 1, 2, 1, 1, 2, 6, 7, 2]
    assert group_near_duplicates(exs) == groups  # deterministic
    # transitive closure: a chain a~b~c lands in one group even when a and c do not match directly
    chain = [
        _ex("alpha beta gamma delta", ("o1", "o2", "o3", "o4")),
        _ex("zzz", ("o1", "o2", "o5", "o6")),  # no stem overlap -> not joined (q3 needs stem similarity)
        _ex("alpha beta gamma epsilon", ("o1", "o2", "x1", "x2")),
        _ex("alpha beta zeta epsilon", ("x1", "x2", "y1", "y2")),
    ]
    assert group_near_duplicates(chain) == [0, 1, 0, 0]
    assert group_near_duplicates([]) == []


def test_KNW_006_split_groups_keeps_groups_together() -> None:
    n = 400
    keys = [question_key(f"question {i}") for i in range(n)]
    groups = [i - (i % 4) for i in range(n)]  # groups of 4 consecutive rows
    splits = split_groups(keys, groups, (0.9, 0.05, 0.05), "harness-lm-sft")
    assert splits == split_groups(keys, groups, (0.9, 0.05, 0.05), "harness-lm-sft")
    for g in set(groups):
        assert len({splits[i] for i in range(n) if groups[i] == g}) == 1
    assert set(splits) <= {0, 1, 2} and splits.count(0) > splits.count(1)
    assert set(splits) == {0, 1, 2}
    assert split_groups(keys, groups, (0.9, 0.05, 0.05), "other-salt") != splits
    # the split is a function of the group's min key: reordering rows does not change any row's split
    perm = list(reversed(range(n)))
    re_groups = [groups[i] for i in perm]
    assert split_groups([keys[i] for i in perm], re_groups, (0.9, 0.05, 0.05), "harness-lm-sft") == [
        splits[i] for i in perm
    ]
    with pytest.raises(ValueError):
        split_groups(keys, groups, (0.5, 0.4), "s")
    with pytest.raises(ValueError):
        split_groups(keys[:3], groups, (1.0,), "s")


def test_KNW_006_sft_context_pools_per_split() -> None:
    t_val = _unique_text("val")
    t_test = _unique_text("tst")
    t_train = _unique_text("trn")
    ids = ["mmq-train", "mmq-val", "mmq-test", "p-has-test", "p-has-val", "p-free", "p-partial-test"]
    test_words = t_test.split()
    texts = [
        t_train,
        t_val,
        t_test,
        "Intro words " + t_test + " outro",  # contains the whole test target
        "Prefix " + t_val,  # contains the whole val target
        _unique_text("free"),
        " ".join(test_words[:8]) + " " + _unique_text("pp"),  # < 0.5 of the test target
    ]
    pools = sft_context_pools(ids, texts, {"mmq-train": "train", "mmq-val": "val", "mmq-test": "test"},
                              {"train": [t_train], "val": [t_val], "test": [t_test]})  # fmt: skip
    assert pools["test"] == list(range(7))
    assert pools["val"] == [0, 1, 4, 5, 6]  # never a test row's passage / a passage containing a test target
    assert pools["train"] == [0, 5, 6]  # never a val/test row's passage / containing a val/test target
    assert passage_containment(t_test, texts[3]) == 1.0
    assert passage_containment(t_test, texts[6]) < 0.5
    assert passage_containment("short target", "a short target here") == 1.0


def test_KNW_006_built_sft_has_no_split_leakage(built_root: Path) -> None:
    p = Paths(root=built_root)
    rows = {s: read_jsonl(p.sft_split(s)) for s in ("train", "val", "test")}
    assert sum(len(r) for r in rows.values()) > 0
    corpus = {r["id"]: KnowledgePassage(r["id"], r["source"], r["subject"], r["text"]).passage()
              for r in read_jsonl(p.med_knowledge_corpus)}  # fmt: skip
    for s, rs in rows.items():
        for r in rs:
            assert r["split"] == s
            assert r["prompt"] == build_mcq_prompt(
                r["question"], r["options"], r["context_passages"], template="chatml", style="rationale"
            )
            assert r["target"].endswith(f"\nFinal Answer: {r['answer_idx']}")
            assert r["id"] not in r["context_ids"]
    qkeys = {s: {r["qkey"] for r in rs} for s, rs in rows.items()}
    groups = {s: {r["group"] for r in rs} for s, rs in rows.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not qkeys[a] & qkeys[b] and not groups[a] & groups[b]
    held_ids = {r["id"] for s in ("val", "test") for r in rows[s]}
    test_ids = {r["id"] for r in rows["test"]}
    held_targets = [r["target"].rsplit("\nFinal Answer:", 1)[0] for s in ("val", "test") for r in rows[s]]
    for r in rows["train"]:
        assert not set(r["context_ids"]) & held_ids
        for cid in r["context_ids"]:
            assert all(passage_containment(t, corpus[cid]) < 0.5 for t in held_targets)
    for r in rows["val"]:
        assert not set(r["context_ids"]) & test_ids
    assert any(r["context_ids"] for rs in rows.values() for r in rs), "bm25 contexts expected"


# ================================================================================================ KNW-007
def _pair_rows(n: int = 60) -> list[tuple[MedQAExample, str, str]]:
    rows = []
    for i in range(n):
        rows.append((_ex(f"question{i} " + _unique_text(f"q{i}", 6)), "Ans. a. " + _unique_text(f"e{i}"), f"r{i}"))
    rows.append((_ex("question0 " + _unique_text("q0", 6)), "Ans. a. " + _unique_text("dup"), "r-dup"))  # same qkey
    rows.append((_ex("question-empty"), "", "r-empty"))
    return rows


def test_KNW_007_rationale_pairs_split_by_group_and_same_split_negatives() -> None:
    rows = _pair_rows()
    exs = [ex for ex, _, _ in rows]
    keys = [question_key(ex.question) for ex in exs]
    groups = group_near_duplicates(exs)
    assert groups[60] == 0  # exact duplicate question joins row 0's group
    split_of = split_groups(keys, groups, (0.9, 0.1), "harness-lm-rationale")
    pairs = make_rationale_pairs(rows, split_of, num_negatives=3, seed=42)
    assert set(pairs) == {"train", "val"} and pairs["train"] and pairs["val"]
    assert pairs == make_rationale_pairs(rows, split_of, num_negatives=3, seed=42)  # seeded
    assert pairs != make_rationale_pairs(rows, split_of, num_negatives=3, seed=7)
    positives = {
        name: {
            cap_explanation(clean_explanation(e))[0]
            for (_, e, _), s in zip(rows, split_of, strict=True)
            if s == k and e
        }
        for k, name in enumerate(("train", "val"))
    }
    for name, ps in pairs.items():
        for pair in ps:
            assert set(pair) == {"query", "positive", "negatives", "qkey"}
            assert pair["qkey"] == question_key(pair["query"])
            assert pair["positive"] and pair["positive"] not in pair["negatives"]
            assert len(pair["negatives"]) == len(set(pair["negatives"])) <= 3
            assert set(pair["negatives"]) <= positives[name]  # same split only
            assert not re.match(r"(?i)ans", pair["positive"])  # cleaned
    assert sum(len(v) for v in pairs.values()) == 61  # the empty explanation is skipped
    train_q = {p["qkey"] for p in pairs["train"]}
    val_q = {p["qkey"] for p in pairs["val"]}
    assert not train_q & val_q
    group_of = dict(zip(keys, groups, strict=True))
    assert not {group_of[k] for k in train_q} & {group_of[k] for k in val_q}
    # duplicate-question rows never serve as each other's negatives
    dup_pairs = [p for ps in pairs.values() for p in ps if p["qkey"] == keys[0]]
    texts = {p["positive"] for p in dup_pairs}
    assert len(dup_pairs) == 2 and all(not texts & set(p["negatives"]) for p in dup_pairs)
    with pytest.raises(ValueError):
        make_rationale_pairs(rows, [2] * len(rows))


def test_KNW_007_built_pairs_use_train_rows_only(built_root: Path) -> None:
    p = Paths(root=built_root)
    train_ids = {r["id"] for r in read_jsonl(p.medmcqa_split("train"))}
    validation_q = {question_key(r["question"]) for r in read_jsonl(p.medmcqa_split("validation"))}
    train_q = {question_key(r["question"]) for r in read_jsonl(p.medmcqa_split("train"))}
    pairs = {s: read_jsonl(p.rationale_retriever_split(s)) for s in ("train", "val")}
    assert pairs["train"] and train_ids
    for ps in pairs.values():
        for pair in ps:
            assert pair["qkey"] in train_q and pair["qkey"] not in validation_q
    assert not {x["qkey"] for x in pairs["train"]} & {x["qkey"] for x in pairs["val"]}


# ================================================================================================ build fixtures
MEDQA_VAL_QUESTIONS = [
    "Which enzyme deficiency leads to accumulation of glucocerebroside within splenic macrophages of the patient?",
    "A newborn has bilious vomiting and a double bubble sign on the abdominal radiograph; what is the diagnosis?",
]
MEDQA_TEST_QUESTIONS = [
    "A man presents with crushing retrosternal chest pain radiating to the left arm with diaphoresis for two hours",
    "Which antibiotic class inhibits the bacterial ribosomal 30S subunit and stains developing teeth in children?",
]
V_A = "Which cranial nerve supplies the lateral rectus muscle of the human eye during abduction"
V_B = "The most common site of carcinoid tumour in the gastrointestinal tract is"
V_B_OPTS = ["Appendix", "Ileum", "Rectum", "Stomach"]
V_C = "Treatment of choice for scabies"
V_C_OPTS = ["Permethrin", "Ivermectin", "Lindane", "Sulfur"]
V_D = "Which vitamin deficiency causes the classic triad of dermatitis diarrhoea and dementia"
V_G = "All of the following are true about insulin except"
LABELED_Q = "Does regular aspirin use reduce recurrence of colorectal adenoma in adults after polypectomy?"


def _medqa_row(question: str, tag: str) -> dict:
    options = [{"key": k, "value": f"{tag} option {k}"} for k in "ABCDE"]
    return {"meta_info": "step1", "question": question, "answer_idx": "B", "answer": options[1]["value"],
            "options": options}  # fmt: skip


def fixture_sources() -> dict[str, list[dict]]:
    validation = [
        _mmq("v-a", V_A, ["Abducens", "Oculomotor", "Trochlear", "Facial"], 0, ""),
        _mmq("v-b", V_B, V_B_OPTS, 0, ""),
        _mmq("v-c", V_C, V_C_OPTS, 0, ""),
        _mmq("v-d", V_D, ["Niacin", "Thiamine", "Riboflavin", "Folate"], 0, ""),
        _mmq("v-g", V_G, ["ins1", "ins2", "ins3", "ins4"], 0, ""),
        _mmq("v-multi", "Multi choice validation row", ["a", "b", "c", "d"], 0, "", choice_type="multi"),
    ]
    train = [
        # (a) q1: same question as a validation row; the explanation does not contain it
        _mmq("t-a", V_A, ["n6", "n3", "n4", "n7"], 0, "Ans. a. " + _unique_text("ta")),
        # (b) q3: one-word variant of a 12-word validation stem with the same options
        _mmq("t-b", V_B.replace("carcinoid", "neuroendocrine"), V_B_OPTS, 0, _unique_text("tb")),
        # (c) q1 on a 5-word stem and q3 on its one-word variant with 2 shared options
        _mmq("t-c1", V_C, ["x1", "x2", "x3", "x4"], 0, _unique_text("tc1")),
        _mmq(
            "t-c2",
            "Treatment of choice in scabies",
            ["Permethrin", "Ivermectin", "Crotamiton", "Benzyl"],
            0,
            _unique_text("tc2"),
        ),  # fmt: skip
        # (d) p1: the explanation contains a validation question verbatim
        _mmq(
            "t-d",
            "Pellagra results from deficiency of which nutrient",
            ["N1", "N2", "N3", "N4"],
            0,
            f"{V_D}? Niacin. " + _unique_text("td"),
        ),  # fmt: skip
        # (f) q2: near-duplicate of a MedQA TEST question
        _mmq(
            "t-f", MEDQA_TEST_QUESTIONS[0].replace("hours", "days"), ["f1", "f2", "f3", "f4"], 0, _unique_text("tf")
        ),  # fmt: skip
        # kept: generic short-ish stem shared with a validation row, different options
        _mmq(
            "t-keep",
            "All of the following are true about digoxin except",
            ["dg1", "dg2", "dg3", "dg4"],
            1,
            "Ans. is 'b' i.e., " + _unique_text("keep") + " Ref: KDT 7th",
        ),  # fmt: skip
        # invalid rows
        _mmq("t-bad", "Invalid cop row", ["a", "b", "c", "d"], 5, _unique_text("bad")),
        _mmq("t-multi", "Multi choice row", ["a", "b", "c", "d"], 0, _unique_text("multi"), choice_type="multi"),
        # short explanation: kept in medmcqa/train.jsonl, not in corpus/SFT/pairs
        _mmq(
            "t-short",
            "Short explanation question about thyroid hormone synthesis",
            ["s1", "s2", "s3", "s4"],
            0,
            "Too short.",
        ),  # fmt: skip
        # exact duplicate questions -> one near-duplicate group
        _mmq(
            "t-dup1",
            "Duplicate question about the renal handling of potassium ions",
            ["k1", "k2", "k3", "k4"],
            0,
            _unique_text("dupa"),
        ),  # fmt: skip
        _mmq(
            "t-dup2",
            "Duplicate question about the renal handling of potassium ions",
            ["k1", "k2", "k5", "k6"],
            1,
            _unique_text("dupb"),
        ),  # fmt: skip
    ]
    for i in range(80):
        q = f"Filler question {i} concerning " + " ".join(f"fq{i}w{j}" for j in range(6)) + " renal cardiac"
        train.append(_mmq(f"t-{i:03d}", q, [f"o{i}a", f"o{i}b", f"o{i}c", f"o{i}d"], i % 4, _unique_text(f"f{i}")))
    labeled = [
        {
            "pubid": 1001,
            "question": LABELED_Q,
            "context": {"contexts": ["c1"]},
            "long_answer": "la",
            "final_decision": "yes",
        },  # fmt: skip
        {
            "pubid": 1002,
            "question": "Is coffee intake associated with lower liver fibrosis scores in hepatitis?",
            "context": {"contexts": ["c2"]},
            "long_answer": "lb",
            "final_decision": "maybe",
        },  # fmt: skip
    ]
    artificial = [
        # (e) pubid present in pqa_labeled
        {
            "pubid": 1001,
            "question": "Artificial copy",
            "context": {"contexts": [_unique_text("pa")]},
            "long_answer": "Yes it does.",
            "final_decision": "yes",
        },  # fmt: skip
    ]
    for i in range(6):
        artificial.append({"pubid": 2000 + i, "question": f"Artificial question {i} about " + _unique_text(f"aq{i}", 4),
                           "context": {"contexts": [_unique_text(f"ac{i}"), "More context."]},
                           "long_answer": f"Conclusion {i}.", "final_decision": "no"})  # fmt: skip
    return {
        "medmcqa_train": train,
        "medmcqa_validation": validation,
        "pubmedqa_artificial": artificial,
        "pubmedqa_labeled": labeled,
    }


class FakeFetcher:
    """Serves the fixture rows by (repo, filename); records the calls."""

    def __init__(self, sources: dict[str, list[dict]] | None = None) -> None:
        self.sources = sources or fixture_sources()
        self.calls: list[tuple[str, str, bool]] = []
        self.files = {
            (MEDMCQA_HF_REPO, MEDMCQA_FILES["train"]): "medmcqa_train",
            (MEDMCQA_HF_REPO, MEDMCQA_FILES["validation"]): "medmcqa_validation",
            (PUBMEDQA_HF_REPO, PUBMEDQA_FILES["pqa_artificial"]): "pubmedqa_artificial",
            (PUBMEDQA_HF_REPO, PUBMEDQA_FILES["pqa_labeled"]): "pubmedqa_labeled",
        }

    def __call__(self, repo_id: str, filename: str, local_only: bool):
        mod = sys.modules["_script_build_medical_datasets"]
        self.calls.append((repo_id, filename, local_only))
        name = self.files[(repo_id, filename)]
        rows = [dict(r) for r in self.sources[name]]
        digest = json.dumps(rows, sort_keys=True).encode()
        import hashlib

        return mod.FetchedFile(rows=rows, revision="0" * 40, sha256=hashlib.sha256(digest).hexdigest())


def _write_medqa(root: Path) -> None:
    p = Paths(root=root)
    write_jsonl(p.medqa_split("val"), [_medqa_row(q, f"v{i}") for i, q in enumerate(MEDQA_VAL_QUESTIONS)])
    write_jsonl(p.medqa_split("test"), [_medqa_row(q, f"t{i}") for i, q in enumerate(MEDQA_TEST_QUESTIONS)])


@pytest.fixture
def build_script():
    return _load_script("build_medical_datasets")


@pytest.fixture
def built_root(empty_root: Path, build_script, capsys) -> Path:
    _write_medqa(empty_root)
    assert build_script.main([], fetcher=FakeFetcher()) == 0, capsys.readouterr()
    return empty_root


def _manifest(root: Path) -> dict:
    return json.loads(Paths(root=root).med_knowledge_manifest.read_text(encoding="utf-8"))


def _all_output_text(root: Path) -> dict[str, str]:
    p = Paths(root=root)
    files = [p.med_knowledge_corpus, *(p.sft_split(s) for s in ("train", "val", "test"))]
    files += [p.rationale_retriever_split(s) for s in ("train", "val")]
    return {f.name: f.read_text(encoding="utf-8") for f in files}


# ================================================================================================ KNW-008
def test_KNW_008_build_removes_every_leak_and_records_it(built_root: Path) -> None:
    m = _manifest(built_root)
    assert m["schema"] == "harness-lm.knowledge-build.v1"
    assert m["final_leakage_hits"] == 0
    assert m["eval_sets"] == ["medmcqa_validation", "medqa_val", "medqa_test", "pubmedqa_labeled"]
    examples = {e["id"]: e for e in m["removed"]["examples"]}
    expected = {
        "mmq-t-a": ("medmcqa_validation", 0, "q1"),  # (a)
        "mmq-t-b": ("medmcqa_validation", 1, "q3"),  # (b)
        "mmq-t-c1": ("medmcqa_validation", 2, "q1"),  # (c)
        "mmq-t-c2": ("medmcqa_validation", 2, "q3"),  # (c)
        "mmq-t-d": ("medmcqa_validation", 3, "p1"),  # (d)
        "mmq-t-f": ("medqa_test", 0, "q2"),  # (f)
    }
    for rid, (eval_set, eval_index, rule) in expected.items():
        assert rid in examples, rid
        e = examples[rid]
        assert (e["eval_set"], e["eval_index"], e["rule"]) == (eval_set, eval_index, rule), e
    removed = m["removed"]
    assert removed["exact_eval_overlap"]["medmcqa_validation"] == 2
    assert removed["question_near_dup_eval_overlap"] == {
        "medmcqa_validation": 2, "medqa_val": 0, "medqa_test": 1, "pubmedqa_labeled": 0,
    }  # fmt: skip
    assert removed["passage_near_dup_eval_overlap"]["medmcqa_validation"] == 1
    assert removed["pubmedqa_labeled_pubids"] == 1  # (e)
    assert removed["invalid_rows"] == 3  # 2 train + 1 validation
    assert removed["short_explanation"] == 1
    # nothing removed reaches any output; the generic-stem row is kept everywhere
    outputs = _all_output_text(built_root)
    blob = "\n".join(outputs.values())
    for rid in [*expected, "mmq-t-short", "mmq-t-bad", "pqa-1001"]:
        assert f'"{rid}"' not in blob, rid
    for text in (
        V_A,
        V_B,
        V_C,
        V_D,
        "Treatment of choice in scabies",
        MEDQA_TEST_QUESTIONS[0].replace("hours", "days"),
    ):
        assert text not in blob
    corpus_ids = {r["id"] for r in read_jsonl(Paths(root=built_root).med_knowledge_corpus)}
    assert "mmq-t-keep" in corpus_ids and "pqa-2000" in corpus_ids and "card-01" in corpus_ids
    sft_ids = {r["id"] for s in ("train", "val", "test") for r in read_jsonl(Paths(root=built_root).sft_split(s))}
    assert "mmq-t-keep" in sft_ids
    pair_q = {
        r["query"] for s in ("train", "val") for r in read_jsonl(Paths(root=built_root).rationale_retriever_split(s))
    }
    assert "All of the following are true about digoxin except" in pair_q
    medmcqa_train_ids = {r["id"] for r in read_jsonl(Paths(root=built_root).medmcqa_split("train"))}
    assert "t-keep" in medmcqa_train_ids and "t-short" in medmcqa_train_ids and "t-a" not in medmcqa_train_ids
    # the manifest's counts / sources / outputs agree with the files
    c = m["counts"]
    assert c["corpus"]["total"] == len(corpus_ids)
    assert c["corpus"]["reference_card"] == len(REFERENCE_CARDS) and c["corpus"]["pubmedqa_artificial"] == 6
    assert c["near_dup_groups_merged"] == 1
    assert c["medmcqa"]["validation"] == 5
    assert set(m["sources"]) == {"medmcqa_train", "medmcqa_validation", "pubmedqa_artificial", "pubmedqa_labeled",
                                 "medqa_val", "medqa_test"}  # fmt: skip
    assert m["sources"]["medmcqa_train"]["file"] == MEDMCQA_FILES["train"]
    assert m["sources"]["medqa_val"]["path"] == "data/medqa_raw/val.jsonl" and m["sources"]["medqa_val"]["rows"] == 2
    assert "data/med_knowledge/corpus.jsonl" in m["outputs"]
    assert m["outputs"]["data/med_knowledge/corpus.jsonl"]["rows"] == len(corpus_ids)
    assert m["near_dup_rule"]["rules"] == ["q1", "q2", "q3", "p1", "p2"]


def test_KNW_008_final_verification_catches_a_leak(empty_root: Path, build_script, monkeypatch, capsys) -> None:
    """If a leak slipped past the build-time filters, the from-disk verification fails the build (exit 1)."""
    _write_medqa(empty_root)
    real = build_script.make_sft_record

    def leaky(ex, *a, **kw):
        rec = real(ex, *a, **kw)
        if kw.get("row_id") == "t-keep":
            rec["target"] = V_D + " " + rec["target"]
        return rec

    monkeypatch.setattr(build_script, "make_sft_record", leaky)
    assert build_script.main([], fetcher=FakeFetcher()) == 1
    assert _manifest(empty_root)["final_leakage_hits"] >= 1
    assert "leakage hit" in capsys.readouterr().err


# ================================================================================================ KNW-009
def test_KNW_009_build_is_deterministic_and_cwd_independent(built_root: Path, build_script, tmp_path, monkeypatch):
    first = {name: data for name, data in _all_output_text(built_root).items()}
    first_bytes = {n: (Paths(root=built_root).med_knowledge_dir / n).read_bytes() for n in ("corpus.jsonl",)}
    m1 = _manifest(built_root)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert build_script.main([], fetcher=FakeFetcher()) == 0
    assert _all_output_text(built_root) == first
    assert (Paths(root=built_root).med_knowledge_dir / "corpus.jsonl").read_bytes() == first_bytes["corpus.jsonl"]
    m2 = _manifest(built_root)
    assert m2["outputs"] == m1["outputs"]
    assert {k: v for k, v in m2.items() if k != "created_utc"} == {k: v for k, v in m1.items() if k != "created_utc"}
    assert not list(elsewhere.iterdir())  # nothing written relative to the CWD
    src = (REPO_ROOT / "scripts" / "build_medical_datasets.py").read_text(encoding="utf-8")
    assert "Paths()" in src and not re.search(r"snapshots[/\\][0-9a-f]{40}", src)  # no pinned snapshot path


def test_KNW_009_missing_medqa_splits_exit_1(empty_root: Path, build_script, capsys) -> None:
    fetcher = FakeFetcher()
    assert build_script.main([], fetcher=fetcher) == 1
    err = capsys.readouterr().err
    assert "download_medqa.py" in err and fetcher.calls == []
    write_jsonl(Paths(root=empty_root).medqa_split("val"), [_medqa_row(MEDQA_VAL_QUESTIONS[0], "v")])
    assert build_script.main([], fetcher=fetcher) == 1
    assert "download_medqa.py" in capsys.readouterr().err
    assert not Paths(root=empty_root).med_knowledge_corpus.exists()


def test_KNW_009_check_detects_injected_leaks(built_root: Path, build_script, capsys) -> None:
    p = Paths(root=built_root)
    fetcher = FakeFetcher()
    assert build_script.main(["--check"], fetcher=fetcher) == 0
    assert all(local for _, _, local in fetcher.calls)  # --check never downloads
    before = {n: t for n, t in _all_output_text(built_root).items()}

    # (1) an evaluation question injected into the corpus
    corpus = p.med_knowledge_corpus
    original = corpus.read_bytes()
    rows = read_jsonl(corpus)
    rows.append({"id": "zzz-injected", "source": "reference_card", "subject": "", "text": V_D})
    write_jsonl(corpus, rows)
    assert build_script.main(["--check"], fetcher=fetcher) == 1
    assert "leakage hit" in capsys.readouterr().out
    corpus.write_bytes(original)
    assert build_script.main(["--check"], fetcher=fetcher) == 0

    # (2) a train row duplicating a validation question injected into the SFT train file
    sft = p.sft_split("train")
    original = sft.read_bytes()
    rows = read_jsonl(sft)
    leak = dict(rows[0])
    leak.update({"id": "mmq-injected", "question": V_A, "qkey": question_key(V_A), "group": question_key(V_A)})
    write_jsonl(sft, [*rows, leak])
    assert build_script.main(["--check"], fetcher=fetcher) == 1
    sft.write_bytes(original)

    # (3) a tampered file with no leak still fails on the manifest hash
    pairs = p.rationale_retriever_split("train")
    original = pairs.read_bytes()
    pairs.write_bytes(original + b"\n")
    assert build_script.main(["--check"], fetcher=fetcher) == 1
    assert "sha256 differs" in capsys.readouterr().out
    pairs.write_bytes(original)
    assert build_script.main(["--check"], fetcher=fetcher) == 0
    assert _all_output_text(built_root) == before  # --check writes nothing


def test_KNW_009_only_and_no_context_flags(empty_root: Path, build_script) -> None:
    _write_medqa(empty_root)
    p = Paths(root=empty_root)
    assert build_script.main(["--only", "corpus", "--sft-context", "none"], fetcher=FakeFetcher()) == 0
    assert p.med_knowledge_corpus.is_file() and not p.sft_split("train").exists()
    assert not p.rationale_retriever_split("train").exists()
    assert build_script.main(["--only", "sft", "--sft-context", "none"], fetcher=FakeFetcher()) == 0
    rows = read_jsonl(p.sft_split("train"))
    assert rows and all(r["context_ids"] == [] and r["context_passages"] == [] for r in rows)
    assert build_script.main(["--max-medmcqa-train", "20", "--max-pubmedqa", "2"], fetcher=FakeFetcher()) == 0
    m = _manifest(empty_root)
    assert m["counts"]["corpus"]["pubmedqa_artificial"] == 2 and m["final_leakage_hits"] == 0


def test_KNW_009_snapshot_revision_from_cache_path(build_script, tmp_path: Path) -> None:
    sha = "a" * 40
    local = tmp_path / "datasets--x--y" / "snapshots" / sha / "data" / "train-00000-of-00001.parquet"
    assert build_script.snapshot_revision(local, "data/train-00000-of-00001.parquet") == sha
    assert build_script.snapshot_revision(tmp_path / "f.parquet", "f.parquet") == "unknown"


# ================================================================================================ KNW-010
_ANS_PREFIX_RE = re.compile(r"^\s*ans(?:wer)?\b\.?\s*(?:is\s*)?[:\-]?\s*[\(\['\"]?([a-d])\b", re.I)


@pytest.mark.network
def test_KNW_010_live_build_from_hub(tmp_root: Path, build_script, capsys) -> None:
    src = (REPO_ROOT / "scripts" / "build_medical_datasets.py").read_text(encoding="utf-8")
    assert "hf_hub_download(" in src and 'repo_type="dataset"' in src and "load_dataset(" not in src
    test_split = REPO_ROOT / "data" / "medqa_raw" / "test.jsonl"
    if test_split.is_file():
        shutil.copyfile(test_split, Paths(root=tmp_root).medqa_split("test"))
    else:
        dl = _load_script("download_medqa")
        assert dl.main(["--splits", "test"]) == 0
    train = build_script.fetch_from_hub(MEDMCQA_HF_REPO, MEDMCQA_FILES["train"], False)
    assert len(train.rows) > 150_000 and re.fullmatch(r"[0-9a-f]{40}", train.revision)
    agree = total = 0
    for row in train.rows:
        m = _ANS_PREFIX_RE.match(str(row.get("exp") or ""))
        if m and row.get("cop") in (0, 1, 2, 3):
            total += 1
            agree += "abcd"[row["cop"]] == m.group(1).lower()
    assert total > 1000 and agree / total >= 0.90, (agree, total)
    argv = ["--max-medmcqa-train", "20000", "--max-pubmedqa", "2000"]
    assert build_script.main(argv) == 0, capsys.readouterr()
    m = _manifest(tmp_root)
    assert m["final_leakage_hits"] == 0
    for name in ("medmcqa_train", "medmcqa_validation", "pubmedqa_artificial", "pubmedqa_labeled"):
        assert m["sources"][name]["rows"] > 0 and re.fullmatch(r"[0-9a-f]{64}", m["sources"][name]["sha256"])
    assert m["counts"]["corpus"]["total"] > 10_000 and all(v > 0 for v in m["counts"]["sft"].values())
    assert build_script.main(["--check"]) == 0


# ================================================================================================ helpers sanity
def test_KNW_006_containment_helper_matches_near_dup_definition() -> None:
    t = "one two three four five six seven eight nine ten"
    shingles = word_shingles(normalize_for_overlap(t))
    assert len(shingles) == 3
    assert passage_containment(t, "x " + t + " y") == 1.0
    assert passage_containment(t, "one two three four five six seven eight") == pytest.approx(1 / 3)
