"""Medical knowledge data: MedMCQA / PubMedQA parsing, explanation cleanup, reference cards, corpus + SFT + pairs.

Pure (stdlib, `config`, `data`, `prompts`). Every function here is deterministic; the build script
(`scripts/build_medical_datasets.py`) only fetches files, wires these functions together and writes outputs.
Contracts: context/02 section 5; schemas: context/03 sections 3.1, 3.3, 4; rules: context/04 sections 2.2-2.7.

Leakage-relevant pieces:
- `group_near_duplicates` joins rule-Q near-duplicate rows (04 section 2.3) by union-find so that
  `split_groups` can keep every member of a group in one split (04 section 2.7 steps 1-2).
- `sft_context_pools` computes which corpus passages each SFT split may draw its context from (step 3).
- `make_rationale_pairs` draws negatives only from rows of the same split (step 4).
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from harness_lm.config import (
    NEAR_DUP_MIN_SHARED_OPTIONS,
    NEAR_DUP_STEM_JACCARD,
    NEAR_DUP_THRESHOLD,
    SFT_TARGET_MAX_WORDS,
    SHORT_STEM_WORDS,
)
from harness_lm.data import (
    DataError,
    MedQAExample,
    contains_phrase,
    normalize_for_overlap,
    option_set,
    question_key,
    word_shingles,
)
from harness_lm.prompts import build_mcq_prompt_parts, neutralize_untrusted, render_context_block

__all__ = [
    "MEDMCQA_LETTERS",
    "MIN_EXPLANATION_WORDS",
    "PASSAGE_MAX_CHARS",
    "RATIONALE_FRACTIONS",
    "RATIONALE_SALT",
    "REFERENCE_CARDS",
    "REFERENCE_CARD_SUBJECT",
    "SFT_FRACTIONS",
    "SFT_SALT",
    "KnowledgePassage",
    "PassageSource",
    "cap_explanation",
    "clean_explanation",
    "dedup_passages",
    "group_near_duplicates",
    "make_rationale_pairs",
    "make_sft_record",
    "medmcqa_passages",
    "parse_medmcqa_row",
    "parse_pubmedqa_row",
    "passage_containment",
    "pubmedqa_passages",
    "rationale_target",
    "reference_card_passages",
    "sft_context_pools",
    "split_groups",
]

MEDMCQA_LETTERS = "ABCD"
MIN_EXPLANATION_WORDS = 12  # medmcqa_passages default (02 section 5)
PASSAGE_MAX_CHARS = 4000  # corpus.jsonl text limit (03 section 3.1)
SFT_SALT = "harness-lm-sft"
SFT_FRACTIONS = (0.90, 0.05, 0.05)  # train / val / test, by near-duplicate group (04 section 2.7)
RATIONALE_SALT = "harness-lm-rationale"
RATIONALE_FRACTIONS = (0.90, 0.10)  # train / val
REFERENCE_CARD_SUBJECT = "Biostatistics"

PassageSource = Literal["medmcqa_train", "pubmedqa_artificial", "reference_card"]

# ------------------------------------------------------------------------------------------------ reference cards
# Generic textbook definitions written independently of any evaluation item (04 section 2.6): no vignette, no
# question, no option list, no answer letter. The order is part of the contract: card ids are "card-<nn>" by
# 1-based position, so new cards are appended, never inserted.
REFERENCE_CARDS: tuple[str, ...] = (
    "Case report and case series: a case report describes the presentation, course or treatment response of a "
    "single patient; a case series describes a group of patients who share a diagnosis or an exposure or receive "
    "the same treatment, followed over time without a comparison group and without randomisation.",
    "Cross-sectional study: an observational design that measures exposure and outcome at the same point in time "
    "in a defined population; it estimates prevalence and associations but cannot establish the temporal order of "
    "exposure and disease.",
    "Case-control study: an observational design that selects participants by outcome status (cases with the "
    "disease, controls without it) and compares their past exposures; the measure of association is the odds "
    "ratio, and the design suits rare diseases.",
    "Cohort study: an observational design that selects participants by exposure status, all free of the outcome "
    "at the start, and follows them over time to compare incidence; it yields incidence and relative risk. A "
    "prospective cohort is followed forward from the present, a historical (retrospective) cohort is reconstructed "
    "from existing records.",
    "Randomised controlled trial: an experimental design that allocates participants by chance to two or more "
    "concurrent groups, such as an intervention and a placebo or standard-care control; randomisation balances "
    "known and unknown confounders, and blinding reduces measurement and performance bias.",
    "Crossover trial: an experimental design in which every participant receives two or more interventions in "
    "sequence, usually separated by a washout period, so that each participant serves as his or her own control.",
    "Ecological study: a design that compares aggregate exposure and outcome data between populations or groups "
    "rather than individuals; inferring individual-level risk from group-level correlations is the ecological "
    "fallacy.",
    "Sensitivity and specificity: sensitivity = true positives / (true positives + false negatives), the "
    "proportion of people with the disease who test positive; specificity = true negatives / (true negatives + "
    "false positives), the proportion of people without the disease who test negative. Both are properties of "
    "the test and do not depend on prevalence.",
    "Predictive values: positive predictive value = true positives / all positive results, negative predictive "
    "value = true negatives / all negative results. Positive predictive value rises and negative predictive "
    "value falls as the prevalence of the disease in the tested population increases.",
    "Likelihood ratios: the positive likelihood ratio = sensitivity / (1 - specificity) and the negative "
    "likelihood ratio = (1 - sensitivity) / specificity. Post-test odds = pre-test odds x likelihood ratio.",
    "Incidence and prevalence: incidence is the number of new cases during a period divided by the population "
    "at risk; prevalence is the number of existing cases at a point in time divided by the total population. "
    "In a steady state, prevalence is approximately incidence x average duration of disease.",
    "Relative risk and attributable risk: relative risk = incidence in the exposed / incidence in the unexposed; "
    "attributable risk (risk difference) = incidence in the exposed - incidence in the unexposed; attributable "
    "risk percent = attributable risk / incidence in the exposed.",
    "Odds ratio: the odds of exposure among cases divided by the odds of exposure among controls, (a x d) / "
    "(b x c) in a two-by-two table; it approximates the relative risk when the outcome is rare.",
    "Absolute risk reduction and number needed to treat: absolute risk reduction = event rate in the control "
    "group - event rate in the treated group; number needed to treat = 1 / absolute risk reduction; number "
    "needed to harm = 1 / absolute risk increase.",
    "Confidence interval: a range of values computed from sample data that, over repeated sampling, contains the "
    "true population parameter with the stated frequency (for example 95%); an interval for a ratio measure "
    "that excludes 1, or for a difference that excludes 0, is statistically significant at the matching level.",
    "P-value: the probability, assuming the null hypothesis is true, of obtaining a result at least as extreme "
    "as the one observed; a p-value below the chosen significance level (alpha) leads to rejection of the null "
    "hypothesis. It is not the probability that the null hypothesis is true.",
    "Type I and type II errors and power: a type I error (alpha) rejects a true null hypothesis; a type II error "
    "(beta) fails to reject a false null hypothesis; statistical power = 1 - beta and increases with sample "
    "size, effect size and alpha, and decreases with greater variability.",
    "Selection bias: a systematic error from how participants are selected or retained, so that the study "
    "sample is not representative of the target population; examples are Berkson bias in hospital-based "
    "controls, loss to follow-up and the healthy worker effect.",
    "Information and recall bias: systematic errors in measuring exposure or outcome; recall bias arises when "
    "cases remember past exposures differently from controls, and observer bias when assessors aware of "
    "exposure status measure outcomes differently.",
    "Lead-time and length-time bias: lead-time bias is an apparent survival gain from earlier diagnosis by "
    "screening without a change in the time of death; length-time bias arises because screening detects slowly "
    "progressing disease more often than rapidly progressing disease.",
    "Confounding: distortion of an exposure-outcome association by a third factor that is associated with the "
    "exposure and independently causes the outcome; it is controlled by randomisation, restriction, matching, "
    "stratification or multivariable adjustment.",
    "Effect modification: the size of an association between an exposure and an outcome differs across levels "
    "of a third variable; unlike confounding it is a real biological or clinical difference that is reported "
    "separately for each stratum rather than adjusted away.",
    "Measures of central tendency and spread: the mean is the arithmetic average, the median the middle value "
    "and the mode the most frequent value; in a positively skewed distribution mean > median > mode. The "
    "standard deviation describes variability of observations, the standard error (standard deviation / square "
    "root of n) the precision of the sample mean.",
    "Levels of prevention: primary prevention prevents disease before it occurs (for example vaccination), "
    "secondary prevention detects disease early in an asymptomatic phase (screening), tertiary prevention "
    "reduces complications and disability of established disease, and quaternary prevention protects patients "
    "from overmedicalisation.",
)


# ------------------------------------------------------------------------------------------------ passages
@dataclass(frozen=True)
class KnowledgePassage:
    """One row of `data/med_knowledge/corpus.jsonl` (03 section 3.1)."""

    id: str
    source: PassageSource
    subject: str
    text: str

    def passage(self) -> str:
        """The indexed text: `"[subject] text"` when the passage has a subject, else `text`."""
        return f"[{self.subject}] {self.text}" if self.subject else self.text

    def as_row(self) -> dict[str, str]:
        """The exact corpus.jsonl row `{"id", "source", "subject", "text"}`."""
        return {"id": self.id, "source": self.source, "subject": self.subject, "text": self.text}


def _collapse(text: str) -> str:
    return " ".join(str(text).split())


def _cap_chars(text: str, max_chars: int = PASSAGE_MAX_CHARS) -> str:
    """Whitespace-collapsed `text` cut at a word boundary to at most `max_chars` characters."""
    text = _collapse(text)
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars + 1]
    space = cut.rfind(" ")
    return (cut[:space] if space > 0 else text[:max_chars]).rstrip()


# ------------------------------------------------------------------------------------------------ MedMCQA
def _cell(value: object) -> str:
    return "" if value is None else str(value)


def parse_medmcqa_row(row: Mapping, where: str = "") -> tuple[MedQAExample, str, str]:
    """Validate one raw MedMCQA row; returns `(example, raw explanation, row id)`.

    Options A-D come from `opa..opd`, `answer_idx = "ABCD"[cop]`, `meta_info = subject_name`. Raises
    `DataError("<where>: <problem>")` for a missing id, an empty question, `choice_type != "single"`, `cop` not an
    integer in 0..3, an empty option or options that are not distinct (casefolded, whitespace-collapsed).
    """
    prefix = f"{where}: " if where else ""

    def fail(problem: str) -> DataError:
        return DataError(prefix + problem)

    if not isinstance(row, Mapping):
        raise fail(f"expected a mapping, got {type(row).__name__}")
    row_id = _cell(row.get("id")).strip()
    if not row_id:
        raise fail("missing row id")
    question = _cell(row.get("question")).strip()
    if not question:
        raise fail("empty question")
    choice_type = _cell(row.get("choice_type")).strip().lower()
    if choice_type != "single":
        raise fail(f"choice_type {row.get('choice_type')!r} is not 'single'")
    cop = row.get("cop")
    if isinstance(cop, bool) or cop is None:
        raise fail(f"cop {cop!r} is not an integer in 0..3")
    try:
        cop_int = int(cop)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        raise fail(f"cop {cop!r} is not an integer in 0..3") from None
    if cop_int != cop or not 0 <= cop_int <= 3:
        raise fail(f"cop {cop!r} is not an integer in 0..3")
    values: list[str] = []
    for letter in MEDMCQA_LETTERS:
        value = _cell(row.get(f"op{letter.lower()}")).strip()
        if not value:
            raise fail(f"option {letter} is empty")
        values.append(value)
    normalised = [_collapse(v).casefold() for v in values]
    if len(set(normalised)) != len(normalised):
        raise fail(f"options are not distinct: {values}")
    example = MedQAExample(
        question=question,
        answer=values[cop_int],
        answer_idx=MEDMCQA_LETTERS[cop_int],
        options=tuple(zip(MEDMCQA_LETTERS, values, strict=True)),
        meta_info=_cell(row.get("subject_name")).strip(),
    )
    return example, _cell(row.get("exp")), row_id


# ------------------------------------------------------------------------------------------------ explanation cleanup
_REF_LINE_RE = re.compile(r"^(?:ref(?:erence)?s?\b\s*[:.\-]|source\s*:)", re.IGNORECASE)
_REF_TAIL_RE = re.compile(r"\s*[\(\[]?\bref(?:erence)?s?\b\s*[:.\-].*$", re.IGNORECASE)
_ANSWER_KEY_RE = re.compile(
    r"^\s*ans(?:wer)?\b\.?\s*(?:is\s*)?[:\-]?\s*[\(\['\"]?[a-d][\)\]'\"]?\s*(?:,?\s*i\.?\s?e\.?\s*,?)?\s*",
    re.IGNORECASE,
)


def clean_explanation(raw: str) -> str:
    """Clean a raw MedMCQA explanation (04 section 2.5, rules applied in order); idempotent on realistic input.

    1. normalise newlines, strip each line, drop empty lines; 2. drop whole reference/source lines; 3. delete a
    trailing "Ref:/Reference./Refs-" segment of each line (the spec names the last line; see below); 4. delete one leading answer-key prefix
    ("Ans. is 'c' i.e., "); 5. join with single spaces. Book or author names in prose are never removed.
    """
    text = _cell(raw).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    lines = [line for line in lines if not _REF_LINE_RE.match(line)]
    # Rule 3 names the last line; it is applied to every line because the lines are joined in step 5 and a
    # second pass would otherwise cut a mid-text "Ref:" segment of an earlier line (cleanup must be idempotent).
    lines = [_REF_TAIL_RE.sub("", line).strip() for line in lines]
    lines = [line for line in lines if line]
    joined = "\n".join(lines)
    joined = _ANSWER_KEY_RE.sub("", joined, count=1)
    return " ".join(joined.split())


# ------------------------------------------------------------------------------------------------ PubMedQA
def parse_pubmedqa_row(row: Mapping, where: str = "") -> tuple[str, str, str]:
    """`(pubid, question, passage)` of one PubMedQA `pqa_artificial` row.

    passage = `" ".join(contexts) + " " + long_answer`, whitespace-collapsed. Only for `pqa_artificial`: the
    `long_answer` states the answer, so `pqa_labeled` rows are never parsed with this function (04 section 1).
    Raises `DataError` for a missing pubid, an empty question or an empty passage.
    """
    prefix = f"{where}: " if where else ""
    if not isinstance(row, Mapping):
        raise DataError(f"{prefix}expected a mapping, got {type(row).__name__}")
    pubid = _cell(row.get("pubid")).strip()
    if not pubid:
        raise DataError(f"{prefix}missing pubid")
    question = _collapse(_cell(row.get("question")))
    if not question:
        raise DataError(f"{prefix}empty question (pubid {pubid})")
    context = row.get("context")
    contexts: object = context.get("contexts") if isinstance(context, Mapping) else context
    if contexts is None:
        parts: list[str] = []
    elif isinstance(contexts, str):
        parts = [contexts]
    else:
        parts = [_cell(c) for c in contexts]  # type: ignore[union-attr]  # list / numpy array of strings
    passage = _collapse(" ".join(parts) + " " + _cell(row.get("long_answer")))
    if not passage:
        raise DataError(f"{prefix}empty passage (pubid {pubid})")
    return pubid, question, passage


# ------------------------------------------------------------------------------------------------ corpus assembly
def medmcqa_passages(
    rows: Iterable[tuple[MedQAExample, str, str]], min_words: int = MIN_EXPLANATION_WORDS
) -> list[KnowledgePassage]:
    """Corpus passages `mmq-<id>` from cleaned explanations; explanations with < `min_words` words are dropped."""
    out: list[KnowledgePassage] = []
    for example, explanation, row_id in rows:
        text = clean_explanation(explanation)
        if len(text.split()) < min_words:
            continue
        out.append(
            KnowledgePassage(
                id=f"mmq-{row_id}", source="medmcqa_train", subject=example.meta_info, text=_cap_chars(text)
            )
        )
    return out


def pubmedqa_passages(rows: Iterable[tuple[str, str, str]], exclude_pubids: Collection[str]) -> list[KnowledgePassage]:
    """Corpus passages `pqa-<pubid>` from parsed `pqa_artificial` rows; every pubid in `exclude_pubids` (the
    `pqa_labeled` evaluation set) is dropped."""
    excluded = {str(p) for p in exclude_pubids}
    out: list[KnowledgePassage] = []
    for pubid, _question, passage in rows:
        if str(pubid) in excluded:
            continue
        text = _cap_chars(passage)
        if text:
            out.append(KnowledgePassage(id=f"pqa-{pubid}", source="pubmedqa_artificial", subject="", text=text))
    return out


def reference_card_passages() -> list[KnowledgePassage]:
    """`REFERENCE_CARDS` as passages with stable ids `card-01`, `card-02`, ... (1-based position)."""
    return [
        KnowledgePassage(
            id=f"card-{i:02d}", source="reference_card", subject=REFERENCE_CARD_SUBJECT, text=_cap_chars(t)
        )
        for i, t in enumerate(REFERENCE_CARDS, start=1)
    ]


def dedup_passages(passages: Sequence[KnowledgePassage]) -> tuple[list[KnowledgePassage], int]:
    """Exact dedup on `" ".join(normalize_for_overlap(text))`; first occurrence wins; `(kept, removed_count)`."""
    seen: set[str] = set()
    kept: list[KnowledgePassage] = []
    for p in passages:
        norm = " ".join(normalize_for_overlap(p.text))
        if norm in seen:
            continue
        seen.add(norm)
        kept.append(p)
    return kept, len(passages) - len(kept)


# ------------------------------------------------------------------------------------------------ SFT targets
def cap_explanation(explanation: str, max_words: int = SFT_TARGET_MAX_WORDS) -> tuple[str, bool]:
    """`(explanation cut at a word boundary to <= max_words words, truncated?)`; whitespace is collapsed."""
    if max_words < 1:
        raise ValueError("max_words must be >= 1.")
    words = _cell(explanation).split()
    if len(words) <= max_words:
        return " ".join(words), False
    return " ".join(words[:max_words]), True


def rationale_target(explanation: str, answer_idx: str, max_words: int = SFT_TARGET_MAX_WORDS) -> str:
    """SFT target: capped cleaned explanation + `"\\nFinal Answer: <answer_idx>"` (no end token; the trainer adds it).

    With an empty explanation the target is the "Final Answer" line alone.
    """
    capped = cap_explanation(clean_explanation(explanation), max_words)[0]
    final = f"Final Answer: {answer_idx}"
    return f"{capped}\n{final}" if capped else final


# ------------------------------------------------------------------------------------------------ near-dup groups
def _needed_shared(total: int, fraction: float) -> int:
    """Smallest n with n / total >= fraction (exact for the float comparison used by the rules)."""
    need = max(0, math.ceil(fraction * total))
    while need > 0 and (need - 1) / total >= fraction:
        need -= 1
    while need <= total and need / total < fraction:
        need += 1
    return need


def _prefix_index(sets: Sequence[frozenset[str]], need_of: Sequence[int]) -> dict[str, list[int]]:
    """Prefix-filter index: item i is posted under its `len - need + 1` globally rarest tokens.

    Any item sharing >= need tokens with item i shares at least one of those (pigeonhole), so candidates found
    through this index are complete; they are then verified exactly.
    """
    df: Counter[str] = Counter()
    for s in sets:
        df.update(s)
    index: dict[str, list[int]] = {}
    for i, s in enumerate(sets):
        need = need_of[i]
        if not s or need <= 0 or need > len(s):
            continue
        for tok in sorted(s, key=lambda t: (df[t], t))[: len(s) - need + 1]:
            index.setdefault(tok, []).append(i)
    return index


def _rule_q_pairs(examples: Sequence[MedQAExample]) -> Iterator[tuple[int, int]]:
    """All `(c, e)` with c != e and example c a rule-Q near-duplicate of example e (04 section 2.3).

    Same clause arithmetic as `data.NearDupIndex.question_hit`, but every match is reported (not only the lowest),
    which union-find needs.
    """
    words = [tuple(normalize_for_overlap(ex.question)) for ex in examples]
    word_sets = [frozenset(w) for w in words]
    shingles = [word_shingles(w) if len(w) >= SHORT_STEM_WORDS else frozenset() for w in words]
    options = [option_set(ex.options) for ex in examples]
    by_key: dict[str, list[int]] = {}
    for i, ex in enumerate(examples):
        by_key.setdefault(question_key(ex.question), []).append(i)
    for members in by_key.values():  # q1
        for c in members:
            for e in members:
                if c != e:
                    yield c, e
    sh_index = _prefix_index(shingles, [_needed_shared(len(s), NEAR_DUP_THRESHOLD) if s else 0 for s in shingles])
    opt_index = _prefix_index(options, [NEAR_DUP_MIN_SHARED_OPTIONS] * len(options))
    for c in range(len(examples)):
        if shingles[c]:  # q2 (candidate side needs >= 8 words to share any 8-gram)
            cands = {e for sh in shingles[c] for e in sh_index.get(sh, ()) if e != c}
            for e in sorted(cands):
                if len(shingles[e] & shingles[c]) / len(shingles[e]) >= NEAR_DUP_THRESHOLD:
                    yield c, e
        if len(options[c]) >= NEAR_DUP_MIN_SHARED_OPTIONS:  # q3
            cands = {e for o in options[c] for e in opt_index.get(o, ()) if e != c}
            for e in sorted(cands):
                if len(options[e] & options[c]) < NEAR_DUP_MIN_SHARED_OPTIONS:
                    continue
                union = word_sets[e] | word_sets[c]
                jaccard = len(word_sets[e] & word_sets[c]) / len(union) if union else 0.0
                if jaccard >= NEAR_DUP_STEM_JACCARD or contains_phrase(words[e], words[c]):
                    yield c, e


def group_near_duplicates(examples: Sequence[MedQAExample]) -> list[int]:
    """Group id per example (= smallest member index) of the union-find closure of rule Q among `examples`.

    Exact `question_key` duplicates are the simplest case. Deterministic: depends only on the examples' order.
    """
    parent = list(range(len(examples)))

    def find(i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    for c, e in _rule_q_pairs(examples):
        rc, re_ = find(c), find(e)
        if rc != re_:
            lo, hi = min(rc, re_), max(rc, re_)
            parent[hi] = lo  # the smaller index is always the root -> root == smallest member
    return [find(i) for i in range(len(examples))]


def split_groups(keys: Sequence[str], groups: Sequence[int], fractions: Sequence[float], salt: str) -> list[int]:
    """Split index per row; every member of a group gets the split of `sha256(salt:min key of the group)`.

    `fractions` (each >= 0, sum 1) are consecutive buckets of the hash's uniform value in [0, 1).
    """
    if len(keys) != len(groups):
        raise ValueError("keys and groups must have the same length.")
    if not fractions or any(f < 0 for f in fractions) or not math.isclose(sum(fractions), 1.0, abs_tol=1e-9):
        raise ValueError(f"fractions must be non-negative and sum to 1, got {tuple(fractions)}.")
    min_key: dict[int, str] = {}
    for key, group in zip(keys, groups, strict=True):
        if group not in min_key or key < min_key[group]:
            min_key[group] = key
    bounds: list[float] = []
    acc = 0.0
    for f in fractions:
        acc += f
        bounds.append(acc)
    split_of_group: dict[int, int] = {}
    for group, key in min_key.items():
        digest = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
        u = int(digest[:16], 16) / float(1 << 64)
        split_of_group[group] = next((i for i, b in enumerate(bounds) if u < b), len(fractions) - 1)
    return [split_of_group[g] for g in groups]


# ------------------------------------------------------------------------------------------------ SFT records
def make_sft_record(
    ex: MedQAExample,
    explanation: str,
    context: Sequence[str],
    *,
    row_id: str,
    split: str,
    group: str | None = None,
    context_ids: Sequence[str] = (),
) -> dict:
    """One SFT row (03 section 4, exact keys) in the inference prompt format (chatml, rationale style).

    `row_id` is the MedMCQA id (`id` = `"mmq-<row_id>"`); `group` = min qkey of the row's near-duplicate group
    (defaults to the row's own qkey); `context_ids` name the passages in `context` (same order).
    """
    if context_ids and len(context_ids) != len(context):
        raise ValueError("context_ids must name every context passage.")
    passages = [neutralize_untrusted(p) for p in context]
    parts = build_mcq_prompt_parts(ex.question, ex.options, passages, template="chatml", style="rationale")
    qkey = question_key(ex.question)
    return {
        "id": row_id if str(row_id).startswith("mmq-") else f"mmq-{row_id}",
        "qkey": qkey,
        "group": group if group is not None else qkey,
        "split": split,
        "prompt_prefix": parts.prefix,
        "context_passages": passages,
        "context_ids": list(context_ids),
        "prompt_suffix": parts.suffix,
        "prompt": parts.prefix + render_context_block(passages) + parts.suffix,
        "target": rationale_target(explanation, ex.answer_idx),
        "answer_idx": ex.answer_idx,
        "question": ex.question,
        "options": ex.options_dicts(),
    }


# ------------------------------------------------------------------------------------------------ rationale pairs
class _NegativePicker:
    """Accepts candidate rows as negatives for row `i`: other question key, unseen normalised text, up to `k`."""

    def __init__(self, i: int, keys: Sequence[str], norms: Sequence[str], k: int) -> None:
        self.i, self.keys, self.norms, self.k = i, keys, norms, k
        self.seen = {norms[i]}
        self.chosen: list[int] = []

    @property
    def full(self) -> bool:
        return len(self.chosen) >= self.k

    def take(self, candidates: Iterable[int]) -> None:
        for j in candidates:
            if self.full:
                return
            if j == self.i or self.keys[j] == self.keys[self.i] or self.norms[j] in self.seen:
                continue
            self.seen.add(self.norms[j])
            self.chosen.append(j)


def make_rationale_pairs(
    rows: Sequence[tuple[MedQAExample, str, str]], split_of: Sequence[int], num_negatives: int = 3, seed: int = 42
) -> dict[str, list[dict]]:
    """Rationale retriever pairs from MedMCQA TRAIN rows, `{"train": [...], "val": [...]}` (03 section 2).

    `split_of[i]` is 0 (train) or 1 (val), from `split_groups(..., RATIONALE_FRACTIONS, RATIONALE_SALT)`. Each pair
    is `{"query", "positive", "negatives", "qkey"}`; positive = capped cleaned explanation; negatives = capped
    cleaned explanations of OTHER rows of the SAME split (different question key, different normalised text,
    never the positive), sampled with an RNG seeded by `(seed, qkey, row id)`. Rows with an empty explanation
    are skipped.
    """
    if len(rows) != len(split_of):
        raise ValueError("rows and split_of must have the same length.")
    if num_negatives < 0:
        raise ValueError("num_negatives must be >= 0.")
    names = ("train", "val")
    positives: list[str] = []
    norms: list[str] = []
    keys: list[str] = []
    pools: dict[int, list[int]] = {0: [], 1: []}
    for i, ((ex, explanation, _rid), s) in enumerate(zip(rows, split_of, strict=True)):
        if s not in (0, 1):
            raise ValueError(f"split_of[{i}] = {s!r}; expected 0 (train) or 1 (val).")
        positive = cap_explanation(clean_explanation(explanation))[0]
        positives.append(positive)
        norms.append(" ".join(normalize_for_overlap(positive)))
        keys.append(question_key(ex.question))
        if positive:
            pools[s].append(i)
    out: dict[str, list[dict]] = {name: [] for name in names}
    for i, ((ex, _explanation, row_id), s) in enumerate(zip(rows, split_of, strict=True)):
        if not positives[i]:
            continue
        pool = pools[s]
        rng = random.Random(f"{seed}:{keys[i]}:{row_id}")
        first = rng.sample(pool, min(len(pool), 4 * num_negatives + 8)) if num_negatives else []
        accept = _NegativePicker(i, keys, norms, num_negatives)
        accept.take(first)
        if not accept.full:
            drawn = set(first)
            rest = [j for j in pool if j not in drawn]
            rng.shuffle(rest)
            accept.take(rest)
        negatives = [positives[j] for j in accept.chosen]
        out[names[s]].append({"query": ex.question, "positive": positives[i], "negatives": negatives, "qkey": keys[i]})
    return out


# ------------------------------------------------------------------------------------------------ SFT context pools
def passage_containment(target: str, passage: str) -> float:
    """Fraction of `target`'s word 8-grams that occur in `passage` (04 section 2.3 containment).

    A target shorter than 8 words has no 8-grams: it counts as 1.0 when it occurs contiguously in the passage.
    """
    t_words = normalize_for_overlap(target)
    t_sh = word_shingles(t_words)
    p_words = normalize_for_overlap(passage)
    if not t_sh:
        return 1.0 if contains_phrase(t_words, p_words) else 0.0
    return len(t_sh & word_shingles(p_words)) / len(t_sh)


class _TargetIndex:
    """8-gram inverted index over targets: which targets does a passage contain with containment >= 0.5?"""

    def __init__(self, targets: Sequence[str]) -> None:
        self._sizes: list[int] = []
        self._short: list[tuple[str, ...]] = []
        self._by_shingle: dict[str, list[int]] = {}
        for i, t in enumerate(targets):
            words = normalize_for_overlap(t)
            sh = word_shingles(words)
            self._sizes.append(len(sh))
            if sh:
                for s in sh:
                    self._by_shingle.setdefault(s, []).append(i)
            elif words:
                self._short.append(tuple(words))

    def contains_any(self, passage: str) -> bool:
        words = normalize_for_overlap(passage)
        counts: Counter[int] = Counter()
        for s in word_shingles(words):
            ids = self._by_shingle.get(s)
            if ids:
                counts.update(ids)
        if any(n / self._sizes[i] >= NEAR_DUP_THRESHOLD for i, n in counts.items()):
            return True
        return any(contains_phrase(t, words) for t in self._short)


def sft_context_pools(
    passage_ids: Sequence[str],
    passage_texts: Sequence[str],
    row_split: Mapping[str, str],
    targets_by_split: Mapping[str, Sequence[str]],
) -> dict[str, list[int]]:
    """Allowed corpus passage indices per SFT split (04 section 2.7 step 3).

    `row_split` maps the passage id of an SFT row's own passage (`mmq-<id>`) to that row's split; `targets_by_split`
    holds each split's targets (explanations). `train` may use passages that are not a `val`/`test` row's passage
    and contain < 0.5 of every `val`/`test` target; `val` may use passages that are not a `test` row's passage and
    contain < 0.5 of every `test` target; `test` may use every passage. The per-row exclusions (own passage, own
    target) are applied when a row's context is chosen.
    """
    if len(passage_ids) != len(passage_texts):
        raise ValueError("passage_ids and passage_texts must have the same length.")
    test_index = _TargetIndex(list(targets_by_split.get("test", ())))
    val_index = _TargetIndex(list(targets_by_split.get("val", ())))
    pools: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i, (pid, text) in enumerate(zip(passage_ids, passage_texts, strict=True)):
        owner = row_split.get(pid)
        pools["test"].append(i)
        if owner == "test" or test_index.contains_any(text):
            continue
        pools["val"].append(i)
        if owner == "val" or val_index.contains_any(text):
            continue
        pools["train"].append(i)
    return pools
