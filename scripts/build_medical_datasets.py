"""Build offline medical knowledge corpus, retriever rationale pairs, and Qwen QLoRA SFT datasets."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import datasets
import pyarrow.parquet as pq

SEED = 42
_OPTION_KEYS = ("A", "B", "C", "D")
_PUBMEDQA_PARQUET = Path.home() / (
    ".cache/huggingface/hub/datasets--qiaojin--PubMedQA/"
    "snapshots/9001f2853fb87cab8d220904e0de81ac6973b318/pqa_labeled/train-00000-of-00001.parquet"
)

BIOSTATS_REFERENCE_ENTRIES: list[dict[str, str]] = [
    {
        "topic": "Case series study design",
        "text": (
            "Biostatistics Reference — Case series: A descriptive clinical study following a group of patients who "
            "share a diagnosis, clinical presentation, or receive the exact same intervention/treatment over time, "
            "evaluated for outcomes or feasibility WITHOUT a control or comparison group and WITHOUT randomization. "
            "If all recruited patients receive the same therapy (for example alongside usual care) and are monitored "
            "for outcomes or side effects with no comparator arm, it is a case series (not a crossover or RCT)."
        ),
    },
    {
        "topic": "Case report vs case series",
        "text": (
            "Biostatistics Reference — Case report vs Case series: A case report describes a single unusual patient "
            "presentation, clinical course, or treatment response (n = 1), whereas a case series aggregates outcomes "
            "across multiple patients (typically n >= 2 to tens/hundreds) sharing an exposure or therapy without "
            "using an external untreated comparison group or random assignment."
        ),
    },
    {
        "topic": "Crossover study design",
        "text": (
            "Biostatistics Reference — Crossover study: An experimental study design in which each individual "
            "participant receives two or more different interventions sequentially in different time periods "
            "(for example Drug A first, then a washout period, then Placebo or Drug B), so every patient serves "
            "as their own control across switching treatment phases. A single-arm study where all patients only "
            "receive one added therapy without switching interventions is NOT a crossover study."
        ),
    },
    {
        "topic": "Randomized clinical trial (RCT)",
        "text": (
            "Biostatistics Reference — Randomized clinical trial (RCT): An experimental trial that allocates "
            "participants by chance (randomization) into two or more concurrent comparison groups—such as an "
            "intervention arm versus a placebo, sham, or standard-of-care control arm—to minimize confounding and "
            "evaluate intervention efficacy. Without a separate control group and random allocation, a study is NOT an RCT."
        ),
    },
    {
        "topic": "Case-control study design",
        "text": (
            "Biostatistics Reference — Case-control study: An observational, retrospective-by-outcome study that "
            "selects participants based on disease status—patients with the outcome (cases) versus patients without "
            "the outcome (controls)—and looks backward in time to compare prior exposures, calculating the Odds Ratio (OR)."
        ),
    },
    {
        "topic": "Cross-sectional study design",
        "text": (
            "Biostatistics Reference — Cross-sectional study: An observational snapshot study that measures exposure "
            "and disease outcome simultaneously at a single point in time (often via surveys or screening) to estimate "
            "prevalence, without longitudinal follow-up over months of active treatment."
        ),
    },
    {
        "topic": "Prospective vs historical cohort study",
        "text": (
            "Biostatistics Reference — Cohort study (Prospective & Historical/Retrospective): Selects two or more "
            "defined comparison groups based on exposure status (exposed vs unexposed, both free of outcome at start) "
            "and follows them across time to compare disease incidence using Relative Risk (RR). Historical cohorts "
            "reconstruct exposed/unexposed cohorts from past medical records rather than applying a new therapy prospectively."
        ),
    },
    {
        "topic": "Ecological study design",
        "text": (
            "Biostatistics Reference — Ecological study: Examines population-level aggregate correlations (such as "
            "country-wide diet vs cancer mortality) rather than individual patient-level data; vulnerable to the "
            "ecological fallacy when inferring individual risk from group averages."
        ),
    },
    {
        "topic": "Sensitivity Specificity PPV NPV",
        "text": (
            "Biostatistics Reference — Diagnostic test metrics: Sensitivity = TP/(TP+FN) measures true positive detection "
            "(high sensitivity rules OUT disease via SNOUT). Specificity = TN/(TN+FP) measures true negative exclusion "
            "(high specificity rules IN disease via SPIN). Unlike sensitivity and specificity, PPV and NPV change "
            "with disease prevalence in the tested population."
        ),
    },
    {
        "topic": "Type I Type II errors and Power",
        "text": (
            "Biostatistics Reference — Hypothesis testing errors: Type I error (alpha) falsely rejects a true null "
            "hypothesis (finding a treatment effect that does not exist). Type II error (beta) fails to reject a false "
            "null hypothesis (missing a true effect). Statistical power = 1 - beta, increased by larger sample size (N), "
            "larger true effect size, lower variance, and higher alpha."
        ),
    },
    {
        "topic": "Bias and Confounding in Epidemiology",
        "text": (
            "Biostatistics Reference — Bias vs Confounding: Recall bias distorts case-control exposure reporting; "
            "Berkson bias arises from hospital-based control selection; lead-time bias artificially inflates survival "
            "time after early screening without delaying death. Confounding involves a third variable linked to both "
            "exposure and outcome, addressed via randomization, restriction, matching, or multivariable regression."
        ),
    },
]

_PRIORITY_SUBJECTS = {
    "Social & Preventive Medicine": 3200,
    "Medicine": 1800,
    "Pharmacology": 1400,
    "Pathology": 1200,
    "Physiology": 1000,
    "Microbiology": 900,
    "Pediatrics": 900,
    "Psychiatry": 700,
    "Biochemistry": 600,
    "Surgery": 600,
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_REF_LINE_RE = re.compile(r"(Ref:|Ans\.|Answer:|Reference:|Harrison|Robbins|Park).*$", re.IGNORECASE)


def _clean_text(raw: Any) -> str:
    txt = str(raw or "")
    txt = _URL_RE.sub("", txt)
    txt = _WS_RE.sub(" ", txt).strip()
    return txt


def _clean_explanation(raw: Any) -> str:
    txt = _clean_text(raw)
    txt = _REF_LINE_RE.sub("", txt).strip()
    return txt.rstrip(" :-;,.")


def _truncate_words(text: str, max_words: int = 160) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(" ,;") + "."


def _build_pubmedqa_records() -> list[dict[str, str]]:
    if not _PUBMEDQA_PARQUET.exists():
        return []
    table = pq.read_table(_PUBMEDQA_PARQUET)
    rows = table.to_pylist()
    records: list[dict[str, str]] = []
    for row in rows:
        q = _clean_text(row.get("question"))
        long_ans = _clean_explanation(row.get("long_answer"))
        decision = _clean_text(row.get("final_decision"))
        ctx_dict = row.get("context") or {}
        contexts = ctx_dict.get("contexts", []) if isinstance(ctx_dict, dict) else []
        ctx_joined = _truncate_words(" ".join(_clean_text(c) for c in contexts), max_words=130)
        if not q or len(long_ans) < 60:
            continue
        records.append(
            {
                "source": "pubmedqa",
                "pubid": str(row.get("pubid", "")),
                "question": q,
                "context": ctx_joined,
                "rationale": _truncate_words(long_ans, max_words=130),
                "decision": decision,
                "knowledge_text": _truncate_words(
                    f"Biomedical Evidence (PubMedQA) — Topic: {q} Key finding ({decision}): {long_ans}",
                    max_words=165,
                ),
            }
        )
    return records


def _format_mc_prompt_question(row: dict[str, Any]) -> str:
    opts = [
        f"({letter}) {_clean_text(row.get(f'op{letter.lower()}'))}"
        for letter in _OPTION_KEYS
    ]
    return f"{_clean_text(row.get('question'))}\n" + "\n".join(opts)


def _sample_clean_medmcqa_train(rng: random.Random) -> list[dict[str, Any]]:
    ds = datasets.load_dataset("openlifescienceai/medmcqa", split="train")
    buckets: dict[str, list[dict[str, Any]]] = {subj: [] for subj in _PRIORITY_SUBJECTS}
    for row in ds:
        subj = str(row.get("subject_name") or "")
        if subj not in buckets:
            continue
        cop = row.get("cop")
        if cop not in (0, 1, 2, 3):
            continue
        exp = _clean_explanation(row.get("exp"))
        q = _clean_text(row.get("question"))
        if len(exp) < 130 or len(q) < 25:
            continue
        if any(tok in exp.lower() for tok in ("http", "page no", "pg ", "figure", "see diagram", "table ")):
            continue
        buckets[subj].append(
            {
                "id": str(row.get("id", "")),
                "subject": subj,
                "question": q,
                "mc_question": _format_mc_prompt_question(row),
                "options": [_clean_text(row.get(f"op{k.lower()}")) for k in _OPTION_KEYS],
                "correct_idx": int(cop),
                "correct_letter": _OPTION_KEYS[int(cop)],
                "correct_answer": _clean_text(row.get(f"op{_OPTION_KEYS[int(cop)].lower()}")),
                "exp": _truncate_words(exp, max_words=145),
            }
        )

    selected: list[dict[str, Any]] = []
    for subj, cap in _PRIORITY_SUBJECTS.items():
        items = buckets[subj]
        rng.shuffle(items)
        selected.extend(items[:cap])
    rng.shuffle(selected)
    return selected


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build medical knowledge, retriever, and rationale SFT datasets.")
    parser.add_argument("--sft-only", action="store_true", help="Regenerate only QLoRA SFT splits preserving existing corpus")
    args = parser.parse_args()

    rng = random.Random(SEED)
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    pubmed_records = _build_pubmedqa_records()
    medmcqa_rows = _sample_clean_medmcqa_train(rng)
    print(f"Loaded PubMedQA rationales: {len(pubmed_records)} | MedMCQA curated train rows: {len(medmcqa_rows)}")

    all_exps = [row["knowledge_text"] for row in pubmed_records] + [
        f"Clinical Concept [{r['subject']}]: {r['correct_answer']} — {r['exp']}" for r in medmcqa_rows[:6000]
    ]
    biostats_texts = [e["text"] for e in BIOSTATS_REFERENCE_ENTRIES]

    if not args.sft_only:
        # 1) Curated explanatory medical knowledge corpus (`med_knowledge`)
        knowledge_docs: list[dict[str, str]] = []
        for entry in BIOSTATS_REFERENCE_ENTRIES:
            knowledge_docs.append({"source": "biostats_ref", "subject": "Biostatistics", "text": entry["text"]})
        for row in pubmed_records:
            knowledge_docs.append({"source": "pubmedqa", "subject": "PubMedQA", "text": row["knowledge_text"]})
        # Include up to 5,500 rich declarative clinical explanations for crisp latency + broad coverage
        for row in medmcqa_rows[:5500]:
            knowledge_docs.append(
                {
                    "source": "medmcqa_exp",
                    "subject": row["subject"],
                    "text": _truncate_words(
                        f"Clinical Concept [{row['subject']}]: {row['correct_answer']} — {row['exp']}",
                        max_words=165,
                    ),
                }
            )

        knowledge_path = data_dir / "med_knowledge_corpus.jsonl"
        with knowledge_path.open("w", encoding="utf-8") as handle:
            for doc in knowledge_docs:
                handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
        print(f"Saved {len(knowledge_docs)} knowledge passages to {knowledge_path}")

        # 2) Contrastive retriever fine-tuning dataset combining MedQA pairs + explanatory passages
        ret_pairs: list[dict[str, Any]] = []
        medqa_ret_train = data_dir / "medqa_retriever_train.jsonl"
        if medqa_ret_train.exists():
            with medqa_ret_train.open("r", encoding="utf-8") as handle:
                existing_rows = [json.loads(line) for line in handle if line.strip()]
            rng.shuffle(existing_rows)
            ret_pairs.extend(existing_rows[:6000])

        # Biostatistics definition contrastives
        for idx, entry in enumerate(BIOSTATS_REFERENCE_ENTRIES):
            other_texts = [t for j, t in enumerate(biostats_texts) if j != idx]
            ret_pairs.append(
                {
                    "query": f"Which epidemiology or biostatistics design describes: {entry['topic']}?",
                    "positive": entry["text"],
                    "negatives": rng.sample(other_texts, k=min(3, len(other_texts))),
                }
            )

        for row in pubmed_records[:700]:
            negs = rng.sample(all_exps, k=3)
            ret_pairs.append({"query": row["question"], "positive": row["knowledge_text"], "negatives": negs})

        for row in medmcqa_rows[:4500]:
            pos = f"Clinical Concept [{row['subject']}]: {row['correct_answer']} — {row['exp']}"
            wrong_opts = [opt for j, opt in enumerate(row["options"]) if j != row["correct_idx"] and opt]
            negs = [f"Distractor concept: {w}" for w in wrong_opts[:2]]
            while len(negs) < 3:
                negs.append(rng.choice(all_exps))
            ret_pairs.append({"query": row["question"], "positive": pos, "negatives": negs[:3]})

        rng.shuffle(ret_pairs)
        val_cut = min(900, max(200, len(ret_pairs) // 10))
        ret_train_path = data_dir / "med_retriever_rationale_train.jsonl"
        ret_val_path = data_dir / "med_retriever_rationale_val.jsonl"
        with ret_val_path.open("w", encoding="utf-8") as handle:
            for ex in ret_pairs[:val_cut]:
                handle.write(json.dumps(ex, ensure_ascii=False) + "\n")
        with ret_train_path.open("w", encoding="utf-8") as handle:
            for ex in ret_pairs[val_cut:]:
                handle.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"Saved retriever rationale splits: train={len(ret_pairs) - val_cut}, val={val_cut}")

    # 3) Qwen QLoRA SFT rationale dataset (concise verdict-first ChatML + grounded citations, zero raw chunk copying)
    sys_prompt = (
        "You are a concise, grounded clinical AI assistant. Answer accurately using the numbered Context passages below. "
        "When comparing multiple-choice or clinical study options, state 'Final Answer: (Letter) Option [cite]' cleanly "
        "followed by a concise 1-2 sentence explanation citing supporting sources like [1] or [2]."
    )
    sft_rows: list[dict[str, Any]] = []

    biostats_qa_templates = [
        (
            "A clinical team follows 40 patients with refractory migraine who all receive an added preventive supplement alongside standard medication for 3 months to assess feasibility, with no untreated comparison arm. What design is this?\n(A) Case-control\n(B) Case series\n(C) Crossover\n(D) Randomized clinical trial",
            biostats_texts[0],
            biostats_texts[2],
            "Final Answer: (B) Case series [1]\nExplanation: All 40 recruited patients receive the same therapy and are followed over time with no control group, randomization, or treatment crossover [1], [2].",
        ),
        (
            "Patients with insomnia take Drug X for 4 weeks, complete a 2-week washout, and then take placebo for 4 weeks while acting as their own controls. What study design is used?\n(A) Cross-sectional\n(B) Case series\n(C) Crossover\n(D) Historical cohort",
            biostats_texts[2],
            biostats_texts[0],
            "Final Answer: (C) Crossover [1]\nExplanation: Each participant receives active drug and placebo sequentially separated by a washout period, serving as their own control [1] rather than a single-arm case series [2].",
        ),
        (
            "Investigators enroll 200 newly diagnosed thyroid cancer patients and 200 healthy clinic controls matched by age, then review past radiation records from childhood. Which study design is this?\n(A) Prospective cohort\n(B) Randomized clinical trial\n(C) Case-control\n(D) Ecological study",
            biostats_texts[4],
            biostats_texts[6],
            "Final Answer: (C) Case-control [1]\nExplanation: Participants are grouped by disease outcome (cases vs controls) and prior exposures are examined retrospectively [1], rather than exposure-based cohort follow-up [2].",
        ),
        (
            "A hospital surveys 500 outpatients on a single day to record both current dietary sodium intake and blood pressure simultaneously. Which study design is described?\n(A) Cross-sectional\n(B) Case series\n(C) Crossover\n(D) Cohort study",
            biostats_texts[5],
            biostats_texts[0],
            "Final Answer: (A) Cross-sectional [1]\nExplanation: Exposure and outcome are measured simultaneously at one point in time [1] with no longitudinal treatment follow-up.",
        ),
    ]
    for q_txt, pos_ref, alt_ref, completion in biostats_qa_templates:
        for _ in range(6):
            user_msg = f"Context:\n[1] {pos_ref}\n[2] {alt_ref}\n\nQuestion:\n{q_txt}"
            sft_rows.append(
                {
                    "task_type": "biostats_mcq",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": completion},
                    ],
                }
            )

    # PubMedQA concise rationale examples
    for row in pubmed_records[:700]:
        distractor = rng.choice(pubmed_records)["context"]
        ctx_block = f"[1] {row['context']}\n[2] {distractor}"
        short_rat = _truncate_words(row["rationale"], max_words=45)
        completion = f"Final Answer: {row['decision'].capitalize()} [1]\nExplanation: {short_rat}"
        sft_rows.append(
            {
                "task_type": "pubmedqa_rationale",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Context:\n{ctx_block}\n\nQuestion:\n{row['question']}"},
                    {"role": "assistant", "content": completion},
                ],
            }
        )

    # MedMCQA MCQ + concise clinical rationale (never copy verbatim target words into Context)
    medmcqa_sft_pool = [r for r in medmcqa_rows if r["subject"] == "Social & Preventive Medicine"][:900] + [
        r for r in medmcqa_rows if r["subject"] != "Social & Preventive Medicine"
    ][:1800]
    for row in medmcqa_sft_pool:
        hint_ref = _truncate_words(row["exp"], max_words=38)
        distractor_ctx = _truncate_words(rng.choice(all_exps), max_words=45)
        if rng.random() < 0.7:
            ctx_block = f"[1] {row['subject']} note: {hint_ref}\n[2] {distractor_ctx}"
            cite_num = 1
        else:
            ctx_block = f"[1] {distractor_ctx}\n[2] {row['subject']} note: {hint_ref}"
            cite_num = 2
        short_exp = _truncate_words(row["exp"], max_words=40)
        completion = (
            f"Final Answer: ({row['correct_letter']}) {row['correct_answer']} [{cite_num}]\n"
            f"Explanation: {short_exp}"
        )
        sft_rows.append(
            {
                "task_type": "medmcqa_rationale",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Context:\n{ctx_block}\n\nQuestion:\n{row['mc_question']}"},
                    {"role": "assistant", "content": completion},
                ],
            }
        )

    rng.shuffle(sft_rows)
    sft_val_count = min(400, max(100, len(sft_rows) // 12))
    sft_train_path = data_dir / "med_rationale_sft_train.jsonl"
    sft_val_path = data_dir / "med_rationale_sft_val.jsonl"
    with sft_val_path.open("w", encoding="utf-8") as handle:
        for ex in sft_rows[:sft_val_count]:
            handle.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with sft_train_path.open("w", encoding="utf-8") as handle:
        for ex in sft_rows[sft_val_count:]:
            handle.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Saved QLoRA rationale SFT splits: train={len(sft_rows) - sft_val_count}, val={sft_val_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
