"""Offline comparison benchmark evaluating baseline Phi-2 vs Qwen2.5-1.5B QLoRA + curated knowledge RAG."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

# Guard Windows arrow.dll init before torch imports
import datasets
import pandas  # noqa: F401
import psutil
import pyarrow  # noqa: F401

from harness_lm.contracts import RagQueryRequest, RetrieveRequest
from harness_lm.offline_asset_manager.config import enforce_offline_env
from harness_lm.rag_orchestrator import RagOrchestrator

enforce_offline_env()

_OPTION_LETTERS = ("A", "B", "C", "D")
_ANSWER_LETTER_RE = re.compile(
    r"(?:final\s+answer\s*[:\-]?\s*|\banswer\s*[:\-]?\s*|^\s*)\(?([A-F])\)?(?=[\s\.\)\:\-,]|$)",
    re.IGNORECASE | re.MULTILINE,
)
_FALLBACK_LETTER_RE = re.compile(r"\(([A-F])\)")

ACUPUNCTURE_CASE = {
    "id": "USER_ACUPUNCTURE_CASESERIES",
    "query": (
        "A study is designed to evaluate the feasibility of acupuncture in children with chronic headaches. "
        "Sixty children with chronic headaches are recruited for the study. In addition to their usual therapy, "
        "all children are treated with acupuncture three times a week for 2 months. Which of the following "
        "best describes this study design?\n"
        "(A) Case-control\n"
        "(B) Case series\n"
        "(C) Crossover\n"
        "(D) Cross-sectional\n"
        "(E) Historical cohort\n"
        "(F) Randomized clinical trial"
    ),
    "expected_letter": "B",
    "expected_label": "Case series",
}


def extract_predicted_letter(text: str) -> str | None:
    """Extract predicted multiple-choice option letter `(A)-(F)` cleanly."""
    clean = text.strip()
    match = _ANSWER_LETTER_RE.search(clean)
    if match:
        return match.group(1).upper()
    paren_matches = _FALLBACK_LETTER_RE.findall(clean)
    if paren_matches:
        return paren_matches[-1].upper()
    return None


def load_heldout_medmcqa_eval(max_items: int = 20) -> list[dict[str, str]]:
    """Load untouched MedMCQA validation items prioritizing Social & Preventive Medicine."""
    ds = datasets.load_dataset("openlifescienceai/medmcqa", split="validation")
    rows: list[dict[str, str]] = []
    spm_rows: list[dict[str, str]] = []
    other_rows: list[dict[str, str]] = []
    for row in ds:
        cop = row.get("cop")
        if cop not in (0, 1, 2, 3):
            continue
        q = " ".join(str(row.get("question", "")).split())
        opts = "\n".join(
            f"({letter}) {' '.join(str(row.get(f'op{letter.lower()}', '')).split())}"
            for letter in _OPTION_LETTERS
        )
        item = {
            "id": str(row.get("id", "")),
            "subject": str(row.get("subject_name", "")),
            "query": f"{q}\n{opts}",
            "expected_letter": _OPTION_LETTERS[int(cop)],
            "expected_label": " ".join(str(row.get(f"op{_OPTION_LETTERS[int(cop)].lower()}", "")).split()),
        }
        if item["subject"] == "Social & Preventive Medicine":
            spm_rows.append(item)
        else:
            other_rows.append(item)

    half = max(1, max_items // 2)
    rows.extend(spm_rows[:half])
    rows.extend(other_rows[: max_items - len(rows)])
    return rows


def evaluate_configuration(
    label: str,
    model_id: str,
    corpus_id: str,
    eval_cases: list[dict[str, str]],
    use_reranker: bool = False,
    retriever_variant: str = "medqa_ft_int8",
) -> dict[str, Any]:
    """Run deterministic offline RAG evaluation for one model + corpus pair."""
    orch = RagOrchestrator.from_default_config(
        preload_corpora=(corpus_id,) if retriever_variant == "medqa_ft_int8" else (),
        model_id=model_id,
    )
    correct = 0
    cited = 0
    results: list[dict[str, Any]] = []
    t_suite = time.perf_counter()

    try:
        all_cases = [ACUPUNCTURE_CASE, *eval_cases]
        for case in all_cases:
            req = RagQueryRequest(
                query=case["query"],
                retrieval=RetrieveRequest(
                    query=case["query"],
                    corpus_id=corpus_id,
                    retriever_variant=retriever_variant,  # type: ignore[arg-type]
                    mode="hybrid",
                    top_k=10 if use_reranker else 5,
                    use_reranker=use_reranker,
                    reranker_top_n=3,
                ),
                max_output_tokens=180,
                temperature=0.0,
                abstain_on_low_confidence=False,
                stream=False,
            )
            resp = orch.query(req)
            pred = extract_predicted_letter(resp.answer)
            is_correct = pred == case["expected_letter"] or (
                case["expected_label"].lower() in resp.answer.lower()
            )
            if is_correct:
                correct += 1
            if resp.citations:
                cited += 1
            results.append(
                {
                    "id": case["id"],
                    "expected": case["expected_letter"],
                    "predicted": pred,
                    "correct": is_correct,
                    "retrieval_ms": round(resp.latency.retrieval_ms, 2),
                    "tokens_per_sec": round(resp.latency.tokens_per_sec, 2),
                    "answer_preview": resp.answer.replace("\n", " ")[:180],
                }
            )
    finally:
        rss_mb = round(float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0), 2)
        orch.close()

    total_cases = 1 + len(eval_cases)
    acupuncture_res = results[0]
    heldout_correct = sum(1 for r in results[1:] if r["correct"])
    return {
        "label": label,
        "model_id": model_id,
        "corpus_id": corpus_id,
        "use_reranker": use_reranker,
        "acupuncture_correct": acupuncture_res["correct"],
        "acupuncture_predicted": acupuncture_res["predicted"],
        "acupuncture_answer": acupuncture_res["answer_preview"],
        "heldout_correct": heldout_correct,
        "heldout_total": len(eval_cases),
        "heldout_accuracy_pct": round(100.0 * heldout_correct / max(1, len(eval_cases)), 2),
        "overall_accuracy_pct": round(100.0 * correct / max(1, total_cases), 2),
        "citation_rate_pct": round(100.0 * cited / max(1, total_cases), 2),
        "rss_mb": rss_mb,
        "elapsed_sec": round(time.perf_counter() - t_suite, 2),
        "samples": results[:6],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs improved clinical RAG offline.")
    parser.add_argument("--max-heldout", type=int, default=16)
    parser.add_argument("--out", default="results/clinical_improvement_eval.json")
    parser.add_argument("--include-qwen", action="store_true")
    args = parser.parse_args()

    heldout = load_heldout_medmcqa_eval(args.max_heldout)
    reports: list[dict[str, Any]] = []
    for cfg_args in [
        ("baseline_phi2_medqa_val", "phi2_q4", "medqa_val", False, "medqa_ft_int8"),
        ("phi2_med_knowledge_rerank", "phi2_q4", "med_knowledge", True, "medqa_ft_int8"),
        *(
            [("qwen25_15b_med_qlora_rationale_rerank", "qwen25_15b_med_q4", "med_knowledge", True, "med_rationale_int8")]
            if args.include_qwen
            else []
        ),
    ]:
        rep = evaluate_configuration(cfg_args[0], cfg_args[1], cfg_args[2], heldout, use_reranker=cfg_args[3], retriever_variant=cfg_args[4])
        reports.append(rep)
        print(
            f"[{rep['label']}] acupuncture={rep['acupuncture_predicted']} (ok={rep['acupuncture_correct']}) | "
            f"heldout={rep['heldout_correct']}/{rep['heldout_total']} ({rep['heldout_accuracy_pct']}%) | "
            f"rss={rep['rss_mb']} MB",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"Saved report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
