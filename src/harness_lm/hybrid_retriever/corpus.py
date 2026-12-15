"""Offline corpus loaders and compact MedQA passage formatting within edge token budgets."""

from __future__ import annotations

import json
import re
from pathlib import Path

from harness_lm.contracts import EdgeError, EdgeRuntimeError, ErrorCode

DEMO_DOCUMENTS: list[str] = [
    "Vector search and dense retrieval use neural representations to locate relevant materials.",
    "Contrastive learning matches positive examples together while pushing negative examples away.",
    "ONNX models are optimized for edge devices and mobile phones, maximizing inference speed.",
    "Dynamic quantization converts weights to INT8 to save model size and memory usage.",
    "MS MARCO is a passage retrieval dataset based on real queries from Microsoft Bing search.",
    "Cooking recipes usually involve fresh ingredients, cooking times, and step-by-step instructions.",
    "Organic farming avoids synthetic fertilizers and pesticides to grow crops naturally.",
    "Artificial intelligence is transforming industries through automated reasoning and deep neural nets.",
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def format_medqa_compact_passage(item: dict, max_stem_chars: int = 240) -> str:
    """Format a MedQA record into a compact knowledge entry averaging <= 120 tokens."""
    question = " ".join(str(item.get("question", "")).split())
    answer = " ".join(str(item.get("answer", "")).split())
    if not question and not answer:
        return ""

    if len(question) <= max_stem_chars:
        stem = question
    else:
        sentences = _SENTENCE_SPLIT_RE.split(question)
        first = sentences[0] if sentences else question[:max_stem_chars]
        last = sentences[-1] if len(sentences) > 1 else ""
        if last and last != first and (len(first) + len(last) + 5) <= max_stem_chars:
            stem = f"{first} ... {last}"
        elif last and last != first:
            budget_first = max(60, max_stem_chars - len(last) - 5)
            stem = f"{first[:budget_first].rstrip()} ... {last}"
        else:
            stem = question[:max_stem_chars].rstrip() + "..."

    return f"Clinical Fact: {stem} | Correct Answer: {answer}"


def load_corpus_documents(
    corpus_id: str,
    project_root: Path,
    compact_medqa: bool = True,
    max_docs: int | None = None,
) -> list[str]:
    """Load offline document corpus by canonical ID (`demo` or `medqa_val`)."""
    if corpus_id == "demo":
        docs = list(DEMO_DOCUMENTS)
        return docs[:max_docs] if max_docs is not None else docs

    if corpus_id in ("medqa_val", "medqa_qa"):
        val_path = project_root / "data" / "medqa_raw" / "val.jsonl"
        if not val_path.exists():
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ASSET_MISSING,
                    component="hybrid-retriever",
                    message=f"MedQA corpus file not found at '{val_path}'.",
                    recoverable=False,
                    details={"corpus_id": corpus_id, "path": str(val_path)},
                )
            )

        passages: list[str] = []
        with val_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                if compact_medqa:
                    passages.append(format_medqa_compact_passage(item))
                else:
                    passages.append(f"Clinical Case: {item['question']} | Correct Answer: {item['answer']}")
                if max_docs is not None and len(passages) >= max_docs:
                    break
        return passages

    if corpus_id == "med_knowledge":
        knowledge_path = project_root / "data" / "med_knowledge_corpus.jsonl"
        if not knowledge_path.exists():
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ASSET_MISSING,
                    component="hybrid-retriever",
                    message=f"Curated medical knowledge corpus not found at '{knowledge_path}'.",
                    recoverable=False,
                    details={"corpus_id": corpus_id, "path": str(knowledge_path)},
                )
            )
        passages_ref: list[str] = []
        with knowledge_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                txt = " ".join(str(item.get("text", "")).split())
                if txt:
                    passages_ref.append(txt)
                if max_docs is not None and len(passages_ref) >= max_docs:
                    break
        return passages_ref

    raise EdgeRuntimeError(
        EdgeError(
            code=ErrorCode.VALIDATION_ERROR,
            component="hybrid-retriever",
            message=f"Unknown corpus_id '{corpus_id}'. Expected 'demo', 'medqa_val', or 'med_knowledge'.",
            details={"corpus_id": corpus_id},
        )
    )
