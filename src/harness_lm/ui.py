"""Pure HTML render helpers for the Streamlit dashboard (``app.py``).

Every piece of untrusted text (corpus text, user text, model output) reaches HTML only through
:func:`esc`, which HTML-escapes it and neutralises the Markdown/LaTeX triggers ``$`` and ``*``.
Each block helper returns ONE complete HTML string so wrappers such as ``<div class="card">`` really
wrap their content when rendered by a single ``st.markdown`` call.

This module is pure (stdlib only). The Streamlit module is passed into :func:`render_html` and
:func:`render_css` as a parameter, so ``unsafe_allow_html`` lives only here (boundary rule B5).
"""

from __future__ import annotations

import hashlib
import html
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "APP_CSS",
    "answer_block_html",
    "corpus_cache_key",
    "esc",
    "header_html",
    "index_name",
    "latency_badge_html",
    "passages_block_html",
    "render_css",
    "render_html",
    "result_card_html",
    "results_block_html",
]

APP_CSS = """
<style>
    html, body, [class*="css"] {
        font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }
    .main { background-color: #0E1117; color: #E6E8EE; }
    .title-text {
        font-size: 2.6rem;
        font-weight: 700;
        color: #FF6B4B;
        margin-bottom: 0.4rem;
    }
    .subtitle-text { font-size: 1.05rem; color: #8A92A6; margin-bottom: 1.5rem; }
    .card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        margin-bottom: 1rem;
    }
    .latency-badge {
        font-size: 0.9rem;
        font-weight: 600;
        color: #10B981;
        background: rgba(16, 185, 129, 0.12);
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        display: inline-block;
        margin-bottom: 0.8rem;
    }
    .latency-badge-slow { color: #EF4444; background: rgba(239, 68, 68, 0.12); }
    .result-item {
        border-left: 3px solid #FF4B4B;
        padding-left: 10px;
        margin-bottom: 12px;
        font-size: 0.92rem;
    }
    .score-text { font-size: 0.78rem; color: #8A92A6; }
    .passage-item { font-size: 0.84rem; color: #8A92A6; margin-bottom: 6px; }
    .answer-text { margin-top: 6px; }
    .card hr { border-color: rgba(255, 255, 255, 0.08); }
</style>
"""

_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9-]")


def esc(text: Any) -> str:
    """Escape ``text`` for safe inclusion in HTML rendered through Markdown.

    Applies ``html.escape(str(text), quote=True)`` and then replaces ``$`` with ``&#36;`` and ``*`` with
    ``&#42;`` so Streamlit's Markdown/LaTeX parser does not reformat it. ``_`` is left unchanged.
    """
    return html.escape(str(text), quote=True).replace("$", "&#36;").replace("*", "&#42;")


def _num(item: Mapping[str, Any], key: str) -> float:
    value = item.get(key, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def result_card_html(rank: int, item: Mapping[str, Any]) -> str:
    """Return one result item: escaped ``item['text']`` plus its score line.

    Score line: ``Rank r | Score x.xxxx | Cosine x.xxxx | BM25 x.xx`` and ``| Rerank x.xxx`` when the item
    has a ``rerank_score``. Missing numeric fields are shown as 0.
    """
    score_line = (
        f"Rank {int(rank)} | Score {_num(item, 'score'):.4f} | Cosine {_num(item, 'semantic_score'):.4f}"
        f" | BM25 {_num(item, 'bm25_score'):.2f}"
    )
    if item.get("rerank_score") is not None:
        score_line += f" | Rerank {_num(item, 'rerank_score'):.3f}"
    return f'<div class="result-item">{esc(item.get("text", ""))}<br><span class="score-text">{score_line}</span></div>'


def results_block_html(results: Sequence[Mapping[str, Any]], empty_text: str = "No matching documents found.") -> str:
    """Return ONE HTML string ``<div class="card">…</div>`` holding every result card (ranks from 1).

    An empty ``results`` gives a card containing the escaped ``empty_text``.
    """
    if not results:
        return f'<div class="card"><div class="score-text">{esc(empty_text)}</div></div>'
    body = "".join(result_card_html(rank, item) for rank, item in enumerate(results, 1))
    return f'<div class="card">{body}</div>'


def passages_block_html(passages: Sequence[str]) -> str:
    """Return ONE HTML card listing the escaped context passages used for generation."""
    if not passages:
        items = '<div class="passage-item">No context passages.</div>'
    else:
        items = "".join(f'<div class="passage-item">&bull; {esc(p)}</div>' for p in passages)
    return f'<div class="card"><strong>Context Passages Used:</strong>{items}</div>'


def answer_block_html(answer: str) -> str:
    """Return ONE HTML card with the escaped model answer; newlines become ``<br>``."""
    text = esc(answer).replace("\r\n", "\n").replace("\n", "<br>")
    return f'<div class="card"><strong>Generated Answer:</strong><div class="answer-text">{text}</div></div>'


def latency_badge_html(label: str, ms: float, slow: bool = False) -> str:
    """Return a latency badge ``<div class="latency-badge[ latency-badge-slow]">label: 12.34 ms</div>``."""
    cls = "latency-badge latency-badge-slow" if slow else "latency-badge"
    return f'<div class="{cls}">{esc(label)}: {float(ms):.2f} ms</div>'


def header_html(title: str, subtitle: str = "") -> str:
    """Return the escaped dashboard title (and optional subtitle) as one HTML string."""
    out = f'<div class="title-text">{esc(title)}</div>'
    if subtitle:
        out += f'<div class="subtitle-text">{esc(subtitle)}</div>'
    return out


def corpus_cache_key(documents: Sequence[str]) -> str:
    """Return the first 16 hex chars of a sha256 over the length-prefixed UTF-8 documents.

    Length-prefixing makes the key unambiguous (``["ab", "c"]`` and ``["a", "bc"]`` differ); the key is
    order-sensitive and stable across processes.
    """
    digest = hashlib.sha256()
    digest.update(f"n={len(documents)};".encode())
    for doc in documents:
        data = str(doc).encode("utf-8")
        digest.update(f"{len(data)}:".encode())
        digest.update(data)
    return digest.hexdigest()[:16]


def _sanitise_part(part: str) -> str:
    cleaned = _NAME_UNSAFE.sub("-", str(part))
    return cleaned or "x"


def index_name(corpus_key: str, encoder_key: str, index_type: str) -> str:
    """Return the FAISS index folder name ``f"{corpus}_{encoder}_{type}"``.

    Each part is sanitised to ``[A-Za-z0-9-]`` (other characters become ``-``) so the ``_`` separators
    stay unambiguous and the name is filesystem-safe.
    """
    return "_".join(_sanitise_part(p) for p in (corpus_key, encoder_key, index_type))


def render_html(st: Any, html_str: str) -> None:
    """Render ``html_str`` with ``st.markdown(..., unsafe_allow_html=True)``.

    Only pass HTML built by this module's helpers (i.e. from :func:`esc`-escaped parts or static
    markup); never pass raw corpus text, user text or model output.
    """
    st.markdown(html_str, unsafe_allow_html=True)


def render_css(st: Any) -> None:
    """Inject :data:`APP_CSS` (static, no external resources) into the Streamlit page."""
    render_html(st, APP_CSS)
