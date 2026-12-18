"""HARNESS-LM command-line interface (context/02 section 21).

Usage:
    harness-lm ask "question" [--corpus KEY|FILE.txt] [--mode hybrid|semantic|bm25] ...
    harness-lm index [--corpus KEY|FILE.txt|all] [--encoder KEY|all] [--index-type hnsw|flat|both] ...
    harness-lm eval-medqa [--eval-split test|val] [--corpus-split train|val-half] ...
    harness-lm info [--json] [--config PATH]
    harness-lm serve [--host 127.0.0.1] [--port 8000] [--allow-non-loopback] [--config PATH]

A bare question is shorthand for ``ask``: ``harness-lm "question"``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.util
import json
import logging
import os
import platform
import sys
import traceback
from collections.abc import Callable, Sequence
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from harness_lm import offline
from harness_lm.config import (
    CORPUS_DEMO,
    CORPUS_KEYS,
    CORPUS_MEDQA_MEMORY,
    CORPUS_MEDQA_MEMORY_DEMO,
    INDEX_TYPES,
    RERANKER_MODEL,
    RETRIEVAL_MODES,
    Paths,
)
from harness_lm.contracts import DISCLAIMER, RagQueryRequest, RagQueryResponse, RetrieveRequest, RetrieveResponse
from harness_lm.corpora import available_corpora, is_custom_key
from harness_lm.data import DOWNLOAD_COMMAND, DataError, LeakageError, assert_disjoint, hash_split, load_medqa_split
from harness_lm.errors import ConfigError, HarnessError
from harness_lm.offline_asset_manager import (
    EdgeConfig,
    OfflineAssetManager,
    load_edge_config,
)
from harness_lm.offline_asset_manager.edge_config import resolve_encode_workers, resolve_n_threads


class CLIError(RuntimeError):
    """Runtime CLI failure (prints message on stderr and exits 1)."""


PROG = "harness-lm"
DEFAULT_QUERY = "A 55-year-old man presents with chest pain radiating to the left arm and diaphoresis."
SUBCOMMANDS = ("ask", "index", "eval-medqa", "info", "serve")
GLOBAL_FLAGS = ("--debug",)
EVAL_CONFIGS: dict[str, tuple[dict[str, Any], ...]] = {
    "default": (
        {"name": "hybrid_top3", "top_k": 3, "mode": "hybrid", "use_reranker": False},
        {"name": "semantic_top3", "top_k": 3, "mode": "semantic", "use_reranker": False},
        {"name": "hybrid_top10_rerank3", "top_k": 3, "mode": "hybrid", "use_reranker": True},
    ),
    "quick": ({"name": "hybrid_top3", "top_k": 3, "mode": "hybrid", "use_reranker": False},),
}
ENCODER_CHOICES = ("medqa_ft", "distilled", "rationale_ft")
MODEL_CHOICES = ("phi2", "qwen_med", "tinyllama")
_VERSION_DISTS: dict[str, tuple[str, ...]] = {
    "onnxruntime": ("onnxruntime",),
    "faiss": ("faiss-cpu", "faiss-gpu", "faiss"),
    "numpy": ("numpy",),
    "llama_cpp": ("llama-cpp-python",),
    "fastapi": ("fastapi",),
}


class _UsageError(Exception):
    """Argparse validation failure (exit 2) that returns a code instead of calling sys.exit."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        raise _UsageError(f"{self.prog}: error: {message}")


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {value}")
    return value


def _out(text: str = "", *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    stream.write(text + "\n")
    stream.flush()


def _ensure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(OSError, ValueError):
                reconfigure(encoding="utf-8", errors="replace")


def _configure_logging(debug: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )


def first_positional_index(argv: Sequence[str]) -> int:
    """Index of the first argument after the leading global flags (`len(argv)` if there is none)."""
    i = 0
    while i < len(argv) and argv[i] in GLOBAL_FLAGS:
        i += 1
    return i


def _normalise_argv(argv: Sequence[str]) -> list[str]:
    """Insert `ask` when the first non-global argument is a bare question (not a subcommand, not an option)."""
    args = list(argv)
    i = first_positional_index(args)
    if i < len(args) and args[i] not in SUBCOMMANDS and not args[i].startswith("-"):
        return [*args[:i], "ask", *args[i:]]
    return args


def _importable(module: str) -> bool:
    if module in sys.modules:
        return sys.modules[module] is not None
    return importlib.util.find_spec(module) is not None


def _version(dists: Sequence[str]) -> str:
    for name in dists:
        try:
            return importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return "not installed"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return obj.as_posix()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _resolve_config_path(config_path: str | Path | None, paths: Paths) -> Path:
    cfg_path = paths.edge_config if config_path is None else Path(config_path)
    return cfg_path if cfg_path.is_absolute() else paths.root / cfg_path


def _bootstrap_offline(
    config_path: str | Path | None,
    *,
    workers: int | None = None,
) -> tuple[EdgeConfig, Paths]:
    paths = Paths()
    if config_path is not None and not _resolve_config_path(config_path, paths).is_file():
        raise ConfigError(f"Config file not found: {_resolve_config_path(config_path, paths)}", component="cli")
    cfg = load_edge_config(config_path, paths=paths)
    if workers is not None:
        resolved = resolve_encode_workers(workers, cfg.retriever.encode_workers)
        cfg = cfg.model_copy(update={"retriever": cfg.retriever.model_copy(update={"encode_workers": resolved})})
    if cfg.offline.enforce_env:
        offline.apply_offline_env()
    offline.maybe_enable_socket_guard(cfg.offline.socket_guard)
    return cfg, paths


def _build_orchestrator(
    cfg: EdgeConfig,
    paths: Paths,
    *,
    config_path: str | Path | None = None,
    load_llm: bool = True,
    model: str | None = None,
    workers: int | None = None,
    reranker: bool | None = None,
) -> Any:
    from harness_lm.hybrid_retriever import HybridRetriever
    from harness_lm.pipeline import RAGPipeline
    from harness_lm.rag_orchestrator import RagOrchestrator
    from harness_lm.rag_orchestrator.orchestrator import LLM_DISABLED_REASON

    if workers is None and config_path is None:
        return RagOrchestrator.from_config(None, load_llm=load_llm, model=model, paths=paths, reranker=reranker)
    if workers is None:
        return RagOrchestrator.from_config(config_path, load_llm=load_llm, model=model, paths=paths, reranker=reranker)

    assets = OfflineAssetManager(cfg, paths=paths)
    assets.encoder_variant(None)
    warnings: list[str] = []
    rr = None
    if cfg.retriever.reranker.enabled if reranker is None else reranker:
        rr = RAGPipeline._load_reranker(assets, paths)
        if rr is None:
            warnings.append("cross-encoder re-ranker unavailable; re-ranking disabled")
    retriever = HybridRetriever(assets, settings=cfg.retrieval_settings(workers=workers), reranker=rr)
    engine = None
    reason = ""
    if not load_llm:
        reason = LLM_DISABLED_REASON
    else:
        try:
            engine = assets.load_llm(model)
        except HarnessError as exc:
            reason = exc.message
        except Exception as exc:
            reason = f"LLM failed to load: {type(exc).__name__}: {exc}"
        if engine is None:
            reason = reason or assets.llm_reason or "no usable LLM"
    orc = RagOrchestrator(assets, retriever, engine, llm_reason=reason)
    orc.warnings.extend(warnings)
    return orc


def _progress_printer(label: str) -> tuple[Callable[[int, int], None], Callable[[], None]]:
    state = {"pct": -1}

    def _cb(done: int, total: int) -> None:
        pct = 100 if total <= 0 else min(100, int((done * 100) / total))
        if pct != state["pct"] and (pct == 0 or pct == 100 or pct - state["pct"] >= 20 or done == total):
            state["pct"] = pct
            _out(f"Indexing {label}: {pct}% ({done}/{total})", err=True)

    def _finish() -> None:
        if state["pct"] < 100:
            state["pct"] = 100
            _out(f"Indexing {label}: 100%", err=True)

    return _cb, _finish


def _resolve_cli_corpus(orc: Any, corpus_arg: str | None) -> str | None:
    if corpus_arg is None or corpus_arg in CORPUS_KEYS:
        return corpus_arg
    if is_custom_key(corpus_arg):
        return corpus_arg
    path = Path(corpus_arg)
    if not path.is_file():
        raise _UsageError(f"Custom corpus file not found: {corpus_arg}")
    text = path.read_text(encoding="utf-8", errors="replace")
    info = orc.register_custom_corpus(text)
    return info.key


def _format_retrieval(resp: RetrieveResponse) -> None:
    _out(DISCLAIMER)
    fb = " (fallback from medqa-memory)" if resp.corpus_fallback else ""
    _out(f"Corpus: {resp.corpus}{fb} ({resp.corpus_label}, {resp.num_documents} docs)")
    _out(f"Encoder: {resp.encoder} | Index: {resp.index_type} | Mode: {resp.mode}")
    _out(f"Confidence: confident={resp.confidence.confident} ({resp.confidence.reason})")
    _out("")
    for p in resp.passages:
        rr = f", rerank={p.rerank_score:.4f}" if p.rerank_score is not None else ""
        _out(
            f"[{p.rank}] doc={p.doc_id} score={p.score:.4f} (cosine={p.semantic_score:.4f}, bm25={p.bm25_score:.2f}{rr})"
        )
        _out(f"    {p.text}")
    t = resp.timings
    _out("")
    _out("Generation unavailable / skipped (--no-generate); retrieval-only results shown above.")
    _out(
        f"Timings (ms): encode={t.encode_ms:.1f}, search={t.search_ms:.1f}, "
        f"rerank={t.rerank_ms:.1f}, total={t.total_ms:.1f}"
    )


def _format_rag(resp: RagQueryResponse) -> None:
    _out(DISCLAIMER)
    fb = " (fallback from medqa-memory)" if resp.corpus_fallback else ""
    _out(f"Corpus: {resp.corpus}{fb} | Model: {resp.model_id}")
    _out(f"Confidence: confident={resp.confidence.confident} ({resp.confidence.reason})")
    _out("")
    _out("Answer:")
    _out(resp.answer if not resp.answer_empty else "(empty response)")
    if resp.sources:
        _out("")
        _out(f"Sources (cited: {resp.cited_indices}):")
        for s in resp.sources:
            mark = "*" if s.cited else " "
            rr = f", rerank={s.rerank_score:.4f}" if s.rerank_score is not None else ""
            _out(f" {mark}[{s.index}] doc={s.doc_id} (cosine={s.semantic_score:.4f}, bm25={s.bm25_score:.2f}{rr})")
            _out(f"     {s.text}")
    t = resp.telemetry
    _out("")
    _out(
        f"Timings (ms): encode={t.encode_ms:.1f}, search={t.search_ms:.1f}, "
        f"rerank={t.rerank_ms:.1f}, gen={t.generation_ms:.1f}, total={t.total_ms:.1f} "
        f"({t.completion_tokens} tok, {t.tokens_per_s:.1f} tok/s)"
    )


def _cmd_ask(args: argparse.Namespace) -> int:
    cfg, paths = _bootstrap_offline(args.config, workers=args.workers)
    if (
        args.corpus is not None
        and args.corpus not in CORPUS_KEYS
        and not is_custom_key(args.corpus)
        and not Path(args.corpus).is_file()
    ):
        raise _UsageError(f"Custom corpus file not found: {args.corpus}")
    orc = _build_orchestrator(
        cfg,
        paths,
        config_path=args.config,
        load_llm=not args.no_generate,
        model=args.model,
        workers=args.workers,
        reranker=True if args.rerank else None,
    )
    try:
        corpus_key = _resolve_cli_corpus(orc, args.corpus)
        if args.rebuild_index:
            cb, finish = _progress_printer(corpus_key or cfg.retriever.default_corpus)
            report = orc.retriever.build_index(
                corpus_key,
                encoder=args.encoder,
                index_type=args.index_type,
                progress=cb,
                rebuild=True,
            )
            if not report.loaded_from_cache:
                finish()
        if args.no_generate or orc.engine is None:
            if not args.no_generate and orc.engine is None:
                _out(f"Generation unavailable ({orc.llm_reason}); returning retrieval-only results.", err=True)
            req = RetrieveRequest(
                query=args.question,
                corpus=corpus_key,
                encoder=args.encoder,
                mode=args.mode,
                index_type=args.index_type,
                top_k=args.top_k,
                use_reranker=args.rerank,
            )
            resp: RetrieveResponse | RagQueryResponse = orc.retrieve(req)
        else:
            qreq = RagQueryRequest(
                query=args.question,
                corpus=corpus_key,
                encoder=args.encoder,
                mode=args.mode,
                index_type=args.index_type,
                top_k=args.top_k,
                use_reranker=args.rerank,
                abstain=not args.no_abstain,
            )
            resp = orc.query(qreq)

        for warning in resp.warnings:
            _out(f"Warning: {warning}", err=True)
        if args.json:
            _out(resp.model_dump_json(indent=2))
        elif isinstance(resp, RagQueryResponse):
            _format_rag(resp)
        else:
            _format_retrieval(resp)
    finally:
        orc.close()
    return 0


def _encoder_usable(assets: OfflineAssetManager, key: str) -> bool:
    try:
        assets.encoder_variant(key)
        return True
    except HarnessError:
        return False


def _cmd_index(args: argparse.Namespace) -> int:
    cfg, paths = _bootstrap_offline(args.config, workers=args.workers)
    if (
        args.corpus is not None
        and args.corpus != "all"
        and args.corpus not in CORPUS_KEYS
        and not is_custom_key(args.corpus)
        and not Path(args.corpus).is_file()
    ):
        raise _UsageError(f"Custom corpus file not found: {args.corpus}")
    orc = _build_orchestrator(
        cfg,
        paths,
        config_path=args.config,
        load_llm=False,
        workers=args.workers,
        reranker=False,
    )
    try:
        if args.corpus == "all":
            avail = available_corpora(paths)
            corpora_list: list[str | None] = [k for k, ok in avail.items() if ok]
            if CORPUS_MEDQA_MEMORY_DEMO not in corpora_list and paths.medqa_split("val").is_file():
                corpora_list.append(CORPUS_MEDQA_MEMORY_DEMO)
            if not corpora_list:
                corpora_list = [CORPUS_DEMO]
        elif args.corpus is None:
            corpora_list = [None]
        else:
            corpora_list = [_resolve_cli_corpus(orc, args.corpus)]

        if args.encoder == "all":
            encoders_list: list[str | None] = [k for k in cfg.retriever.encoders if _encoder_usable(orc.assets, k)]
            if not encoders_list:
                orc.assets.encoder_variant(None)
        else:
            if args.encoder is not None:
                orc.assets.encoder_variant(args.encoder)
            encoders_list = [args.encoder]

        index_types: list[str | None] = list(INDEX_TYPES) if args.index_type == "both" else [args.index_type]

        reports = []
        for corp in corpora_list:
            for enc in encoders_list:
                for itype in index_types:
                    label = f"{corp or cfg.retriever.default_corpus}/{enc or cfg.retriever.default_encoder}/{itype or cfg.retriever.index_type}"
                    cb, finish = _progress_printer(label)
                    report = orc.retriever.build_index(
                        corp,
                        encoder=enc,
                        index_type=itype,
                        progress=cb,
                        rebuild=args.rebuild,
                    )
                    if not report.loaded_from_cache:
                        finish()
                    if report.warning:
                        _out(f"Warning: {report.warning}", err=True)
                    reports.append(report)

        if args.json:
            _out(json.dumps([dataclasses.asdict(r) for r in reports], indent=2, default=_json_default))
        else:
            for r in reports:
                how = "loaded from cache" if r.loaded_from_cache else "built"
                _out(
                    f"Index {r.corpus}/{r.encoder}/{r.index_type}: {how} "
                    f"({r.num_documents} docs in {r.seconds:.2f}s) -> {r.index_dir}"
                )
    finally:
        orc.close()
    return 0


def _cmd_eval_medqa(args: argparse.Namespace, argv: Sequence[str]) -> int:
    from harness_lm.evaluation import (
        build_provenance,
        encoder_trained_on_split,
        evaluate_medqa_rag,
        sample_examples,
        write_results,
    )
    from harness_lm.pipeline import RAGPipeline

    if args.corpus_split == "val-half" and args.eval_split != "val":
        raise _UsageError("--corpus-split val-half is only allowed with --eval-split val.")

    cfg, paths = _bootstrap_offline(args.config)
    if args.eval_split == "val":
        _out(
            "Note: the committed MedQA student was fine-tuned on most of official val (context/04 §2); "
            "prefer --eval-split test for held-out numbers.",
            err=True,
        )

    if args.corpus_split == "val-half":
        val = load_medqa_split("val", paths)
        corpus_examples, eval_pool = hash_split(val, 0.5)
        corpus_key = CORPUS_MEDQA_MEMORY_DEMO
    else:
        corpus_examples = load_medqa_split("train", paths)
        eval_pool = load_medqa_split(args.eval_split, paths)
        corpus_key = CORPUS_MEDQA_MEMORY

    assert_disjoint(corpus_examples, eval_pool, corpus_name=f"{args.corpus_split} corpus", eval_name="eval")
    eval_examples = sample_examples(eval_pool, args.limit, args.seed)
    if not eval_examples:
        raise CLIError("No evaluation questions selected.")

    configs = [dict(c) for c in EVAL_CONFIGS[args.configs]]
    needs_reranker = any(c["use_reranker"] for c in configs)

    orc = _build_orchestrator(
        cfg,
        paths,
        config_path=args.config,
        load_llm=True,
        model=args.model,
        reranker=needs_reranker,
    )
    try:
        enc_key = orc.assets.encoder_variant(args.encoder).key
        if orc.engine is None:
            raise CLIError(f"eval-medqa needs a usable LLM ({orc.llm_reason}).")
        if needs_reranker and orc.retriever.reranker is None:
            skipped = [c["name"] for c in configs if c["use_reranker"]]
            _out(
                f"Warning: re-ranker unavailable; skipping {', '.join(skipped)}. "
                "Run python scripts/download_model.py --reranker for a local copy.",
                err=True,
            )
            configs = [c for c in configs if not c["use_reranker"]]

        encoder = orc.retriever._encoder(enc_key)
        model_id = orc.model_id or cfg.llm.default_model
        gen_settings = cfg.generation_settings(model_id, paths)
        pipeline = RAGPipeline(
            encoder,
            cfg.retrieval_settings(),
            generation_settings=gen_settings,
            rerank_settings=cfg.rerank_settings(),
            generator=orc.engine,
            reranker=orc.retriever.reranker,
        )
        idx_type = pipeline.settings.index_type
        index_dir = paths.index_dir(f"faiss_index_{corpus_key}_{enc_key.replace('_', '-')}_{idx_type}")
        _out(
            f"Evaluating {len(eval_examples)} {args.eval_split} questions against {len(corpus_examples)} corpus cases..."
        )
        result = evaluate_medqa_rag(
            pipeline,
            eval_examples,
            corpus_examples,
            configs,
            index_dir=index_dir,
            include_closed_book=not args.no_closed_book,
        )
        payload: dict[str, Any] = {
            "eval_split": args.eval_split,
            "corpus_split": args.corpus_split,
            "seed": args.seed,
            "limit": args.limit,
            "model_id": model_id,
            **result,
        }
        if args.eval_split == "val":
            payload["encoder_trained_on_eval_split"] = encoder_trained_on_split(enc_key, args.eval_split, paths)
        provenance = build_provenance([PROG, *argv], encoder=encoder, generator_settings=gen_settings)
        enc = provenance.get("encoder")
        if isinstance(enc, dict) and enc.get("key") is None:
            enc["key"] = enc_key
        out_path = write_results(args.output or paths.medqa_eval_results, payload, provenance)
        if "closed_book" in result:
            _out(f"Closed book accuracy: {result['closed_book']['accuracy']:.3f} (n={result['n']})")
        for name, summary in result.get("configs", {}).items():
            _out(f"  {name}: accuracy={summary['accuracy']:.3f}")
        _out(f"Results written to {out_path}")
    finally:
        orc.close()
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    paths = Paths()
    cfg_path = _resolve_config_path(args.config, paths)
    config_exists = cfg_path.is_file()
    config_valid = True
    config_error: str | None = None

    if args.config is not None and not config_exists:
        config_valid = False
        config_error = f"Config file not found: {cfg_path}"
        cfg = EdgeConfig()
    else:
        try:
            cfg = load_edge_config(args.config, paths=paths)
        except ConfigError as exc:
            config_valid = False
            config_error = exc.message
            cfg = EdgeConfig()

    if cfg.offline.enforce_env:
        offline.apply_offline_env()
    offline.maybe_enable_socket_guard(cfg.offline.socket_guard)

    assets = OfflineAssetManager(cfg, paths=paths)
    report = assets.report()
    llm_choice = assets.select_llm()
    avail = available_corpora(paths)
    default_corpus = cfg.retriever.default_corpus
    fallback = default_corpus == CORPUS_MEDQA_MEMORY and not avail[CORPUS_MEDQA_MEMORY]
    effective_corpus = CORPUS_MEDQA_MEMORY_DEMO if fallback else default_corpus
    fallback_warning = (
        f"MedQA train split not found ({paths.relative(paths.medqa_split('train'))}); using {CORPUS_MEDQA_MEMORY_DEMO}. "
        f"Run: {DOWNLOAD_COMMAND}"
        if fallback
        else None
    )

    encoders: dict[str, dict[str, Any]] = {}
    llms: dict[str, dict[str, Any]] = {}
    reranker_info: dict[str, Any] = {"model": RERANKER_MODEL}
    for st in report.assets:
        item = {
            "path": st.path,
            "exists": st.exists,
            "size_bytes": st.size_bytes,
            "in_manifest": st.in_manifest,
            "verified": st.verified,
            "usable": st.usable,
            "message": st.message,
        }
        if st.asset_id.startswith("encoder:"):
            parts = st.asset_id.split(":")
            key, kind = parts[1], parts[2]
            entry = encoders.setdefault(key, {"default": key == cfg.retriever.default_encoder})
            entry[kind] = item
            entry["usable"] = bool(entry.get("onnx", {}).get("usable")) and bool(
                entry.get("tokenizer", {}).get("usable")
            )
        elif st.asset_id.startswith("llm:"):
            key = st.asset_id.split(":", 1)[1]
            item["selected"] = key == llm_choice.model_id
            llms[key] = item
        elif st.asset_id == "reranker":
            reranker_info.update(item)

    n_threads = resolve_n_threads(cfg.hardware.cpu_threads_cap)
    encode_workers = resolve_encode_workers(None, cfg.retriever.encode_workers)
    versions = {name: _version(dists) for name, dists in _VERSION_DISTS.items()}
    versions["python"] = platform.python_version()

    payload = {
        "root": str(paths.root),
        "root_from_env": os.environ.get("HARNESS_LM_ROOT"),
        "config_path": str(cfg_path),
        "config_exists": config_exists,
        "config_valid": config_valid,
        "config_error": config_error,
        "default_corpus": default_corpus,
        "effective_corpus": effective_corpus,
        "corpus_fallback": fallback,
        "corpus_fallback_warning": fallback_warning,
        "corpora": avail,
        "default_encoder": cfg.retriever.default_encoder,
        "encoders": encoders,
        "llms": llms,
        "selected_llm": {
            "model_id": llm_choice.model_id,
            "path": llm_choice.path,
            "n_gpu_layers": llm_choice.n_gpu_layers,
            "reason": llm_choice.reason,
            "usable": llm_choice.model_id is not None,
        },
        "reranker": reranker_info,
        "manifest": {
            "path": report.manifest_path,
            "present": report.manifest_present,
            "strict": report.strict,
        },
        "offline_env": offline.offline_env_active(),
        "socket_guard": offline.socket_guard_active(),
        "threads": n_threads,
        "encode_workers": encode_workers,
        "hardware": report.hardware,
        "versions": versions,
    }

    if args.json:
        _out(json.dumps(payload, indent=2, default=_json_default))
        return 0

    _out("HARNESS-LM info")
    _out(f"Root: {paths.root}" + (" (from HARNESS_LM_ROOT)" if payload["root_from_env"] else ""))
    _out(f"Config: {cfg_path} ({'valid' if config_valid else f'INVALID: {config_error}'})")
    _out(f"Default corpus: {default_corpus} -> effective={effective_corpus}" + (" [fallback]" if fallback else ""))
    if fallback_warning:
        _out(f"  Warning: {fallback_warning}")
    _out("Encoders:")
    for key, info_enc in encoders.items():
        status = "usable" if info_enc.get("usable") else "unavailable"
        path_str = info_enc.get("onnx", {}).get("path", "")
        mark = " (default)" if info_enc.get("default") else ""
        _out(f"  {key:<14} {status:<12} {path_str}{mark}")
    _out("LLMs:")
    for key, info_llm in llms.items():
        state = "verified" if info_llm["verified"] else ("installed" if info_llm["exists"] else "missing")
        mark = " [selected]" if info_llm.get("selected") else ""
        _out(f"  {key:<14} {state:<10} {info_llm['path']}{mark}")
    _out(f"Selected LLM: {llm_choice.model_id or 'none'} ({llm_choice.reason})")
    _out(f"Manifest: {report.manifest_path} (present={report.manifest_present}, strict={report.strict})")
    _out(f"Offline: env={payload['offline_env']}, socket_guard={payload['socket_guard']}")
    _out(f"Threads: n_threads={n_threads}, encode_workers={encode_workers}, cpu_count={os.cpu_count()}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from harness_lm.local_api import serve, validate_bind_host

    cfg, _ = _bootstrap_offline(args.config)
    bind_host = args.host if args.host is not None else cfg.api.host
    validate_bind_host(bind_host, args.allow_non_loopback)
    if not (_importable("fastapi") and _importable("uvicorn")):
        raise CLIError('The local HTTP API requires the "api" extra. Install with: pip install -e ".[api]"')
    try:
        return serve(
            host=args.host,
            port=args.port,
            allow_non_loopback=args.allow_non_loopback,
            config_path=args.config,
        )
    except ImportError as exc:
        raise CLIError(
            f'The local HTTP API requires the "api" extra ({exc}). Install with: pip install -e ".[api]"'
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    """Build the ``harness-lm`` argument parser."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true", help="Show debug logging and full tracebacks.")

    parser = _Parser(
        prog=PROG,
        description="HARNESS-LM: offline medical retrieval-augmented QA.",
        epilog='A bare question is shorthand for ask: harness-lm "What is the mechanism of metformin?"',
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", metavar="{ask,index,eval-medqa,info,serve}", parser_class=_Parser)
    sub.required = True

    ask = sub.add_parser("ask", parents=[common], help="Retrieve passages and (optionally) answer a question.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument(
        "--corpus",
        default=None,
        help="medqa-memory | medqa-memory-demo | med-knowledge | demo | PATH.txt (default: edge config).",
    )
    ask.add_argument("--mode", choices=RETRIEVAL_MODES, default=None, help="Retrieval mode.")
    ask.add_argument("--index-type", choices=INDEX_TYPES, default=None, help="FAISS index type.")
    ask.add_argument("--top-k", type=_positive_int, default=None, help="Number of passages to return.")
    ask.add_argument("--rerank", action="store_true", help="Enable cross-encoder re-ranking.")
    ask.add_argument("--encoder", choices=ENCODER_CHOICES, default=None, help="Student encoder key.")
    ask.add_argument("--model", choices=MODEL_CHOICES, default=None, help="Generator model key.")
    ask.add_argument("--no-generate", action="store_true", help="Retrieval only; do not load an LLM.")
    ask.add_argument("--no-abstain", action="store_true", help="Answer even when retrieval confidence is low.")
    ask.add_argument("--rebuild-index", action="store_true", help="Ignore cached FAISS index and rebuild.")
    ask.add_argument("--workers", type=_positive_int, default=None, help="ONNX encoding workers (>= 1).")
    ask.add_argument("--json", action="store_true", help="Emit one JSON document on stdout.")
    ask.add_argument("--config", default=None, help="Path to edge_config.yaml.")

    idx = sub.add_parser("index", parents=[common], help="Build or load cached FAISS/BM25 indexes.")
    idx.add_argument("--corpus", default=None, help="Corpus key | FILE.txt | all (default: edge config).")
    idx.add_argument("--encoder", choices=(*ENCODER_CHOICES, "all"), default=None, help="Encoder key | all.")
    idx.add_argument("--index-type", choices=("hnsw", "flat", "both"), default=None, help="Index type to build.")
    idx.add_argument("--workers", type=_positive_int, default=None, help="ONNX encoding workers (>= 1).")
    idx.add_argument("--rebuild", action="store_true", help="Rebuild even if cached index exists.")
    idx.add_argument("--json", action="store_true", help="Emit JSON array of IndexBuildReport on stdout.")
    idx.add_argument("--config", default=None, help="Path to edge_config.yaml.")

    ev = sub.add_parser("eval-medqa", parents=[common], help="MedQA RAG evaluation with a closed-book baseline.")
    ev.add_argument("--eval-split", choices=("test", "val"), default="test", help="Split to score (default test).")
    ev.add_argument(
        "--corpus-split",
        choices=("train", "val-half"),
        default="train",
        help="Case-memory corpus: train, or val-half (half of val; only with --eval-split val).",
    )
    ev.add_argument("--limit", type=_positive_int, default=None, help="Seeded random subset of N eval questions.")
    ev.add_argument("--seed", type=int, default=42, help="Sampling seed (default 42).")
    ev.add_argument("--configs", choices=tuple(EVAL_CONFIGS), default="default", help="Retrieval configurations.")
    ev.add_argument("--encoder", choices=ENCODER_CHOICES, default=None, help="Student encoder key.")
    ev.add_argument("--model", choices=MODEL_CHOICES, default=None, help="Generator model key.")
    ev.add_argument("--no-closed-book", action="store_true", help="Skip the closed-book baseline.")
    ev.add_argument("--output", type=Path, default=None, help="Results JSON path.")
    ev.add_argument("--config", default=None, help="Path to edge_config.yaml.")

    inf = sub.add_parser("info", parents=[common], help="Show resolved paths, config, assets, offline & workers.")
    inf.add_argument("--json", action="store_true", help="Emit JSON on stdout.")
    inf.add_argument("--config", default=None, help="Path to edge_config.yaml.")

    srv = sub.add_parser("serve", parents=[common], help="Run the loopback-only local HTTP API.")
    srv.add_argument("--host", default=None, help="Bind host (default 127.0.0.1; non-loopback needs flag).")
    srv.add_argument("--port", type=_positive_int, default=None, help="Bind port (default 8000).")
    srv.add_argument("--allow-non-loopback", action="store_true", help="Explicitly allow non-loopback binding.")
    srv.add_argument("--config", default=None, help="Path to edge_config.yaml.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: returns 0 on success, 1 on runtime failure, 2 on usage error."""
    _ensure_utf8_streams()
    raw = list(sys.argv[1:] if argv is None else argv)
    debug = "--debug" in raw
    _configure_logging(debug)
    parser = build_parser()
    try:
        args = parser.parse_args(_normalise_argv(raw))
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 2)
    except _UsageError as exc:
        _out(str(exc), err=True)
        return 2

    debug = debug or bool(getattr(args, "debug", False))
    _configure_logging(debug)
    try:
        if args.command == "ask":
            return _cmd_ask(args)
        if args.command == "index":
            return _cmd_index(args)
        if args.command == "eval-medqa":
            return _cmd_eval_medqa(args, raw)
        if args.command == "info":
            return _cmd_info(args)
        if args.command == "serve":
            return _cmd_serve(args)
    except _UsageError as exc:
        _out(f"{PROG}: error: {exc}", err=True)
        return 2
    except (CLIError, HarnessError, DataError, LeakageError, OSError, ValueError) as exc:
        _out(f"{type(exc).__name__}: {exc}", err=True)
        if debug:
            traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
