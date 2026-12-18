"""Write (or check) the asset manifest `models/manifest.json` for every configured asset that exists.

    python scripts/prepare_offline_bundle.py [--config PATH] [--check] [--fetch-reranker] [--include-corpora]

Assets are used in place (nothing is copied). Entries: each encoder's INT8 ONNX + tokenizer.json, each configured
GGUF, every file of the local cross-encoder copy and, with --include-corpora, `corpus:medqa-memory`
(data/medqa_raw/train.jsonl) and `corpus:med-knowledge` (data/med_knowledge/corpus.jsonl). Missing optional assets
are noted and skipped. A pinned third-party asset (config.PINNED_SHA256) whose SHA-256 differs from its pin aborts
the run with exit 1 and no manifest is written.

--check verifies only (writes nothing): exit 1 on any manifest mismatch, missing file or configured asset without an
entry. --fetch-reranker is the only network action: it downloads a local copy of the cross-encoder first.

The manifest is an integrity record since bundling, NOT a signature (context/04 section 8).
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from harness_lm import config
from harness_lm.config import Paths
from harness_lm.offline import apply_offline_env
from harness_lm.offline_asset_manager import AssetVerifier, EdgeConfig, entry_for, load_edge_config, write_manifest
from harness_lm.offline_asset_manager.manifest import ManifestEntry, sha256_file

logger = logging.getLogger("prepare_offline_bundle")


@dataclass(frozen=True)
class PlannedAsset:
    asset_id: str
    kind: str
    path: Path
    optional: bool


def planned_assets(cfg: EdgeConfig, paths: Paths, *, include_corpora: bool) -> list[PlannedAsset]:
    """Every configured asset (whether or not it exists), in a stable order."""
    out: list[PlannedAsset] = []
    for key, enc in cfg.retriever.encoders.items():
        out.append(PlannedAsset(f"encoder:{key}:onnx", "encoder_onnx", cfg.resolve(enc.onnx, paths), enc.optional))
        tok = cfg.resolve(enc.tokenizer_dir, paths) / "tokenizer.json"
        out.append(PlannedAsset(f"encoder:{key}:tokenizer", "tokenizer", tok, enc.optional))
    for model_id, llm in cfg.llm.models.items():
        out.append(PlannedAsset(f"llm:{model_id}", "gguf", cfg.resolve(llm.gguf, paths), llm.optional))
    rdir = cfg.resolve(cfg.retriever.reranker.local_dir, paths)
    if rdir.is_dir():
        for f in sorted(p for p in rdir.rglob("*") if p.is_file()):
            out.append(PlannedAsset(f"reranker:{f.relative_to(rdir).as_posix()}", "reranker_file", f, True))
    if include_corpora:
        out.append(PlannedAsset(f"corpus:{config.CORPUS_MEDQA_MEMORY}", "corpus", paths.medqa_split("train"), True))
        out.append(PlannedAsset(f"corpus:{config.CORPUS_MED_KNOWLEDGE}", "corpus", paths.med_knowledge_corpus, True))
    return out


def fetch_reranker(target: Path) -> None:
    """Download a local copy of the cross-encoder (the script's only network action)."""
    from huggingface_hub import snapshot_download  # lazy; network

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=config.RERANKER_MODEL,
        local_dir=str(target),
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    )
    cache = target / ".cache"
    if cache.is_dir():  # huggingface_hub bookkeeping; not part of the model copy
        import shutil

        shutil.rmtree(cache, ignore_errors=True)


def pin_problems(entries: list[ManifestEntry]) -> list[str]:
    """Entries of pinned third-party files whose SHA-256 differs from config.PINNED_SHA256."""
    pins = config.PINNED_SHA256
    return [
        f"{e.path}: SHA-256 {e.sha256} differs from the pinned {pins[e.path]}"
        for e in entries
        if e.path in pins and pins[e.path] != e.sha256
    ]


def build(cfg: EdgeConfig, paths: Paths, *, include_corpora: bool) -> int:
    entries: list[ManifestEntry] = []
    for asset in planned_assets(cfg, paths, include_corpora=include_corpora):
        if not asset.path.is_file():
            what = "optional asset" if asset.optional else "REQUIRED asset"
            print(f"skipped {what} {asset.asset_id}: {paths.relative(asset.path)} not found")
            continue
        entries.append(entry_for(asset.path, asset_id=asset.asset_id, kind=asset.kind, paths=paths))
        print(f"hashed  {asset.asset_id}: {entries[-1].path} ({entries[-1].size_bytes} bytes)")
    problems = pin_problems(entries)
    if problems:
        for p in problems:
            print(f"ERROR pinned asset mismatch: {p}", file=sys.stderr)
        print("No manifest written (replace the file with an authentic download).", file=sys.stderr)
        return 1
    out = write_manifest(entries, paths.manifest)
    print(f"wrote {paths.relative(out)} with {len(entries)} entries (integrity record, not a signature)")
    return 0


def check(cfg: EdgeConfig, paths: Paths, *, include_corpora: bool) -> int:
    verifier = AssetVerifier.from_path(paths.manifest, verify=True, strict=True, paths=paths)
    if verifier.manifest_error is not None:
        print(f"ERROR {verifier.manifest_error}", file=sys.stderr)
        return 1
    if verifier.manifest is None:
        print(f"ERROR no manifest at {paths.relative(paths.manifest)}", file=sys.stderr)
        return 1
    failures = 0
    checked: set[str] = set()
    for entry in verifier.manifest.entries:
        st = verifier.check(paths.root / entry.path, asset_id=entry.asset_id)
        checked.add(entry.path)
        if not st.verified:
            failures += 1
            print(f"FAIL {entry.asset_id}: {st.code.value if st.code else ''} {st.message}", file=sys.stderr)
        else:
            print(f"ok   {entry.asset_id}")
    for asset in planned_assets(cfg, paths, include_corpora=include_corpora):
        if asset.path.is_file() and paths.relative(asset.path) not in checked:
            failures += 1
            print(f"FAIL {asset.asset_id}: {paths.relative(asset.path)} has no manifest entry", file=sys.stderr)
    for p in pin_problems(verifier.manifest.entries):
        failures += 1
        print(f"FAIL pinned asset mismatch: {p}", file=sys.stderr)
    print("check passed" if failures == 0 else f"check FAILED ({failures} problem(s))")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=None, help="edge config path (default Paths.edge_config)")
    parser.add_argument("--check", action="store_true", help="verify only; exit 1 on any mismatch/missing entry")
    parser.add_argument("--fetch-reranker", action="store_true", help="download the cross-encoder copy (network)")
    parser.add_argument("--include-corpora", action="store_true", help="also record corpus files")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    paths = Paths()
    if not args.fetch_reranker:
        apply_offline_env()
    cfg = load_edge_config(args.config, paths=paths)
    if args.check:
        return check(cfg, paths, include_corpora=args.include_corpora)
    if args.fetch_reranker:
        target = cfg.resolve(cfg.retriever.reranker.local_dir, paths)
        print(f"fetching {config.RERANKER_MODEL} into {paths.relative(target)} (network)")
        fetch_reranker(target)
        for f in sorted(p for p in target.rglob("*") if p.is_file()):
            rel = paths.relative(f)
            pin = config.PINNED_SHA256.get(rel)
            if pin is not None and sha256_file(f) != pin:
                print(f"ERROR downloaded {rel} differs from its pin; deleting it", file=sys.stderr)
                f.unlink()
                return 1
    return build(cfg, paths, include_corpora=args.include_corpora)


if __name__ == "__main__":
    sys.exit(main())
