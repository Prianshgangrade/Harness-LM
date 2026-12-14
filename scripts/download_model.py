"""Download the Phi-2 GGUF generator (and, with --reranker, a local cross-encoder copy) for offline use.

Phi-2: ``config.PHI2_REPO_ID`` / ``config.PHI2_FILENAME`` -> ``Paths().phi2_gguf`` (inside ``Paths().models_dir``).
An existing file with a valid GGUF magic is kept (idempotent); an invalid one is deleted and downloaded again
(also with ``--force``). The GGUF magic is verified after the download; a bad file is removed and the script
exits 1.

``--reranker`` additionally copies ``config.RERANKER_MODEL`` into ``Paths().reranker_local_dir`` (config,
tokenizer and weight files only); ``harness_lm.rerank`` loads it from there when present.

Set HARNESS_LM_ROOT to download into another root.

Usage:
    python scripts/download_model.py [--reranker] [--skip-phi2] [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
import os
import shutil
from collections.abc import Callable
from typing import Any

from harness_lm.config import PHI2_FILENAME, PHI2_REPO_ID, RERANKER_MODEL, Paths
from harness_lm.rerank import reranker_copy_complete

GGUF_MAGIC = b"GGUF"
RERANKER_ALLOW_PATTERNS = [
    "config.json",
    "*.safetensors",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "modules.json",
    "sentence_bert_config.json",
]

FileDownloader = Callable[..., Any]  # hf_hub_download(repo_id=, filename=, local_dir=) -> path
SnapshotDownloader = Callable[..., Any]  # snapshot_download(repo_id=, local_dir=, allow_patterns=) -> path


def has_gguf_magic(path: Path) -> bool:
    """True if ``path`` is a file starting with the 4-byte GGUF magic."""
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == GGUF_MAGIC
    except OSError:
        return False


def _default_file_downloader() -> FileDownloader:
    from huggingface_hub import hf_hub_download

    return hf_hub_download


def _default_snapshot_downloader() -> SnapshotDownloader:
    from huggingface_hub import snapshot_download

    return snapshot_download


def download_phi2(paths: Paths, downloader: FileDownloader | None = None, force: bool = False) -> Path:
    """Ensure a valid Phi-2 GGUF at ``paths.phi2_gguf``; raises ``RuntimeError`` on failure."""
    target = paths.phi2_gguf
    if target.exists() and not force:
        if has_gguf_magic(target):
            print(f"Phi-2 already present (valid GGUF): {target}")
            return target
        print(f"Existing file {target} is not a valid GGUF; downloading again.")
    if target.exists():
        target.unlink()
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    download = downloader or _default_file_downloader()
    print(f"Downloading {PHI2_FILENAME} (~1.79 GB) from {PHI2_REPO_ID} into {paths.models_dir} ...")
    try:
        returned = download(repo_id=PHI2_REPO_ID, filename=PHI2_FILENAME, local_dir=str(paths.models_dir))
    except Exception as exc:  # network, auth, offline mode, disk errors
        raise RuntimeError(f"Download of {PHI2_REPO_ID}/{PHI2_FILENAME} failed: {exc}") from exc
    got = Path(returned) if returned else target
    if got.resolve() != target.resolve() and got.is_file():
        got.replace(target)
    if not has_gguf_magic(target):
        if target.exists():
            target.unlink()
        raise RuntimeError(f"Downloaded file {target} does not start with the GGUF magic; removed it.")
    print(f"Phi-2 ready: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def download_reranker(paths: Paths, downloader: SnapshotDownloader | None = None, force: bool = False) -> Path:
    """Ensure a local copy of the cross-encoder at ``paths.reranker_local_dir``; ``RuntimeError`` on failure."""
    local_dir = paths.reranker_local_dir
    if reranker_copy_complete(local_dir) and not force:
        print(f"Re-ranker already present: {local_dir}")
        return local_dir
    # Download into a sibling ".partial" folder and swap it in only when complete, so an interrupted or failed
    # download never leaves a folder that resolve_reranker_model would pick up.
    partial = local_dir.with_name(local_dir.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, exist_ok=True)
    download = downloader or _default_snapshot_downloader()
    print(f"Downloading {RERANKER_MODEL} into {local_dir} ...")
    try:
        try:
            download(repo_id=RERANKER_MODEL, local_dir=str(partial), allow_patterns=list(RERANKER_ALLOW_PATTERNS))
        except Exception as exc:
            raise RuntimeError(f"Download of {RERANKER_MODEL} failed: {exc}") from exc
        if not reranker_copy_complete(partial):
            raise RuntimeError(
                f"{RERANKER_MODEL} download is incomplete (needs config, tokenizer and weights); nothing installed."
            )
        shutil.rmtree(local_dir, ignore_errors=True)
        os.replace(partial, local_dir)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    print(f"Re-ranker ready: {local_dir}")
    return local_dir


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download Phi-2 GGUF (and optionally the cross-encoder) for offline use.")
    p.add_argument("--reranker", action="store_true", help=f"Also make a local copy of {RERANKER_MODEL}.")
    p.add_argument("--skip-phi2", action="store_true", help="Do not download Phi-2 (use with --reranker).")
    p.add_argument("--force", action="store_true", help="Download again even if valid files are present.")
    return p


def main(
    argv: list[str] | None = None,
    *,
    file_downloader: FileDownloader | None = None,
    snapshot_downloader: SnapshotDownloader | None = None,
) -> int:
    """Entry point; the downloader arguments are injectable for tests (default: huggingface_hub)."""
    args = _parser().parse_args(argv)
    paths = Paths()
    try:
        if not args.skip_phi2:
            download_phi2(paths, file_downloader, force=args.force)
        if args.reranker:
            download_reranker(paths, snapshot_downloader, force=args.force)
    except (RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
