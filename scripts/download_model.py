"""Download GGUF generators (and, with --reranker, a local cross-encoder copy) for offline use.

Phi-2: ``config.PHI2_REPO_ID`` / ``config.PHI2_FILENAME`` -> ``Paths().phi2_gguf``.
TinyLlama (with ``--tinyllama``): ``config.TINYLLAMA_REPO_ID`` / ``config.TINYLLAMA_FILENAME`` -> ``Paths().tinyllama_gguf``.
An existing file with valid GGUF magic and matching ``config.PINNED_SHA256`` (when pinned) is kept (idempotent);
an invalid or mismatching file is deleted and downloaded again (also with ``--force``). After downloading, both the
GGUF magic and ``config.PINNED_SHA256`` are verified; any mismatch deletes the file and exits 1.

``--reranker`` additionally copies ``config.RERANKER_MODEL`` into ``Paths().reranker_local_dir`` (every pinned file
verified against ``config.PINNED_SHA256``); ``harness_lm.rerank`` / ``OfflineAssetManager`` loads it locally.

Set HARNESS_LM_ROOT to download into another root.

Usage:
    python scripts/download_model.py [--reranker] [--tinyllama] [--skip-phi2] [--force]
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

from harness_lm import config
from harness_lm.config import (
    PHI2_FILENAME,
    PHI2_REPO_ID,
    RERANKER_MODEL,
    TINYLLAMA_FILENAME,
    TINYLLAMA_REPO_ID,
    Paths,
)
from harness_lm.offline_asset_manager.manifest import sha256_file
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


def _pinned_digest(path: Path, paths: Paths) -> str | None:
    try:
        rel = paths.relative(path)
    except ValueError:
        return None
    return config.PINNED_SHA256.get(rel)


def _pinned_hash_ok(path: Path, paths: Paths) -> tuple[bool, str | None, str | None]:
    expected = _pinned_digest(path, paths)
    if expected is None:
        return True, None, None
    actual = sha256_file(path)
    return actual == expected, expected, actual


def _download_gguf(
    *,
    target: Path,
    repo_id: str,
    filename: str,
    label: str,
    paths: Paths,
    downloader: FileDownloader | None = None,
    force: bool = False,
) -> Path:
    if target.exists() and not force:
        if has_gguf_magic(target):
            ok, expected, actual = _pinned_hash_ok(target, paths)
            if ok:
                print(f"{label} already present (valid GGUF): {target}")
                return target
            print(f"Existing {label} at {target} failed SHA-256 verification ({actual} != {expected}); re-downloading.")
        else:
            print(f"Existing file {target} is not a valid GGUF; downloading again.")
    if target.exists():
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    download = downloader or _default_file_downloader()
    print(f"Downloading {filename} from {repo_id} into {target.parent} ...")
    try:
        returned = download(repo_id=repo_id, filename=filename, local_dir=str(target.parent))
    except Exception as exc:  # network, auth, offline mode, disk errors
        raise RuntimeError(f"Download of {repo_id}/{filename} failed: {exc}") from exc
    got = Path(returned) if returned else target
    if got.resolve() != target.resolve() and got.is_file():
        got.replace(target)
    if not has_gguf_magic(target):
        if target.exists():
            target.unlink()
        raise RuntimeError(f"Downloaded file {target} does not start with the GGUF magic; removed it.")
    ok, expected, actual = _pinned_hash_ok(target, paths)
    if not ok:
        if target.exists():
            target.unlink()
        raise RuntimeError(
            f"Downloaded {label} at {target} failed config.PINNED_SHA256 verification "
            f"(expected {expected}, got {actual}); removed it."
        )
    print(f"{label} ready: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def download_phi2(paths: Paths, downloader: FileDownloader | None = None, force: bool = False) -> Path:
    """Ensure a valid Phi-2 GGUF at ``paths.phi2_gguf``; raises ``RuntimeError`` on failure."""
    return _download_gguf(
        target=paths.phi2_gguf,
        repo_id=PHI2_REPO_ID,
        filename=PHI2_FILENAME,
        label="Phi-2",
        paths=paths,
        downloader=downloader,
        force=force,
    )


def download_tinyllama(paths: Paths, downloader: FileDownloader | None = None, force: bool = False) -> Path:
    """Ensure a valid TinyLlama GGUF at ``paths.tinyllama_gguf``; raises ``RuntimeError`` on failure."""
    return _download_gguf(
        target=paths.tinyllama_gguf,
        repo_id=TINYLLAMA_REPO_ID,
        filename=TINYLLAMA_FILENAME,
        label="TinyLlama",
        paths=paths,
        downloader=downloader,
        force=force,
    )


def _pinned_reranker_entries(paths: Paths) -> dict[str, str]:
    prefix = paths.relative(paths.reranker_local_dir).rstrip("/") + "/"
    return {rel[len(prefix) :]: digest for rel, digest in config.PINNED_SHA256.items() if rel.startswith(prefix)}


def _reranker_hashes_valid(directory: Path, paths: Paths) -> tuple[bool, str]:
    for name, expected in _pinned_reranker_entries(paths).items():
        candidate = directory / name
        if not candidate.is_file():
            return False, f"missing pinned file {name}"
        actual = sha256_file(candidate)
        if actual != expected:
            return False, f"SHA-256 mismatch for {name} (expected {expected}, got {actual})"
    return True, ""


def download_reranker(paths: Paths, downloader: SnapshotDownloader | None = None, force: bool = False) -> Path:
    """Ensure a local, hash-verified copy of the cross-encoder at ``paths.reranker_local_dir``."""
    local_dir = paths.reranker_local_dir
    if reranker_copy_complete(local_dir) and not force:
        ok, reason = _reranker_hashes_valid(local_dir, paths)
        if ok:
            print(f"Re-ranker already present: {local_dir}")
            return local_dir
        print(f"Existing re-ranker at {local_dir} failed pin check ({reason}); downloading again.")
    # Download into a sibling ".partial" folder and swap it in only when complete and hash-verified.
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
        ok, reason = _reranker_hashes_valid(partial, paths)
        if not ok:
            raise RuntimeError(
                f"{RERANKER_MODEL} failed config.PINNED_SHA256 verification ({reason}); nothing installed."
            )
        shutil.rmtree(local_dir, ignore_errors=True)
        os.replace(partial, local_dir)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    print(f"Re-ranker ready: {local_dir}")
    return local_dir


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download GGUF generators (and optionally TinyLlama / cross-encoder) for offline use."
    )
    p.add_argument("--reranker", action="store_true", help=f"Also make a local copy of {RERANKER_MODEL}.")
    p.add_argument("--tinyllama", action="store_true", help=f"Also download {TINYLLAMA_FILENAME} to models/llms/.")
    p.add_argument(
        "--skip-phi2", action="store_true", help="Do not download Phi-2 (use with --reranker / --tinyllama)."
    )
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
        if args.tinyllama:
            download_tinyllama(paths, file_downloader, force=args.force)
        if args.reranker:
            download_reranker(paths, snapshot_downloader, force=args.force)
    except (RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
