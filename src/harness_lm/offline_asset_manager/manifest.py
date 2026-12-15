"""Cryptographic SHA-256 + byte-size asset manifest loader and verifier."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from harness_lm.contracts import (
    AssetEntry,
    AssetManifest,
    AssetManifestReport,
    AssetStatus,
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    HardwareProfile,
)
from harness_lm.offline_asset_manager.config import verify_offline_env_active


def compute_sha256(file_path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute hex SHA-256 checksum for a local file using Python's C digest path when available."""
    path = Path(file_path)
    with path.open("rb") as handle:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(handle, "sha256").hexdigest()
        hasher = hashlib.sha256()
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(chunk)
        return hasher.hexdigest()


def load_manifest(manifest_path: str | Path) -> AssetManifest:
    """Read and validate models/manifest.json with strict Pydantic v2 checks."""
    path = Path(manifest_path)
    if not path.exists():
        raise EdgeRuntimeError(
            EdgeError(
                code=ErrorCode.ASSET_MISSING,
                component="offline-asset-manager",
                message=(
                    f"Model manifest not found at '{path}'. "
                    "Run `python scripts/prepare_offline_bundle.py` while preparing the offline bundle."
                ),
                recoverable=False,
                details={"manifest_path": str(path)},
            )
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return AssetManifest.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        raise EdgeRuntimeError(
            EdgeError(
                code=ErrorCode.VALIDATION_ERROR,
                component="offline-asset-manager",
                message=f"Invalid asset manifest at '{path}': {exc}",
                recoverable=False,
                details={"manifest_path": str(path)},
            )
        ) from exc


def write_manifest(entries: list[AssetEntry], manifest_path: str | Path) -> Path:
    """Persist a validated AssetManifest JSON file cleanly to disk."""
    target = Path(manifest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = AssetManifest(
        schema_version=1,
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        assets=entries,
    )
    target.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return target


def verify_manifest(
    manifest_path: str | Path,
    project_root: str | Path,
    hardware: HardwareProfile,
    verify_hashes: bool = True,
) -> AssetManifestReport:
    """Verify byte sizes and SHA-256 digests of every entry in models/manifest.json."""
    t0 = time.perf_counter()
    root = Path(project_root).resolve()
    manifest_file = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_file)

    statuses: list[AssetStatus] = []
    all_required_valid = True

    for entry in manifest.assets:
        resolved = (root / entry.relative_path).resolve()
        if not resolved.exists():
            err = EdgeError(
                code=ErrorCode.ASSET_MISSING,
                component="offline-asset-manager",
                message=(
                    f"Local asset '{entry.asset_id}' missing at '{resolved}'. "
                    "Re-prepare offline bundle; remote downloads are disabled."
                ),
                recoverable=not entry.required,
                details={"asset_id": entry.asset_id, "expected_path": str(resolved)},
            )
            statuses.append(
                AssetStatus(
                    asset_id=entry.asset_id,
                    exists=False,
                    verified_sha256=False,
                    actual_size_bytes=0,
                    resolved_path=str(resolved),
                    error=err,
                )
            )
            if entry.required:
                all_required_valid = False
            continue

        actual_size = int(resolved.stat().st_size)
        if actual_size != entry.size_bytes:
            err = EdgeError(
                code=ErrorCode.ASSET_CHECKSUM_MISMATCH,
                component="offline-asset-manager",
                message=(
                    f"Size mismatch for '{entry.asset_id}': expected {entry.size_bytes} bytes, "
                    f"found {actual_size} bytes at '{resolved}'."
                ),
                recoverable=False,
                details={
                    "asset_id": entry.asset_id,
                    "expected_size": entry.size_bytes,
                    "actual_size": actual_size,
                },
            )
            statuses.append(
                AssetStatus(
                    asset_id=entry.asset_id,
                    exists=True,
                    verified_sha256=False,
                    actual_size_bytes=actual_size,
                    resolved_path=str(resolved),
                    error=err,
                )
            )
            if entry.required:
                all_required_valid = False
            continue

        verified_sha256 = True
        err_obj = None
        if verify_hashes:
            actual_digest = compute_sha256(resolved)
            if actual_digest != entry.sha256:
                verified_sha256 = False
                err_obj = EdgeError(
                    code=ErrorCode.ASSET_CHECKSUM_MISMATCH,
                    component="offline-asset-manager",
                    message=(
                        f"SHA-256 checksum mismatch for '{entry.asset_id}' at '{resolved}'. "
                        "Artifact may be corrupted."
                    ),
                    recoverable=False,
                    details={
                        "asset_id": entry.asset_id,
                        "expected_sha256": entry.sha256,
                        "actual_sha256": actual_digest,
                    },
                )
                if entry.required:
                    all_required_valid = False

        statuses.append(
            AssetStatus(
                asset_id=entry.asset_id,
                exists=True,
                verified_sha256=verified_sha256,
                actual_size_bytes=actual_size,
                resolved_path=str(resolved),
                error=err_obj,
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AssetManifestReport(
        offline_env_enforced=verify_offline_env_active(),
        manifest_path=str(manifest_file),
        all_required_valid=all_required_valid,
        hardware=hardware,
        assets=statuses,
        cold_start_verify_ms=round(elapsed_ms, 2),
    )
