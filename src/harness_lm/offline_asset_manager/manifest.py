"""Asset manifest (`models/manifest.json`, context/03 section 8) and its verifier (context/04 section 8).

The manifest is an integrity record *since bundling*: it is generated from the files on disk and is writable by the
same user, so it is not a signature and not an authenticity check. Authenticity of third-party downloads comes from
`config.PINNED_SHA256` (enforced by `scripts/download_model.py` and `scripts/prepare_offline_bundle.py`).

Known limit (documented in README): hashes are cached per process on (resolved path, size, mtime_ns), so a same-size
replacement with a restored mtime inside one running process is not re-hashed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from harness_lm.config import Paths
from harness_lm.contracts import AssetStatus
from harness_lm.errors import AssetError, ErrorCode
from harness_lm.offline_asset_manager.edge_config import RelPath

__all__ = [
    "MANIFEST_SCHEMA",
    "MODEL_KINDS",
    "AssetVerifier",
    "Manifest",
    "ManifestEntry",
    "entry_for",
    "load_manifest",
    "sha256_file",
    "write_manifest",
]

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA = "harness-lm.manifest.v1"
AssetKind = Literal["encoder_onnx", "tokenizer", "gguf", "reranker_file", "corpus"]
MODEL_KINDS: frozenset[str] = frozenset({"encoder_onnx", "tokenizer", "gguf", "reranker_file"})


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(min_length=1)
    kind: AssetKind
    path: RelPath
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["harness-lm.manifest.v1"] = Field(MANIFEST_SCHEMA, alias="schema")
    created_utc: str
    entries: list[ManifestEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique(self) -> Manifest:
        for attr in ("path", "asset_id"):
            seen: set[str] = set()
            for entry in self.entries:
                value = getattr(entry, attr)
                if value in seen:
                    raise ValueError(f"duplicate {attr} {value!r} in manifest")
                seen.add(value)
        return self

    def by_path(self) -> dict[str, ManifestEntry]:
        return {e.path: e for e in self.entries}


def sha256_file(path: str | Path, chunk_size: int = 4 << 20) -> str:
    """Streaming SHA-256 (constant memory) of a file, lowercase hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _invalid(path: Path, msg: str) -> AssetError:
    return AssetError(
        f"Invalid asset manifest {path}: {msg}",
        code=ErrorCode.MANIFEST_INVALID,
        component="manifest",
        details={"path": str(path)},
    )


def load_manifest(path: str | Path) -> Manifest | None:
    """The manifest at `path`; None when missing; AssetError(MANIFEST_INVALID) on bad JSON / schema / duplicates."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _invalid(p, f"not readable JSON ({exc})") from None
    try:
        return Manifest.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {"loc": (), "msg": str(exc)}
        loc = ".".join(str(x) for x in first.get("loc", ()))
        raise _invalid(p, f"{loc}: {first.get('msg', '')}") from None


def write_manifest(entries: Sequence[ManifestEntry], path: str | Path) -> Path:
    """Write entries (sorted by path) atomically: temp file in the same folder + os.replace."""
    p = Path(path)
    manifest = Manifest(
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        entries=sorted(entries, key=lambda e: e.path),
    )  # validates uniqueness
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest.model_dump(mode="json", by_alias=True), indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=p.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return p


def entry_for(path: Path, *, asset_id: str, kind: str, paths: Paths | None = None) -> ManifestEntry:
    """Manifest entry (relative POSIX path, SHA-256, size) of an existing file under the root."""
    p = paths or Paths()
    file = Path(path)
    return ManifestEntry(
        asset_id=asset_id,
        kind=kind,  # type: ignore[arg-type]
        path=p.relative(file),
        sha256=_cached_sha256(file.resolve(), file.stat()),
        size_bytes=file.stat().st_size,
    )


# ------------------------------------------------------------------------------------------------ hash cache
_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_HASH_LOCK = threading.Lock()


def _cached_sha256(resolved: Path, st: os.stat_result) -> str:
    key = (str(resolved), st.st_size, st.st_mtime_ns)
    with _HASH_LOCK:
        hit = _HASH_CACHE.get(key)
    if hit is not None:
        return hit
    digest = sha256_file(resolved)  # module global on purpose: tests spy on it
    with _HASH_LOCK:
        _HASH_CACHE[key] = digest
    return digest


def _clear_hash_cache() -> None:
    with _HASH_LOCK:
        _HASH_CACHE.clear()


# ------------------------------------------------------------------------------------------------ verifier
class AssetVerifier:
    """Applies the verification table of context/04 section 8 to loaded assets. `check` never raises."""

    def __init__(
        self,
        manifest: Manifest | None,
        *,
        verify: bool = True,
        strict: bool = False,
        paths: Paths | None = None,
        manifest_error: str | None = None,
    ) -> None:
        self.manifest = manifest
        self.verify = verify
        self.strict = strict
        self.paths = paths or Paths()
        # set when the manifest file exists but is invalid -> MANIFEST_INVALID for every asset
        self.manifest_error = manifest_error
        self._by_path = manifest.by_path() if manifest is not None else {}
        self._warned: set[str] = set()

    @classmethod
    def from_path(
        cls, manifest_path: str | Path, *, verify: bool = True, strict: bool = False, paths: Paths | None = None
    ) -> AssetVerifier:
        """Verifier for the manifest file at `manifest_path` (missing -> no manifest; invalid -> every asset refused)."""
        try:
            manifest = load_manifest(manifest_path)
        except AssetError as exc:
            return cls(None, verify=verify, strict=strict, paths=paths, manifest_error=exc.message)
        return cls(manifest, verify=verify, strict=strict, paths=paths)

    @property
    def manifest_present(self) -> bool:
        return self.manifest is not None or self.manifest_error is not None

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(msg)

    def _rel(self, path: Path) -> str:
        try:
            return self.paths.relative(path)
        except ValueError:
            return Path(path).as_posix()

    def check(self, path: Path, *, asset_id: str) -> AssetStatus:
        """Status of one asset under the current policy (verify/strict), context/04 section 8."""
        path = Path(path)
        rel = self._rel(path)
        entry = self._by_path.get(rel)
        kind = entry.kind if entry is not None else ("corpus" if asset_id.startswith("corpus:") else "model")
        is_model = kind != "corpus"

        def status(*, usable: bool, code: ErrorCode | None, message: str, verified: bool = False) -> AssetStatus:
            return AssetStatus(
                asset_id=asset_id,
                path=rel,
                exists=exists,
                size_bytes=size,
                in_manifest=entry is not None,
                verified=verified,
                usable=usable,
                code=code,
                message=message,
            )

        try:
            st = path.stat()
            exists = path.is_file()
        except OSError:
            st, exists = None, False
        size = st.st_size if (st is not None and exists) else 0
        if not exists or st is None:
            return status(usable=False, code=ErrorCode.ASSET_MISSING, message=f"{rel} not found")
        if not self.verify:
            self._warn_once("verify-off", "manifest.verify is false: assets are loaded unverified.")
            return status(usable=True, code=None, message="unverified (manifest.verify = false)")
        if self.manifest_error is not None:
            return status(usable=False, code=ErrorCode.MANIFEST_INVALID, message=self.manifest_error)
        if self.manifest is None:
            if is_model and self.strict:
                return status(
                    usable=False,
                    code=ErrorCode.MANIFEST_MISSING,
                    message=f"strict mode: no manifest at {self._rel(self.paths.manifest)}",
                )
            self._warn_once(
                "no-manifest",
                f"No asset manifest at {self._rel(self.paths.manifest)}: assets are loaded unverified "
                "(run scripts/prepare_offline_bundle.py).",
            )
            return status(usable=True, code=None, message="unverified (no manifest)")
        if entry is None:
            if is_model and self.strict:
                return status(
                    usable=False, code=ErrorCode.ASSET_NOT_IN_MANIFEST, message=f"strict mode: {rel} not in manifest"
                )
            if is_model:
                self._warn_once(f"no-entry:{rel}", f"{rel} has no manifest entry: loaded unverified.")
            return status(usable=True, code=None, message="unverified (no manifest entry)")
        if size != entry.size_bytes:
            return status(
                usable=False,
                code=ErrorCode.ASSET_CHECKSUM_MISMATCH,
                message=f"{rel}: size {size} differs from the manifest ({entry.size_bytes})",
            )
        try:
            digest = _cached_sha256(path.resolve(), st)
        except OSError as exc:
            return status(usable=False, code=ErrorCode.ASSET_MISSING, message=f"{rel} not readable: {exc}")
        if digest != entry.sha256:
            return status(
                usable=False,
                code=ErrorCode.ASSET_CHECKSUM_MISMATCH,
                message=f"{rel}: SHA-256 differs from the manifest",
            )
        return status(usable=True, code=None, message="verified", verified=True)

    def require(self, path: Path, *, asset_id: str) -> AssetStatus:
        """`check`, raising AssetError (code from the status) when the asset is not usable."""
        st = self.check(path, asset_id=asset_id)
        if not st.usable:
            raise AssetError(
                f"Asset {asset_id} refused: {st.message}",
                code=st.code or ErrorCode.ASSET_MISSING,
                component="offline_asset_manager",
                details={"asset_id": asset_id, "path": st.path},
            )
        return st
