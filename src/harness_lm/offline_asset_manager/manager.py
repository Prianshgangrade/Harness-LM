"""OfflineAssetManager: the single place that verifies and selects local assets (context/02 section 8, 04 sections 8-9).

It resolves configured assets against the repository root, verifies every loaded asset against the manifest policy,
chooses the LLM among installed and usable models only, computes the GPU-layer budget from a torch-free probe, and is
the ONLY code that verifies the local cross-encoder copy (`reranker_dir`).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from harness_lm import offline
from harness_lm.config import Paths, StudentVariant, resolve_encode_workers, student_variants
from harness_lm.contracts import AssetReport, AssetStatus
from harness_lm.errors import AssetError, ConfigError, ErrorCode, GeneratorUnavailableError
from harness_lm.offline_asset_manager.edge_config import EdgeConfig, LLMEntry, load_edge_config
from harness_lm.offline_asset_manager.hardware import HardwareReport, gpu_layers_for, probe_hardware
from harness_lm.offline_asset_manager.manifest import AssetVerifier

if TYPE_CHECKING:
    from harness_lm.edge_llm_engine import EdgeLLMEngine
    from harness_lm.onnx_utils import OnnxEncoder

__all__ = ["PROFILES", "LLMChoice", "OfflineAssetManager"]

logger = logging.getLogger(__name__)

PROFILES = ("auto", "default", "compact", "cpu_only")
_MIB = 1024.0 * 1024.0


class LLMChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str | None
    entry: LLMEntry | None = None
    path: str | None = None  # repository-relative POSIX path of the GGUF
    n_gpu_layers: int = 0
    reason: str = ""
    warnings: list[str] = []


class OfflineAssetManager:
    def __init__(
        self,
        config: EdgeConfig | None = None,
        *,
        paths: Paths | None = None,
        probe: Callable[..., HardwareReport] = probe_hardware,
    ) -> None:
        self.paths = paths or Paths()
        self.config = config if config is not None else load_edge_config(paths=self.paths)
        self._probe = probe
        self._hardware: HardwareReport | None = None
        self.verifier = AssetVerifier.from_path(
            self.paths.manifest,
            verify=self.config.manifest.verify,
            strict=self.config.manifest.strict,
            paths=self.paths,
        )
        self.cold_start_ms: dict[str, float] = {}
        self.llm_reason: str = ""

    @classmethod
    def from_config(cls, path: str | Path | None = None, *, paths: Paths | None = None) -> OfflineAssetManager:
        p = paths or Paths()
        return cls(load_edge_config(path, paths=p), paths=p)

    # ------------------------------------------------------------------------------------------ hardware
    def hardware(self) -> HardwareReport:
        """Cached probe; the GPU is probed only when some configured model may use GPU layers."""
        if self._hardware is None:
            want_gpu = any(m.max_gpu_layers > 0 for m in self.config.llm.models.values())
            self._hardware = self._probe(want_gpu=want_gpu)
        return self._hardware

    # ------------------------------------------------------------------------------------------ encoders
    def _variant(self, key: str) -> StudentVariant:
        entry = self.config.retriever.encoders[key]
        labels = {v.key: v.label for v in student_variants(self.paths)}
        return StudentVariant(
            key=key,
            label=labels.get(key, key),
            onnx_path=self.config.resolve(entry.onnx, self.paths),
            hf_dir=self.config.resolve(entry.tokenizer_dir, self.paths),
        )

    def _encoder_statuses(self, key: str) -> tuple[AssetStatus, AssetStatus]:
        v = self._variant(key)
        return (
            self.verifier.check(v.onnx_path, asset_id=f"encoder:{key}:onnx"),
            self.verifier.check(v.tokenizer_json, asset_id=f"encoder:{key}:tokenizer"),
        )

    def encoder_variant(self, key: str | None = None) -> StudentVariant:
        """The verified encoder `key` (AssetError if missing/refused). `key` None -> the configured default, falling
        back (with a warning) to the next usable encoder in config order; none usable -> AssetError."""
        encoders = self.config.retriever.encoders
        if key is not None:
            if key not in encoders:
                raise AssetError(
                    f"Unknown encoder {key!r}; configured: {sorted(encoders)}.",
                    code=ErrorCode.ASSET_MISSING,
                    component="offline_asset_manager",
                    details={"encoder": key},
                )
            for st in self._encoder_statuses(key):
                if not st.usable:
                    raise AssetError(
                        f"Encoder {key} unavailable: {st.message}",
                        code=st.code or ErrorCode.ASSET_MISSING,
                        component="offline_asset_manager",
                        details={"encoder": key, "asset_id": st.asset_id, "path": st.path},
                    )
            return self._variant(key)
        default = self.config.retriever.default_encoder
        order = [default] + [k for k in encoders if k != default]
        problems: list[str] = []
        for candidate in order:
            bad = [st for st in self._encoder_statuses(candidate) if not st.usable]
            if not bad:
                if candidate != default:
                    logger.warning("Default encoder %s unavailable (%s); using %s.", default, problems[0], candidate)
                return self._variant(candidate)
            problems.append(f"{candidate}: {bad[0].message}")
        raise AssetError(
            "No usable encoder: " + "; ".join(problems),
            code=ErrorCode.ASSET_MISSING,
            component="offline_asset_manager",
            details={"problems": problems},
        )

    def load_encoder(self, key: str | None = None, *, workers: int | None = None) -> OnnxEncoder:
        from harness_lm.onnx_utils import OnnxEncoder  # lazy: onnxruntime only when an encoder is loaded

        variant = self.encoder_variant(key)
        t0 = time.perf_counter()
        encoder = OnnxEncoder(
            variant.onnx_path,
            variant.hf_dir,
            max_length=self.config.retriever.max_length,
            workers=resolve_encode_workers(workers, self.config.retriever.encode_workers),
        )
        self.cold_start_ms[f"encoder:{variant.key}"] = (time.perf_counter() - t0) * 1000.0
        return encoder

    # ------------------------------------------------------------------------------------------ LLMs
    def _llm_path(self, model_id: str) -> Path:
        return self.config.resolve(self.config.llm.models[model_id].gguf, self.paths)

    def installed_llms(self) -> dict[str, AssetStatus]:
        """Configured models whose GGUF file exists, with their verification status (config order)."""
        out: dict[str, AssetStatus] = {}
        for model_id in self.config.llm.models:
            path = self._llm_path(model_id)
            if path.is_file():
                out[model_id] = self.verifier.check(path, asset_id=f"llm:{model_id}")
        return out

    def _choice(self, model_id: str, reason: str, warnings: list[str], profile: str) -> LLMChoice:
        entry = self.config.llm.models[model_id]
        path = self._llm_path(model_id)
        size_mb = path.stat().st_size / _MIB if path.is_file() else 0.0
        hw = self.hardware()
        gpu = None if profile == "cpu_only" else hw.gpu
        layers = gpu_layers_for(entry, size_mb, gpu, hw.llama_gpu_offload, self.config.hardware.vram_reserve_mb)
        return LLMChoice(
            model_id=model_id,
            entry=entry,
            path=entry.gguf,
            n_gpu_layers=layers,
            reason=reason,
            warnings=warnings,
        )

    def select_llm(self, requested: str | None = None, *, profile: str | None = None) -> LLMChoice:
        """Choose the LLM among installed, usable models (context/04 section 9)."""
        llm = self.config.llm
        prof = profile or self.config.hardware.profile
        if prof not in PROFILES:
            raise ConfigError(f"Unknown hardware profile {prof!r}; expected one of {PROFILES}.", component="assets")
        installed = self.installed_llms()
        usable = [m for m, st in installed.items() if st.usable]
        if requested is not None:
            if requested not in llm.models:
                raise AssetError(
                    f"Unknown model {requested!r}; configured: {sorted(llm.models)}.",
                    code=ErrorCode.ASSET_MISSING,
                    component="offline_asset_manager",
                    details={"model_id": requested},
                )
            st = installed.get(requested)
            if st is None:
                raise AssetError(
                    f"Model {requested} is not installed ({llm.models[requested].gguf} missing).",
                    code=ErrorCode.ASSET_MISSING,
                    component="offline_asset_manager",
                    details={"model_id": requested, "path": llm.models[requested].gguf},
                )
            if not st.usable:
                raise AssetError(
                    f"Model {requested} refused: {st.message}",
                    code=st.code or ErrorCode.ASSET_MISSING,
                    component="offline_asset_manager",
                    details={"model_id": requested, "path": st.path},
                )
            return self._choice(requested, "requested", [], prof)

        warnings: list[str] = []
        compact = llm.compact_model
        chosen = llm.default_model
        reason = f"default model ({prof} profile)"
        if prof == "compact":
            if compact is not None and compact in usable:
                chosen, reason = compact, "compact profile"
            else:
                warnings.append(f"compact profile: no usable compact model ({compact}); keeping {chosen}")
        elif prof == "auto" and chosen in usable:
            headroom = self.config.hardware.ram_headroom_mb
            available = self.hardware().available_ram_mb
            need = llm.models[chosen].min_free_ram_mb + headroom
            if available < need:
                fits = (
                    compact is not None
                    and compact in usable
                    and available >= llm.models[compact].min_free_ram_mb + headroom
                )
                if fits and compact is not None:
                    chosen, reason = compact, f"low RAM ({available:.0f} MB available < {need} MB)"
                else:
                    warnings.append(
                        f"low RAM ({available:.0f} MB available < {need} MB) and no usable compact model; "
                        f"keeping {chosen}"
                    )
        if chosen not in usable:
            st = installed.get(chosen)
            why = st.message if st is not None else f"{llm.models[chosen].gguf} not installed"
            if not usable:
                reason = f"no usable model ({chosen}: {why}); retrieval-only"
                self.llm_reason = reason
                return LLMChoice(model_id=None, reason=reason, warnings=warnings)
            fallback = usable[0]
            warnings.append(f"{chosen} unavailable ({why}); using {fallback}")
            chosen, reason = fallback, "fallback: first usable model"
        self.llm_reason = reason
        return self._choice(chosen, reason, warnings, prof)

    def load_llm(self, requested: str | None = None, **overrides: Any) -> EdgeLLMEngine | None:
        """Load the selected LLM. `requested` None: returns None (reason logged) when nothing is usable or llama_cpp
        is unavailable; explicit `requested` that cannot load -> AssetError / GeneratorUnavailableError."""
        choice = self.select_llm(requested)
        for w in choice.warnings:
            logger.warning(w)
        if choice.model_id is None:
            logger.warning("No LLM loaded: %s", choice.reason)
            return None
        path = self._llm_path(choice.model_id)
        self.verifier.require(path, asset_id=f"llm:{choice.model_id}")
        s = self.config.generation_settings(choice.model_id, self.paths)
        from harness_lm.edge_llm_engine import EdgeLLMEngine  # lazy: llama_cpp only when a model is loaded

        kwargs: dict[str, Any] = {
            "model_id": choice.model_id,
            "template": s.template,
            "n_ctx": s.n_ctx,
            "n_threads": s.n_threads,
            "n_gpu_layers": choice.n_gpu_layers,
            "n_batch": s.n_batch,
            "seed": s.seed,
            "use_mmap": s.use_mmap,
            "timeout_s": s.generation_timeout_s,
            "mcq_style": s.mcq_style,
            "mcq_max_tokens": s.mcq_max_tokens,
            "lock_wait_timeout_s": s.lock_wait_timeout_s,
        }
        kwargs.update(overrides)
        t0 = time.perf_counter()
        try:
            engine = EdgeLLMEngine(path, **kwargs)
        except GeneratorUnavailableError as exc:
            if requested is not None:
                raise
            self.llm_reason = f"llama.cpp unavailable: {exc.message}"
            logger.warning("No LLM loaded: %s", self.llm_reason)
            return None
        self.cold_start_ms[f"llm:{choice.model_id}"] = (time.perf_counter() - t0) * 1000.0
        return engine

    # ------------------------------------------------------------------------------------------ reranker
    def _reranker_files(self) -> tuple[Path, list[Path]]:
        d = self.config.resolve(self.config.retriever.reranker.local_dir, self.paths)
        files = sorted(p for p in d.rglob("*") if p.is_file()) if d.is_dir() else []
        return d, files

    def reranker_dir(self) -> Path | None:
        """The verified local cross-encoder folder, or None (+ logged reason) when missing or any file is refused.
        Every file of the folder is checked (context/04 section 8); this is the only place it is verified."""
        d, files = self._reranker_files()
        if not files:
            logger.info(
                "Cross-encoder copy not found at %s (run scripts/prepare_offline_bundle.py --fetch-reranker).", d
            )
            return None
        for f in files:
            st = self.verifier.check(f, asset_id=f"reranker:{f.relative_to(d).as_posix()}")
            if not st.usable:
                logger.warning("Cross-encoder copy refused: %s", st.message)
                return None
        return d

    # ------------------------------------------------------------------------------------------ report
    def _configured_assets(self) -> list[AssetStatus]:
        out: list[AssetStatus] = []
        for key in self.config.retriever.encoders:
            out.extend(self._encoder_statuses(key))
        for model_id in self.config.llm.models:
            out.append(self.verifier.check(self._llm_path(model_id), asset_id=f"llm:{model_id}"))
        d, files = self._reranker_files()
        if files:
            out.extend(self.verifier.check(f, asset_id=f"reranker:{f.relative_to(d).as_posix()}") for f in files)
        else:
            out.append(self.verifier.check(d, asset_id="reranker"))
        return out

    def report(self) -> AssetReport:
        try:
            llm: dict[str, Any] = self.select_llm().model_dump(mode="json")
        except Exception as exc:  # report must not fail
            llm = {"model_id": None, "reason": str(exc)}

        def rel(p: Path) -> str:
            try:
                return self.paths.relative(p)
            except ValueError:
                return str(p)

        return AssetReport(
            config_path=rel(self.paths.edge_config),
            manifest_path=rel(self.paths.manifest),
            manifest_present=self.verifier.manifest_present,
            strict=self.config.manifest.strict,
            assets=self._configured_assets(),
            hardware=self.hardware().model_dump(mode="json"),
            llm=llm,
            offline_env=offline.offline_env_active(),
            socket_guard=offline.socket_guard_active(),
            cold_start_ms=dict(self.cold_start_ms),
        )
