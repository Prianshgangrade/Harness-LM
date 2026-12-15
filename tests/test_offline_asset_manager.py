"""Unit and integration tests for offline_asset_manager (F01-F04)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

# Register harness pytest fixture automatically for `pytest` test discovery.
from harness.offline_guard import (
    OfflineViolationError,
    offline_guard,  # noqa: F401
    offline_guard_context,
)
from harness_lm.contracts import AssetEntry, EdgeRuntimeError, ErrorCode
from harness_lm.offline_asset_manager import (
    HardwareSettings,
    OfflineAssetManager,
    compute_sha256,
    find_project_root,
    load_edge_config,
    probe_hardware,
    verify_manifest,
    verify_offline_env_active,
    write_manifest,
)


def _write_minimal_config(base_dir: Path, yaml_text: str | None = None) -> Path:
    cfg_dir = base_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "edge_config.yaml"
    if yaml_text is not None:
        cfg_file.write_text(yaml_text, encoding="utf-8")
        return cfg_file

    cfg_file.write_text(
        """
version: 1
offline:
  enforce_env: true
  manifest_path: "models/manifest.json"
hardware:
  profile: "auto"
  max_ram_mb: 4096
  max_vram_mb: 4096
  vram_reserve_mb: 512
  cpu_threads_cap: 4
retriever:
  default_variant: "medqa_ft_int8"
  variants:
    medqa_ft_int8:
      onnx_path: "models/retrievers/medqa_minilm_int8/model_quantized.onnx"
      tokenizer_json: "models/retrievers/medqa_minilm_int8/tokenizer.json"
  max_length: 256
  batch_size: 32
llm:
  default_model: "phi2_q4"
  fallback_compact_model: "tinyllama_q4"
  models:
    phi2_q4:
      gguf_path: "models/llms/phi-2.Q4_K_M.gguf"
      n_ctx: 1024
      max_gpu_layers: 8
    tinyllama_q4:
      gguf_path: "models/llms/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
      n_ctx: 1024
      max_gpu_layers: 0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return cfg_file


def _populate_synthetic_bundle(base_dir: Path) -> Path:
    files = {
        ("medqa_ft_int8_onnx", "onnx_int8", True): base_dir / "models/retrievers/medqa_minilm_int8/model_quantized.onnx",
        ("medqa_ft_tokenizer", "tokenizer", True): base_dir / "models/retrievers/medqa_minilm_int8/tokenizer.json",
        ("phi2_q4_gguf", "gguf_llm", True): base_dir / "models/llms/phi-2.Q4_K_M.gguf",
        ("tinyllama_q4_gguf", "gguf_llm", False): base_dir / "models/llms/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    }
    entries = []
    for (asset_id, kind, required), file_path in files.items():
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(f"synthetic-binary-{asset_id}".encode())
        entries.append(
            AssetEntry(
                asset_id=asset_id,
                kind=kind,
                relative_path=file_path.relative_to(base_dir).as_posix(),
                sha256=compute_sha256(file_path),
                size_bytes=file_path.stat().st_size,
                required=required,
            )
        )
    return write_manifest(entries, base_dir / "models" / "manifest.json")


class TestOfflineAssetManager(unittest.TestCase):
    def test_f01_config_resolves_across_cwd_and_rejects_extra_fields(self) -> None:
        with offline_guard_context(), tempfile.TemporaryDirectory() as tmpdir:
            root = find_project_root()
            prev_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                cfg, resolved_root = load_edge_config()
                self.assertEqual(resolved_root, root)
                self.assertTrue(verify_offline_env_active(cfg.offline))
                resolved_onnx = cfg.resolve_path(cfg.retriever.variants["medqa_ft_int8"].onnx_path, resolved_root)
                self.assertTrue(resolved_onnx.is_absolute())
            finally:
                os.chdir(prev_cwd)

            bad_cfg_path = _write_minimal_config(
                Path(tmpdir),
                "version: 1\nunexpected_key: true\nretriever:\n  variants: {}\nllm:\n  models: {}\n",
            )
            with self.assertRaises(EdgeRuntimeError) as ctx:
                load_edge_config(bad_cfg_path, project_root=Path(tmpdir))
            self.assertEqual(ctx.exception.error.code, ErrorCode.VALIDATION_ERROR)

    def test_f01_offline_guard_blocks_outbound_network(self) -> None:
        import socket

        with offline_guard_context(), self.assertRaises(OfflineViolationError):
            socket.create_connection(("huggingface.co", 443), timeout=1)

    def test_f02_manifest_verification_detects_missing_and_tampered_assets(self) -> None:
        with offline_guard_context(), tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_minimal_config(base)
            manifest_path = _populate_synthetic_bundle(base)

            mgr = OfflineAssetManager.initialize(
                config_path=base / "config" / "edge_config.yaml",
                project_root=base,
                force_cpu=True,
            )
            self.assertTrue(mgr.manifest_report.all_required_valid)
            self.assertGreaterEqual(mgr.cold_start_ms, 0.0)
            self.assertGreaterEqual(mgr.memory_delta_mb, 0.0)

            # Corrupt a required file's contents while keeping exact same byte length
            onnx_file = base / "models/retrievers/medqa_minilm_int8/model_quantized.onnx"
            orig = onnx_file.read_bytes()
            onnx_file.write_bytes(b"X" + orig[1:])
            with self.assertRaises(EdgeRuntimeError) as ctx_corrupt:
                OfflineAssetManager.initialize(
                    config_path=base / "config" / "edge_config.yaml",
                    project_root=base,
                    force_cpu=True,
                )
            self.assertEqual(ctx_corrupt.exception.error.code, ErrorCode.ASSET_CHECKSUM_MISMATCH)

            # Remove required file completely -> actionable ASSET_MISSING (zero downloads)
            onnx_file.unlink()
            hw = probe_hardware(HardwareSettings(profile="cpu_only"), force_cpu=True)
            report_missing = verify_manifest(manifest_path, base, hw)
            self.assertFalse(report_missing.all_required_valid)
            with self.assertRaises(EdgeRuntimeError) as ctx_missing:
                OfflineAssetManager.initialize(
                    config_path=base / "config" / "edge_config.yaml",
                    project_root=base,
                    force_cpu=True,
                )
            self.assertEqual(ctx_missing.exception.error.code, ErrorCode.ASSET_MISSING)
            self.assertIn("Remote download is forbidden" if "Remote" in str(ctx_missing.exception) else "remote downloads", str(ctx_missing.exception))

    def test_f03_hardware_probe_vram_reserve_and_low_ram_fallback(self) -> None:
        with offline_guard_context():
            settings = HardwareSettings(profile="auto", max_ram_mb=4096.0, max_vram_mb=4096.0, vram_reserve_mb=512.0)

            fake_vm_tight = mock.Mock(total=4 * 1024**3, available=2048 * 1024**2)
            with (
                mock.patch("harness_lm.offline_asset_manager.hardware.psutil.virtual_memory", return_value=fake_vm_tight),
                mock.patch("harness_lm.offline_asset_manager.hardware._probe_cuda_device", return_value=(True, "Fake GTX 1650", 4096.0, 256.0)),
                self.assertLogs("harness_lm.offline_asset_manager.hardware", level=logging.WARNING),
            ):
                hw_tight = probe_hardware(settings)
            self.assertEqual(hw_tight.profile_name, "compact_edge")
            self.assertEqual(hw_tight.recommended_n_gpu_layers, 0)

            fake_vm_healthy = mock.Mock(total=16 * 1024**3, available=8192 * 1024**2)
            with (
                mock.patch("harness_lm.offline_asset_manager.hardware.psutil.virtual_memory", return_value=fake_vm_healthy),
                mock.patch("harness_lm.offline_asset_manager.hardware._probe_cuda_device", return_value=(True, "GTX 1650", 4096.0, 3200.0)),
            ):
                hw_gpu = probe_hardware(settings)
            self.assertEqual(hw_gpu.profile_name, "standard_4gb")
            self.assertGreater(hw_gpu.recommended_n_gpu_layers, 0)

            with (
                mock.patch("harness_lm.offline_asset_manager.hardware.psutil.virtual_memory", return_value=fake_vm_healthy),
                mock.patch("torch.cuda.is_available", side_effect=RuntimeError("driver failure")),
                self.assertLogs("harness_lm.offline_asset_manager.hardware", level=logging.WARNING),
            ):
                hw_fallback = probe_hardware(settings)
            self.assertFalse(hw_fallback.cuda_available)
            self.assertEqual(hw_fallback.profile_name, "cpu_only")
            self.assertEqual(hw_fallback.recommended_n_gpu_layers, 0)

    def test_f03_compact_profile_routes_to_tinyllama_and_caps_gpu_layers(self) -> None:
        with offline_guard_context(), tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_minimal_config(base)
            _populate_synthetic_bundle(base)

            fake_vm_tight = mock.Mock(total=4 * 1024**3, available=2048 * 1024**2)
            with mock.patch("harness_lm.offline_asset_manager.hardware.psutil.virtual_memory", return_value=fake_vm_tight):
                mgr = OfflineAssetManager.initialize(
                    config_path=base / "config" / "edge_config.yaml",
                    project_root=base,
                    force_cpu=True,
                )
            model_id, _spec, gguf_path, gpu_layers = mgr.resolve_llm_spec()
            self.assertEqual(model_id, "tinyllama_q4")
            self.assertTrue(gguf_path.exists())
            self.assertEqual(gpu_layers, 0)

            # Unknown variant & unbundled reranker raise structured EdgeRuntimeError
            with self.assertRaises(EdgeRuntimeError) as ctx_var:
                mgr.resolve_retriever_paths("nonexistent")
            self.assertEqual(ctx_var.exception.error.code, ErrorCode.VALIDATION_ERROR)

            with self.assertRaises(EdgeRuntimeError) as ctx_rerank:
                mgr.resolve_reranker_dir()
            self.assertEqual(ctx_rerank.exception.error.code, ErrorCode.ASSET_MISSING)

    @pytest.mark.usefixtures("offline_guard")
    def test_f04_real_repo_bundle_and_manifest_verify_offline(self) -> None:
        root = find_project_root()
        manifest_path = root / "models" / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("Run `python scripts/prepare_offline_bundle.py` first.")

        mgr = OfflineAssetManager.initialize(project_root=root, strict=True)
        self.assertTrue(mgr.manifest_report.all_required_valid)
        self.assertLessEqual(mgr.manifest_report.cold_start_verify_ms, 5000.0)
        onnx_path, tok_path = mgr.resolve_retriever_paths()
        self.assertTrue(onnx_path.exists())
        self.assertTrue(tok_path.exists())
        _, _, gguf_path, _ = mgr.resolve_llm_spec()
        self.assertTrue(gguf_path.exists())
        idx_dir = mgr.resolve_index_dir("medqa_val")
        self.assertIn("medqa_val_", str(idx_dir))

        proc = subprocess.run(
            [sys.executable, "scripts/prepare_offline_bundle.py", "--check-only"],
            check=False,
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
