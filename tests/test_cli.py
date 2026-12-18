"""Tests of the cli area: `harness_lm.cli`, `rag_pipeline.py`, `scripts/download_model.py`, `scripts/check_gpu.py`
(feature ids CLI-001 .. CLI-012).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FakeEncoder, FakeGenerator

from harness_lm import cli, config
from harness_lm import data as data_mod
from harness_lm.config import Paths, RetrievalSettings
from harness_lm.contracts import RagQueryResponse, RetrieveResponse
from harness_lm.hybrid_retriever import HybridRetriever
from harness_lm.offline_asset_manager import EdgeConfig, OfflineAssetManager
from harness_lm.offline_asset_manager.manifest import ManifestEntry, sha256_file, write_manifest
from harness_lm.rag_orchestrator import RagOrchestrator

REPO_ROOT = Path(__file__).resolve().parents[1]
PHI2_PINNED_SHA256 = "324356668fa5ba9f4135de348447bb2bbe2467eaa1b8fcfb53719de62fbd2499"


def _src_env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else src
    env.update(extra)
    return env


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_shim():
    path = REPO_ROOT / "rag_pipeline.py"
    spec = importlib.util.spec_from_file_location("rag_pipeline_under_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _examples(n: int, tag: str) -> list[data_mod.MedQAExample]:
    return [
        data_mod.MedQAExample(
            question=f"Unique {tag} clinical scenario number {i} evaluating organ system {i % 5}?",
            answer=f"OptA {tag}{i}",
            answer_idx="A",
            options=(
                ("A", f"OptA {tag}{i}"),
                ("B", f"OptB {tag}{i}"),
                ("C", f"OptC {tag}{i}"),
                ("D", f"OptD {tag}{i}"),
            ),
            meta_info=f"{tag}-{i}",
        )
        for i in range(n)
    ]


@pytest.fixture
def croot(tmp_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HARNESS_LM_ROOT", str(tmp_root))
    return tmp_root


# ================================================================================================ CLI-001
def test_CLI_001_info_reports_root_config_corpus_encoders_llms_manifest_offline_workers(croot: Path, capsys) -> None:
    assert cli.main(["info", "--json"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert Path(payload["root"]).resolve() == croot.resolve()
    assert payload["config_valid"] is True
    assert payload["default_corpus"] == config.DEFAULT_CORPUS
    assert payload["corpus_fallback"] is True
    assert payload["effective_corpus"] == config.CORPUS_MEDQA_MEMORY_DEMO
    assert {"medqa_ft", "distilled"}.issubset(payload["encoders"])
    assert "phi2" in payload["llms"]
    assert "selected_llm" in payload and "reason" in payload["selected_llm"]
    assert "manifest" in payload and payload["manifest"]["present"] is False
    assert payload["offline_env"] is True
    assert isinstance(payload["threads"], int) and payload["threads"] >= 1
    assert isinstance(payload["encode_workers"], int) and payload["encode_workers"] >= 1

    # Human text mode also succeeds and invalid YAML config marks config_valid=False with exit 0
    bad_cfg = croot / "bad.yaml"
    bad_cfg.write_text("retriever: [invalid\n", encoding="utf-8")
    assert cli.main(["info", "--config", str(bad_cfg), "--json"]) == 0
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["config_valid"] is False
    assert bad_payload["config_error"]

    assert cli.main(["info"]) == 0
    text_out = capsys.readouterr().out
    assert "HARNESS-LM info" in text_out
    assert "medqa_ft" in text_out and "Threads:" in text_out


def test_CLI_001_info_subprocess_from_other_cwd_resolves_repo_root(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "harness_lm.cli", "info", "--json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_src_env(),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert Path(payload["root"]).resolve() == REPO_ROOT.resolve()
    assert payload["encoders"]["medqa_ft"]["usable"] is True


# ================================================================================================ CLI-002
def test_CLI_002_ask_no_generate_prints_ranked_passages_and_json_retrieve_response(croot: Path, capsys) -> None:
    assert cli.main(["ask", "INT8 dynamic quantization", "--no-generate", "--corpus", "demo"]) == 0
    out = capsys.readouterr().out
    assert "Corpus: demo" in out
    assert "cosine=" in out and "bm25=" in out

    assert cli.main(["ask", "INT8 dynamic quantization", "--no-generate", "--corpus", "demo", "--json"]) == 0
    raw = capsys.readouterr().out
    resp = RetrieveResponse.model_validate_json(raw)
    assert resp.corpus == "demo"
    assert len(resp.passages) >= 1


def test_CLI_002_custom_txt_corpus_uses_custom_hash_key_and_global_debug_flag(croot: Path, capsys) -> None:
    custom_file = croot / "my_notes.txt"
    custom_file.write_text(
        "Metformin suppresses hepatic gluconeogenesis via AMPK.\n\nInsulin lowers blood glucose.\n",
        encoding="utf-8",
    )
    assert cli.main(["ask", "hepatic gluconeogenesis", "--corpus", str(custom_file), "--no-generate", "--json"]) == 0
    resp = RetrieveResponse.model_validate_json(capsys.readouterr().out)
    assert re.match(config.CUSTOM_CORPUS_KEY_RE, resp.corpus)
    assert any("Metformin" in p.text for p in resp.passages)

    assert cli.main(["--debug", "INT8 dynamic quantization", "--no-generate", "--corpus", "demo"]) == 0
    assert "Corpus: demo" in capsys.readouterr().out


def test_CLI_002_subprocess_from_other_cwd(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "harness_lm.cli", "ask", "INT8 quantization", "--no-generate", "--corpus", "demo"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_src_env(),
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert "cosine=" in proc.stdout and "bm25=" in proc.stdout


def test_CLI_002_ask_generating_json_emits_rag_query_response(
    croot: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    assets = OfflineAssetManager(EdgeConfig(), paths=Paths(root=croot))
    gen = FakeGenerator(["Short answer [1]."], model_id="phi2", template="phi2")
    enc = FakeEncoder()
    retriever = HybridRetriever(assets, settings=RetrievalSettings(index_type="flat"), encoder_factory=lambda _k: enc)
    orc = RagOrchestrator(assets, retriever, gen)
    monkeypatch.setattr(RagOrchestrator, "from_config", classmethod(lambda cls, *a, **kw: orc))

    assert cli.main(["ask", "INT8 quantization", "--corpus", "demo", "--no-abstain", "--json"]) == 0
    resp = RagQueryResponse.model_validate_json(capsys.readouterr().out)
    assert resp.answer == "Short answer [1]."
    assert resp.cited_indices == [1]


# ================================================================================================ CLI-003
def test_CLI_003_missing_or_bad_manifest_llm_degrades_to_retrieval_only_exit_0(
    croot: Path, tmp_path: Path, capsys
) -> None:
    # Missing GGUF in croot
    assert cli.main(["ask", "INT8 quantization", "--corpus", "demo"]) == 0
    captured = capsys.readouterr()
    assert "Generation unavailable" in captured.err
    assert "retrieval-only" in captured.out + captured.err

    # Manifest-mismatched GGUF in croot (encoders present) also degrades cleanly with exit 0
    (croot / "models").mkdir(exist_ok=True)
    (croot / "models" / config.PHI2_FILENAME).write_bytes(b"GGUFbad")
    write_manifest(
        [
            ManifestEntry(
                asset_id="llm:phi2",
                kind="gguf",
                path=f"models/{config.PHI2_FILENAME}",
                sha256="0" * 64,
                size_bytes=7,
            )
        ],
        croot / "models" / "manifest.json",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "harness_lm.cli", "ask", "INT8 quantization", "--corpus", "demo", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_src_env(HARNESS_LM_ROOT=str(croot)),
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Generation unavailable" in proc.stderr
    # stdout stays a valid RetrieveResponse JSON
    RetrieveResponse.model_validate_json(proc.stdout)


# ================================================================================================ CLI-004
def test_CLI_004_rag_pipeline_legacy_shim(croot: Path, capsys) -> None:
    shim = _load_shim()
    assert shim.main(["--help"]) == 0
    help_out = capsys.readouterr().out
    assert "--query" in help_out and "--eval-medqa" in help_out

    assert shim.translate_legacy(["--query", "hello", "--no-generate", "--corpus", "demo"])[:2] == ["ask", "hello"]
    assert shim.translate_legacy(["--eval-medqa", "--num-eval-samples", "5"]) == ["eval-medqa", "--limit", "5"]

    with pytest.raises(ValueError, match="no longer supported"):
        shim.translate_legacy(["--onnx-path", "foo.onnx"])

    assert shim.main(["--query", "INT8 quantization", "--corpus", "demo", "--no-generate"]) == 0
    assert "cosine=" in capsys.readouterr().out

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "rag_pipeline.py"), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert proc.returncode == 0 and "--query" in proc.stdout


# ================================================================================================ CLI-005
@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["ask"],
        ["ask", "q", "--mode", "fuzzy"],
        ["ask", "q", "--top-k", "0"],
        ["ask", "q", "--encoder", "nope"],
        ["ask", "q", "--workers", "0"],
        ["eval-medqa", "--limit", "-1"],
        ["eval-medqa", "--eval-split", "train"],
        ["--nope"],
    ],
)
def test_CLI_005_usage_errors_exit_2(argv: list[str], croot: Path, capsys) -> None:
    assert cli.main(argv) == 2


def test_CLI_005_val_half_requires_eval_split_val_and_missing_custom_corpus_exits_2(croot: Path, capsys) -> None:
    assert cli.main(["eval-medqa", "--corpus-split", "val-half", "--eval-split", "test"]) == 2
    assert cli.main(["ask", "q", "--corpus", str(croot / "does_not_exist.txt"), "--no-generate"]) == 2


def test_CLI_005_overlap_refused_with_leakage_error_and_val_half_accepted(
    croot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    corpus = _examples(6, "train")
    evaluation = _examples(4, "test") + [corpus[2]]
    monkeypatch.setattr(
        cli, "load_medqa_split", lambda split, paths=None, limit=None: list(corpus if split == "train" else evaluation)
    )
    assert cli.main(["eval-medqa", "--limit", "5"]) == 1
    assert "LeakageError" in capsys.readouterr().err

    val_examples = _examples(10, "val")
    monkeypatch.setattr(cli, "load_medqa_split", lambda split, paths=None, limit=None: list(val_examples))

    assets = OfflineAssetManager(EdgeConfig(), paths=Paths(root=croot))
    gen = FakeGenerator(["A"], model_id="phi2", template="phi2")
    enc = FakeEncoder()
    retriever = HybridRetriever(assets, settings=RetrievalSettings(index_type="flat"), encoder_factory=lambda _k: enc)
    orc = RagOrchestrator(assets, retriever, gen)
    monkeypatch.setattr(RagOrchestrator, "from_config", classmethod(lambda cls, *a, **kw: orc))

    out_json = tmp_path / "val_half_eval.json"
    rc = cli.main(
        [
            "eval-medqa",
            "--corpus-split",
            "val-half",
            "--eval-split",
            "val",
            "--configs",
            "quick",
            "--limit",
            "3",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0, capsys.readouterr().err
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["corpus_split"] == "val-half"
    assert written["eval_split"] == "val"


def test_CLI_005_eval_without_generator_exits_1(croot: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    corpus = _examples(4, "train")
    test_ex = _examples(3, "test")
    monkeypatch.setattr(
        cli, "load_medqa_split", lambda split, paths=None, limit=None: list(corpus if split == "train" else test_ex)
    )
    assert cli.main(["eval-medqa", "--configs", "quick", "--limit", "2"]) == 1
    assert "CLIError" in capsys.readouterr().err
    assert cli.main(["--debug", "eval-medqa", "--configs", "quick", "--limit", "2"]) == 1
    assert "Traceback (most recent call last):" in capsys.readouterr().err
    assert cli.main(["--debug", "eval-medqa", "--limit", "2"]) == 1
    assert "Traceback (most recent call last):" in capsys.readouterr().err


# ================================================================================================ CLI-006
def test_CLI_006_download_model_verifies_magic_and_pinned_sha256_and_supports_tinyllama_reranker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dm = _load_script("download_model")
    monkeypatch.setenv("HARNESS_LM_ROOT", str(tmp_path))

    phi_bytes = b"GGUFfake-phi2-payload"
    tiny_bytes = b"GGUFfake-tinyllama-payload"
    monkeypatch.setitem(
        config.PINNED_SHA256,
        f"models/{config.PHI2_FILENAME}",
        hashlib.sha256(phi_bytes).hexdigest(),
    )

    calls = {"file": 0, "snap": 0}

    def fake_file_dl(*, repo_id, filename, local_dir):
        calls["file"] += 1
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(tiny_bytes if filename == config.TINYLLAMA_FILENAME else phi_bytes)
        return str(out)

    reranker_files = {
        "config.json": b"{}",
        "model.safetensors": b"weights",
        "special_tokens_map.json": b"{}",
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
        "vocab.txt": b"tok\n",
    }
    for fname, blob in reranker_files.items():
        monkeypatch.setitem(
            config.PINNED_SHA256,
            f"models/cross-encoder-ms-marco-MiniLM-L-6-v2/{fname}",
            hashlib.sha256(blob).hexdigest(),
        )

    def fake_snap_dl(*, repo_id, local_dir, allow_patterns):
        calls["snap"] += 1
        d = Path(local_dir)
        d.mkdir(parents=True, exist_ok=True)
        for fname, blob in reranker_files.items():
            (d / fname).write_bytes(blob)
        return str(d)

    assert dm.main(["--tinyllama", "--reranker"], file_downloader=fake_file_dl, snapshot_downloader=fake_snap_dl) == 0
    paths = Paths(root=tmp_path)
    assert paths.phi2_gguf.is_file()
    assert paths.tinyllama_gguf.is_file()
    assert (paths.reranker_local_dir / "model.safetensors").is_file()
    assert calls == {"file": 2, "snap": 1}

    # Idempotent second run does not re-download
    assert dm.main(["--tinyllama", "--reranker"], file_downloader=fake_file_dl, snapshot_downloader=fake_snap_dl) == 0
    assert calls == {"file": 2, "snap": 1}


def test_CLI_006_sha256_mismatch_or_bad_magic_deletes_file_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dm = _load_script("download_model")
    monkeypatch.setenv("HARNESS_LM_ROOT", str(tmp_path))

    def wrong_hash_dl(*, repo_id, filename, local_dir):
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"GGUFvalid-magic-wrong-hash")
        return str(out)

    # Real PINNED_SHA256 rejects wrong hash and deletes file
    assert dm.main([], file_downloader=wrong_hash_dl) == 1
    assert not Paths(root=tmp_path).phi2_gguf.exists()

    def failing_dl(*, repo_id, filename, local_dir):
        raise OSError("offline failure")

    assert dm.main(["--tinyllama", "--skip-phi2"], file_downloader=failing_dl) == 1

    def bad_reranker_hash(*, repo_id, local_dir, allow_patterns):
        d = Path(local_dir)
        d.mkdir(parents=True, exist_ok=True)
        for fname in (
            "config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ):
            (d / fname).write_bytes(b"wrong-content")
        return str(d)

    assert dm.main(["--skip-phi2", "--reranker"], snapshot_downloader=bad_reranker_hash) == 1
    assert not Paths(root=tmp_path).reranker_local_dir.exists()


# ================================================================================================ CLI-007
def test_CLI_007_check_gpu_reports_cuda(capsys) -> None:
    mod = _load_script("check_gpu")
    assert mod.main([]) == 0
    out = capsys.readouterr().out
    assert "CUDA" in out or "cuda" in out


# ================================================================================================ CLI-008
def test_CLI_008_default_corpus_falls_back_to_medqa_memory_demo_with_warning(croot: Path, capsys) -> None:
    assert not Paths(root=croot).medqa_split("train").exists()
    assert cli.main(["ask", "patient presents with chest pain", "--no-generate"]) == 0
    captured = capsys.readouterr()
    assert "python scripts/download_medqa.py" in captured.err
    assert "medqa-memory-demo" in captured.out


# ================================================================================================ CLI-009
def test_CLI_009_index_progress_cache_rebuild_all_and_unavailable_corpus(croot: Path, capsys) -> None:
    assert cli.main(["index", "--corpus", "medqa-memory-demo", "--workers", "2"]) == 0
    first = capsys.readouterr()
    assert "100%" in first.err
    assert "built" in first.out

    assert cli.main(["index", "--corpus", "medqa-memory-demo", "--workers", "2"]) == 0
    second = capsys.readouterr()
    assert "loaded from cache" in second.out

    assert cli.main(["index", "--corpus", "medqa-memory-demo", "--rebuild", "--json"]) == 0
    rebuilt = json.loads(capsys.readouterr().out)
    assert isinstance(rebuilt, list) and rebuilt[0]["loaded_from_cache"] is False

    assert cli.main(["index", "--corpus", "all", "--workers", "2", "--json"]) == 0
    all_reports = json.loads(capsys.readouterr().out)
    corpora_built = {r["corpus"] for r in all_reports}
    assert {"medqa-memory-demo", "demo"}.issubset(corpora_built)

    assert not Paths(root=croot).med_knowledge_corpus.exists()
    assert cli.main(["index", "--corpus", "med-knowledge"]) == 1
    assert "build_medical_datasets.py" in capsys.readouterr().err


# ================================================================================================ CLI-010
def test_CLI_010_serve_validation_missing_fastapi_busy_port_and_stdlib_import(
    croot: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    # bind.py + local_api package import with fastapi blocked
    code = (
        "import sys; sys.modules['fastapi'] = None; "
        "import harness_lm.local_api as api; "
        "assert hasattr(api, 'validate_bind_host') and hasattr(api, 'port_available')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_src_env(),
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr

    # Non-loopback host refused without --allow-non-loopback
    assert cli.main(["serve", "--host", "0.0.0.0"]) == 1
    assert "loopback" in capsys.readouterr().err.lower()

    # Simulated missing fastapi exits 1 with .[api] hint
    monkeypatch.setitem(sys.modules, "fastapi", None)
    assert cli.main(["serve", "--host", "127.0.0.1"]) == 1
    assert 'pip install -e ".[api]"' in capsys.readouterr().err
    monkeypatch.delitem(sys.modules, "fastapi", raising=False)

    # Busy port exits 1 naming the port
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        assert cli.main(["serve", "--host", "127.0.0.1", "--port", str(port)]) == 1
        assert str(port) in capsys.readouterr().err
    finally:
        sock.close()


# ================================================================================================ CLI-011
def test_CLI_011_windows_cp1252_console_prints_unicode_without_crash(croot: Path) -> None:
    notes = croot / "unicode_notes.txt"
    notes.write_text(
        "Metformin reduces HbA1c by ≈ 1.5% and suppresses α-glucosidase → lower glucose — clinical note.",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "harness_lm.cli",
            "ask",
            "alpha glucosidase",
            "--corpus",
            str(notes),
            "--no-generate",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        env=_src_env(PYTHONIOENCODING="cp1252", HARNESS_LM_ROOT=str(croot)),
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert b"HbA1c" in proc.stdout


# ================================================================================================ CLI-012
@pytest.mark.network
def test_CLI_012_pinned_sha256_matches_huggingface_metadata() -> None:
    from huggingface_hub import HfApi, hf_hub_download

    assert config.PINNED_SHA256[f"models/{config.PHI2_FILENAME}"] == PHI2_PINNED_SHA256
    api = HfApi()
    reranker_prefix = "models/cross-encoder-ms-marco-MiniLM-L-6-v2/"
    for rel, expected in config.PINNED_SHA256.items():
        if rel == f"models/{config.PHI2_FILENAME}":
            infos = api.get_paths_info(config.PHI2_REPO_ID, [config.PHI2_FILENAME], expand=True)
            assert infos and infos[0].lfs is not None
            assert infos[0].lfs.sha256 == expected
        elif rel.startswith(reranker_prefix):
            remote_name = rel[len(reranker_prefix) :]
            infos = api.get_paths_info(config.RERANKER_MODEL, [remote_name], expand=True)
            assert infos, rel
            if infos[0].lfs is not None:
                assert infos[0].lfs.sha256 == expected
            else:
                local = hf_hub_download(config.RERANKER_MODEL, remote_name)
                assert sha256_file(local) == expected
