"""Tests of the offline asset manager: edge config, manifest, verifier, hardware probe, model selection (AST-*)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import REPO_ROOT, write_fake_gguf

from harness_lm import config
from harness_lm.config import Paths
from harness_lm.errors import AssetError, ConfigError, ErrorCode
from harness_lm.offline_asset_manager import (
    AssetVerifier,
    ConfidenceThresholds,
    EdgeConfig,
    GpuInfo,
    HardwareReport,
    Manifest,
    ManifestEntry,
    OfflineAssetManager,
    default_edge_config_yaml,
    entry_for,
    gpu_layers_for,
    load_edge_config,
    load_manifest,
    parse_nvidia_smi,
    probe_gpu,
    sha256_file,
    write_manifest,
)
from harness_lm.offline_asset_manager import hardware as hw_mod
from harness_lm.offline_asset_manager import manifest as mf_mod
from harness_lm.offline_asset_manager.edge_config import LLMEntry

MiB = 1024 * 1024


def _write_yaml(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _default_dict() -> dict[str, Any]:
    return EdgeConfig().model_dump(mode="json")


def _config_error(path: Path, paths: Paths) -> ConfigError:
    with pytest.raises(ConfigError) as info:
        load_edge_config(path, paths=paths)
    err = info.value
    assert err.code == ErrorCode.CONFIG_INVALID
    return err


def _locs(err: ConfigError) -> list[str]:
    return [e["loc"] for e in err.details["errors"]]


# ------------------------------------------------------------------------------------------------ AST-001
def test_AST_001_missing_file_gives_config_defaults(empty_root: Path) -> None:
    paths = Paths(root=empty_root)
    cfg = load_edge_config(paths=paths)
    assert cfg == EdgeConfig()
    rs = config.RetrievalSettings(encode_workers=1)
    gs = config.GenerationSettings(n_threads=1, n_gpu_layers=0)
    r = cfg.retriever
    assert (r.max_length, r.top_k, r.rrf_k, r.index_type, r.mode) == (
        rs.max_length,
        rs.top_k,
        rs.rrf_k,
        rs.index_type,
        rs.mode,
    )
    assert (r.semantic_weight, r.lexical_weight) == (rs.semantic_weight, rs.lexical_weight) == (1.0, 1.0)
    assert (r.min_semantic_confidence, r.min_bm25_confidence, r.min_term_coverage) == (
        rs.min_semantic_confidence,
        rs.min_bm25_confidence,
        rs.min_term_coverage,
    )
    assert r.default_corpus == config.DEFAULT_CORPUS
    assert cfg.llm.seed == gs.seed and cfg.llm.freeform_temperature == gs.temperature
    assert cfg.llm.freeform_max_tokens == gs.max_tokens and cfg.llm.max_query_tokens == gs.max_query_tokens
    assert cfg.llm.context_safety_margin == gs.context_safety_margin
    assert cfg.llm.generation_timeout_s == gs.generation_timeout_s
    assert cfg.llm.lock_wait_timeout_s == gs.lock_wait_timeout_s
    assert cfg.resolve(cfg.llm.models["phi2"].gguf, paths) == paths.phi2_gguf
    assert cfg.resolve(cfg.retriever.reranker.local_dir, paths) == paths.reranker_local_dir


@pytest.mark.parametrize(
    ("mutate", "expected_loc"),
    [
        (lambda d: d.update(unknown=1), "unknown"),
        (lambda d: d["llm"].update(extra_key=True), "llm.extra_key"),
        (lambda d: d["llm"]["models"]["phi2"].update(bogus=1), "llm.models.phi2.bogus"),
        (lambda d: d["retriever"]["reranker"].update(nope=1), "retriever.reranker.nope"),
        (lambda d: d["llm"]["models"]["phi2"].update(n_ctx="big"), "llm.models.phi2.n_ctx"),
        (lambda d: d["api"].update(port="8000"), "api.port"),
        (lambda d: d["offline"].update(enforce_env="yes"), "offline.enforce_env"),
        (lambda d: d["llm"].update(default_model="gpt4"), "llm.default_model"),
        (lambda d: d["llm"].update(compact_model="tiny"), "llm.compact_model"),
        (lambda d: d["retriever"].update(default_encoder="bge"), "retriever.default_encoder"),
        (lambda d: d["retriever"]["reranker"].update(keep=11), "retriever.reranker.keep"),
        (
            lambda d: d["retriever"]["encoders"].update({"Bad-Key": d["retriever"]["encoders"]["medqa_ft"]}),
            "retriever.encoders.Bad-Key",
        ),
        (
            lambda d: d["llm"]["models"].update({"Phi 2": d["llm"]["models"]["phi2"]}),
            "llm.models.Phi 2",
        ),
        (lambda d: d.update(version=1), "version"),
    ],
)
def test_AST_001_invalid_values_raise_config_error_with_location(
    empty_root: Path, mutate: Any, expected_loc: str
) -> None:
    paths = Paths(root=empty_root)
    data = _default_dict()
    mutate(data)
    err = _config_error(_write_yaml(paths.edge_config, data), paths)
    assert expected_loc in _locs(err), _locs(err)
    assert err.to_dict()["code"] == "CONFIG_INVALID"


@pytest.mark.parametrize(
    "key",
    ["medqa_ft", "medqa_ft/unknown-corpus", "bge/medqa-memory", "medqa_ft/medqa-memory/x", "/medqa-memory"],
)
def test_AST_001_bad_confidence_keys_rejected(empty_root: Path, key: str) -> None:
    paths = Paths(root=empty_root)
    data = _default_dict()
    data["retriever"]["confidence"] = {
        key: {"min_semantic": 0.7, "min_bm25": 10.0, "min_coverage": 0.75, "source": "default"}
    }
    err = _config_error(_write_yaml(paths.edge_config, data), paths)
    assert f"retriever.confidence.{key}" in _locs(err)


def test_AST_001_invalid_yaml_and_non_mapping(empty_root: Path) -> None:
    paths = Paths(root=empty_root)
    paths.edge_config.write_text("version: [unclosed\n", encoding="utf-8")
    assert _config_error(paths.edge_config, paths).details["errors"]
    paths.edge_config.write_text("- a\n- b\n", encoding="utf-8")
    _config_error(paths.edge_config, paths)


@pytest.mark.parametrize(
    "bad", ["/abs/model.gguf", "C:/models/x.gguf", "c:x.gguf", "../outside.gguf", "models/../../x.gguf", "", "a\\b"]
)
def test_AST_001_relpath_rejects_unsafe_paths(empty_root: Path, bad: str) -> None:
    paths = Paths(root=empty_root)
    data = _default_dict()
    data["llm"]["models"]["phi2"]["gguf"] = bad
    err = _config_error(_write_yaml(paths.edge_config, data), paths)
    assert "llm.models.phi2.gguf" in _locs(err)


def test_AST_001_resolution_against_root_not_cwd(
    empty_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = Paths(root=empty_root)
    data = _default_dict()
    data["llm"]["models"]["phi2"]["gguf"] = "models/custom/phi.gguf"
    _write_yaml(paths.edge_config, data)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    cfg = load_edge_config()  # Paths() from HARNESS_LM_ROOT, not the CWD
    assert cfg.llm.models["phi2"].gguf == "models/custom/phi.gguf"
    assert cfg.resolve("models/custom/phi.gguf") == empty_root.resolve() / "models" / "custom" / "phi.gguf"
    assert load_edge_config("config/edge_config.yaml", paths=paths) == cfg  # relative path -> under root
    gs = cfg.generation_settings("phi2", paths)
    assert gs.model_path == empty_root / "models" / "custom" / "phi.gguf"


def test_AST_001_retrieval_settings_map_every_field(empty_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARNESS_LM_ENCODE_WORKERS", raising=False)
    data = _default_dict()
    data["retriever"].update(
        max_length=128,
        encode_workers=3,
        index_type="flat",
        mode="semantic",
        top_k=7,
        rrf_k=30,
        semantic_weight=0.8,
        lexical_weight=0.6,
        min_semantic_confidence=0.55,
        min_bm25_confidence=4.5,
        min_term_coverage=0.75,
    )
    cfg = EdgeConfig.model_validate(data)
    rs = cfg.retrieval_settings()
    assert (rs.max_length, rs.encode_workers, rs.index_type, rs.mode, rs.top_k, rs.rrf_k) == (
        128,
        3,
        "flat",
        "semantic",
        7,
        30,
    )
    assert (rs.semantic_weight, rs.lexical_weight) == (0.8, 0.6)
    assert (rs.min_semantic_confidence, rs.min_bm25_confidence, rs.min_term_coverage) == (0.55, 4.5, 0.75)
    # precedence: CLI workers > env > YAML > default
    monkeypatch.setenv("HARNESS_LM_ENCODE_WORKERS", "5")
    assert cfg.retrieval_settings().encode_workers == 5
    assert cfg.retrieval_settings(workers=2).encode_workers == 2
    monkeypatch.delenv("HARNESS_LM_ENCODE_WORKERS")
    assert EdgeConfig().retrieval_settings().encode_workers == config.resolve_encode_workers()
    rr = cfg.rerank_settings()
    assert (rr.candidates, rr.keep) == (10, 3)


def test_AST_001_generation_settings_map_every_field(empty_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARNESS_LM_N_THREADS", raising=False)
    monkeypatch.delenv("HARNESS_LM_N_GPU_LAYERS", raising=False)
    paths = Paths(root=empty_root)
    data = _default_dict()
    data["hardware"]["cpu_threads_cap"] = 1
    data["llm"].update(
        seed=7,
        freeform_temperature=0.5,
        freeform_max_tokens=99,
        context_safety_margin=32,
        max_query_tokens=64,
        generation_timeout_s=11.0,
        lock_wait_timeout_s=22.0,
    )
    data["llm"]["models"]["qwen_med"].update(n_ctx=4096, n_batch=128, use_mmap=False)
    cfg = EdgeConfig.model_validate(data)
    gs = cfg.generation_settings("qwen_med", paths)
    assert gs.model_path == paths.qwen_med_gguf
    assert (gs.template, gs.n_ctx, gs.n_batch, gs.use_mmap, gs.mcq_style, gs.mcq_max_tokens) == (
        "chatml",
        4096,
        128,
        False,
        "rationale",
        256,
    )
    assert (gs.seed, gs.temperature, gs.max_tokens, gs.context_safety_margin, gs.max_query_tokens) == (
        7,
        0.5,
        99,
        32,
        64,
    )
    assert (gs.generation_timeout_s, gs.lock_wait_timeout_s) == (11.0, 22.0)
    assert gs.n_threads == 1  # cap from hardware.cpu_threads_cap
    assert gs.n_gpu_layers == 0
    monkeypatch.setenv("HARNESS_LM_N_THREADS", "3")  # env beats the YAML cap
    monkeypatch.setenv("HARNESS_LM_N_GPU_LAYERS", "4")
    gs = cfg.generation_settings("phi2", paths)
    assert (gs.n_threads, gs.n_gpu_layers, gs.template, gs.mcq_max_tokens) == (3, 4, "phi2", 16)
    with pytest.raises(ConfigError):
        cfg.generation_settings("nope", paths)


def test_AST_001_thresholds_for_override_or_defaults() -> None:
    data = _default_dict()
    data["retriever"]["confidence"] = {
        "medqa_ft/medqa-memory": {
            "min_semantic": 0.66,
            "min_bm25": 12.0,
            "min_coverage": 0.75,
            "source": "calibrated: results/confidence_calibration.json@2026-12-16T00:00:00Z",
        }
    }
    cfg = EdgeConfig.model_validate(data)
    hit = cfg.retriever.thresholds_for("medqa_ft", "medqa-memory")
    assert (hit.min_semantic, hit.min_bm25, hit.min_coverage) == (0.66, 12.0, 0.75)
    assert hit.source.startswith("calibrated")
    miss = cfg.retriever.thresholds_for("medqa_ft", "medqa-memory-demo")
    assert miss == ConfidenceThresholds(min_semantic=0.40, min_bm25=3.0, min_coverage=0.5, source="default")


# ------------------------------------------------------------------------------------------------ AST-002
def test_AST_002_committed_config_matches_defaults() -> None:
    repo = Paths(root=REPO_ROOT)
    committed_path = REPO_ROOT / "config" / "edge_config.yaml"
    cfg = load_edge_config(committed_path, paths=repo)
    committed = yaml.safe_load(committed_path.read_text(encoding="utf-8"))
    default = yaml.safe_load(default_edge_config_yaml())
    committed["retriever"].pop("confidence")
    default["retriever"].pop("confidence")
    assert committed == default
    assert EdgeConfig.model_validate(yaml.safe_load(default_edge_config_yaml())) == EdgeConfig()

    r, llm = cfg.retriever, cfg.llm
    assert r.default_corpus == "medqa-memory" == config.DEFAULT_CORPUS
    assert r.default_encoder == "medqa_ft" and r.lexical_weight == 1.0
    assert list(r.encoders) == ["medqa_ft", "distilled", "rationale_ft"] and r.encoders["rationale_ft"].optional
    assert llm.default_model == "phi2" and llm.compact_model == "tinyllama"
    phi2, qwen, tiny = llm.models["phi2"], llm.models["qwen_med"], llm.models["tinyllama"]
    assert (phi2.template, phi2.n_ctx, phi2.n_layers, phi2.min_free_ram_mb, phi2.optional) == (
        "phi2",
        2048,
        32,
        2600,
        False,
    )
    assert phi2.gguf == repo.relative(repo.phi2_gguf)
    assert (qwen.template, qwen.mcq_style, qwen.mcq_max_tokens, qwen.n_layers, qwen.optional) == (
        "chatml",
        "rationale",
        256,
        28,
        True,
    )
    assert qwen.gguf == repo.relative(repo.qwen_med_gguf)
    assert (tiny.template, tiny.n_layers, tiny.min_free_ram_mb, tiny.mcq_max_tokens) == ("zephyr", 22, 1000, 16)
    assert tiny.gguf == repo.relative(repo.tinyllama_gguf)
    assert all(m.max_gpu_layers == 0 for m in llm.models.values())
    assert cfg.api.host == "127.0.0.1" and cfg.api.port == 8000
    # every encoder path points at the committed outputs/ files
    expected = {v.key: v for v in config.student_variants(repo)}
    for key, enc in r.encoders.items():
        assert cfg.resolve(enc.onnx, repo) == expected[key].onnx_path
        assert cfg.resolve(enc.tokenizer_dir, repo) == expected[key].hf_dir
        assert enc.onnx.startswith(repo.relative(repo.outputs_dir) + "/")
        if not enc.optional:
            assert expected[key].exists(), key
    for key in r.confidence:
        assert key.split("/")[0] in r.encoders


# ------------------------------------------------------------------------------------------------ AST-003
def _load_bundle_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "prepare_offline_bundle", REPO_ROOT / "scripts" / "prepare_offline_bundle.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_AST_003_sha256_streams_and_manifest_roundtrip(tmp_path: Path) -> None:
    data = os.urandom(10_000) + b"x"
    f = tmp_path / "blob.bin"
    f.write_bytes(data)
    import hashlib

    assert sha256_file(f, chunk_size=7) == sha256_file(f) == hashlib.sha256(data).hexdigest()
    paths = Paths(root=tmp_path)
    e1 = entry_for(f, asset_id="corpus:demo-x", kind="corpus", paths=paths)
    assert e1.path == "blob.bin" and e1.size_bytes == len(data)
    (tmp_path / "a.bin").write_bytes(b"a")
    e0 = entry_for(tmp_path / "a.bin", asset_id="corpus:a", kind="corpus", paths=paths)
    out = write_manifest([e1, e0], tmp_path / "models" / "manifest.json")
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["schema"] == "harness-lm.manifest.v1" and set(raw) == {"schema", "created_utc", "entries"}
    assert [e["path"] for e in raw["entries"]] == ["a.bin", "blob.bin"]
    assert not [p for p in out.parent.iterdir() if p.name != "manifest.json"]  # no temp file left behind
    m = load_manifest(out)
    assert isinstance(m, Manifest) and m.by_path()["blob.bin"] == e1


def test_AST_003_load_manifest_missing_and_invalid(tmp_path: Path) -> None:
    assert load_manifest(tmp_path / "none.json") is None
    bad = tmp_path / "m.json"
    entry = {"asset_id": "llm:phi2", "kind": "gguf", "path": "models/x.gguf", "sha256": "a" * 64, "size_bytes": 1}
    cases = [
        "{not json",
        json.dumps({"schema": "other", "created_utc": "t", "entries": []}),
        json.dumps({"schema": "harness-lm.manifest.v1", "created_utc": "t", "entries": [entry], "x": 1}),
        json.dumps({"schema": "harness-lm.manifest.v1", "created_utc": "t", "entries": [entry, entry]}),
        json.dumps(
            {
                "schema": "harness-lm.manifest.v1",
                "created_utc": "t",
                "entries": [entry, {**entry, "asset_id": "llm:other"}],
            }
        ),
        json.dumps({"schema": "harness-lm.manifest.v1", "created_utc": "t", "entries": [{**entry, "sha256": "XYZ"}]}),
        json.dumps(
            {"schema": "harness-lm.manifest.v1", "created_utc": "t", "entries": [{**entry, "path": "../x.gguf"}]}
        ),
    ]
    for text in cases:
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(AssetError) as info:
            load_manifest(bad)
        assert info.value.code == ErrorCode.MANIFEST_INVALID, text
    with pytest.raises(ValueError):
        ManifestEntry(**{**entry, "path": "C:/abs.gguf"})


def test_AST_003_bundle_script_writes_entries_for_existing_assets(
    tmp_root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _load_bundle_script()
    paths = Paths(root=tmp_root)
    write_fake_gguf(paths.phi2_gguf, size=2048)
    rdir = paths.reranker_local_dir
    rdir.mkdir(parents=True)
    (rdir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "PINNED_SHA256", {})  # fake files are not the pinned downloads
    before = sorted(p.relative_to(tmp_root).as_posix() for p in tmp_root.rglob("*") if p.is_file())

    assert script.main([]) == 0
    out = capsys.readouterr().out
    m = load_manifest(paths.manifest)
    assert m is not None
    ids = {e.asset_id: e for e in m.entries}
    expected = {"llm:phi2", "reranker:config.json"}
    for v in config.available_student_variants(paths).values():
        expected |= {f"encoder:{v.key}:onnx", f"encoder:{v.key}:tokenizer"}
    assert set(ids) == expected
    assert "encoder:medqa_ft:onnx" in ids and "encoder:distilled:onnx" in ids
    assert ids["llm:phi2"].path == "models/phi-2.Q4_K_M.gguf" and ids["llm:phi2"].kind == "gguf"
    assert ids["encoder:medqa_ft:tokenizer"].path == "outputs/medqa_student_hf/tokenizer.json"
    assert "skipped optional asset llm:tinyllama" in out and "skipped optional asset llm:qwen_med" in out
    assert not any(e.kind == "corpus" for e in m.entries)
    # nothing copied: the only new file is the manifest
    after = sorted(p.relative_to(tmp_root).as_posix() for p in tmp_root.rglob("*") if p.is_file())
    assert sorted(set(after) - set(before)) == ["models/manifest.json"]

    # corpora only with --include-corpora
    train = paths.medqa_split("train")
    train.write_text('{"question": "q"}\n', encoding="utf-8")
    assert script.main(["--include-corpora"]) == 0
    m = load_manifest(paths.manifest)
    assert m is not None
    corpus = [e for e in m.entries if e.kind == "corpus"]
    assert [(e.asset_id, e.path) for e in corpus] == [("corpus:medqa-memory", "data/medqa_raw/train.jsonl")]
    assert "skipped optional asset corpus:med-knowledge" in capsys.readouterr().out
    assert script.main(["--check", "--include-corpora"]) == 0


def test_AST_003_bundle_refuses_pinned_mismatch(tmp_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load_bundle_script()
    paths = Paths(root=tmp_root)
    gguf = write_fake_gguf(paths.phi2_gguf, size=1024)
    monkeypatch.setattr(config, "PINNED_SHA256", {paths.relative(gguf): "0" * 64})
    assert script.main([]) == 1
    assert not paths.manifest.exists()
    monkeypatch.setattr(config, "PINNED_SHA256", {paths.relative(gguf): sha256_file(gguf)})
    assert script.main([]) == 0
    assert paths.manifest.exists()


def test_AST_003_bundle_check_detects_changed_byte(tmp_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load_bundle_script()
    paths = Paths(root=tmp_root)
    monkeypatch.setattr(config, "PINNED_SHA256", {})
    assert script.main(["--check"]) == 1  # no manifest yet
    assert script.main([]) == 0
    assert script.main(["--check"]) == 0
    onnx = paths.medqa_onnx_int8
    raw = bytearray(onnx.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    onnx.write_bytes(bytes(raw))
    assert script.main(["--check"]) == 1
    # an existing configured asset without entry also fails --check
    assert script.main([]) == 0
    write_fake_gguf(paths.tinyllama_gguf, size=512)
    assert script.main(["--check"]) == 1


def test_AST_003_bundle_script_runs_as_subprocess(tmp_root: Path) -> None:
    env = {**os.environ, "HARNESS_LM_ROOT": str(tmp_root), "PYTHONIOENCODING": "utf-8"}
    env.pop("HARNESS_LM_CONFIG", None)
    script = str(REPO_ROOT / "scripts" / "prepare_offline_bundle.py")
    proc = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_root / "models" / "manifest.json").is_file()
    proc = subprocess.run([sys.executable, script, "--check"], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ------------------------------------------------------------------------------------------------ AST-004
def _asset(root: Path, rel: str, content: bytes = b"payload-1234") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return p


def _manifest_with(root: Path, *entries: ManifestEntry) -> Manifest:
    write_manifest(list(entries), root / "models" / "manifest.json")
    m = load_manifest(root / "models" / "manifest.json")
    assert m is not None
    return m


def test_AST_004_verification_table(empty_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = Paths(root=empty_root)
    good = _asset(empty_root, "models/good.gguf")
    sized = _asset(empty_root, "models/sized.gguf")
    shad = _asset(empty_root, "models/sha.gguf")
    other = _asset(empty_root, "models/other.gguf")
    e_good = entry_for(good, asset_id="llm:good", kind="gguf", paths=paths)
    e_sized = entry_for(sized, asset_id="llm:sized", kind="gguf", paths=paths)
    e_sha = entry_for(shad, asset_id="llm:sha", kind="gguf", paths=paths)
    manifest = _manifest_with(empty_root, e_good, e_sized, e_sha)
    sized.write_bytes(b"payload-12345-longer")
    shad.write_bytes(b"payload-9999")  # same size, other bytes

    calls: list[str] = []
    real = mf_mod.sha256_file
    monkeypatch.setattr(mf_mod, "sha256_file", lambda p, *a, **k: calls.append(str(p)) or real(p, *a, **k))
    mf_mod._clear_hash_cache()

    for strict in (False, True):
        v = AssetVerifier(manifest, strict=strict, paths=paths)
        st = v.check(sized, asset_id="llm:sized")
        assert (st.usable, st.code, st.in_manifest) == (False, ErrorCode.ASSET_CHECKSUM_MISMATCH, True)
        st = v.check(shad, asset_id="llm:sha")
        assert (st.usable, st.code) == (False, ErrorCode.ASSET_CHECKSUM_MISMATCH)
        st = v.check(good, asset_id="llm:good")
        assert (st.usable, st.verified, st.code, st.path) == (True, True, None, "models/good.gguf")
        st = v.check(empty_root / "models" / "missing.gguf", asset_id="llm:missing")
        assert (st.usable, st.exists, st.code) == (False, False, ErrorCode.ASSET_MISSING)
    assert not any("sized" in c for c in calls)  # size mismatch is detected without hashing

    st = AssetVerifier(manifest, strict=False, paths=paths).check(other, asset_id="llm:other")
    assert (st.usable, st.verified, st.in_manifest, st.code) == (True, False, False, None)
    st = AssetVerifier(manifest, strict=True, paths=paths).check(other, asset_id="llm:other")
    assert (st.usable, st.code) == (False, ErrorCode.ASSET_NOT_IN_MANIFEST)
    st = AssetVerifier(None, strict=False, paths=paths).check(good, asset_id="llm:good")
    assert (st.usable, st.verified, st.code) == (True, False, None)
    st = AssetVerifier(None, strict=True, paths=paths).check(good, asset_id="llm:good")
    assert (st.usable, st.code) == (False, ErrorCode.MANIFEST_MISSING)
    # verify=false: every existing file usable/unverified, strict ignored; missing still refused
    for asset in (sized, shad, other):
        st = AssetVerifier(manifest, verify=False, strict=True, paths=paths).check(asset, asset_id="x")
        assert (st.usable, st.verified) == (True, False)
    st = AssetVerifier(None, verify=False, strict=True, paths=paths).check(empty_root / "nope", asset_id="x")
    assert (st.usable, st.code) == (False, ErrorCode.ASSET_MISSING)
    # invalid manifest -> MANIFEST_INVALID for every asset
    paths.manifest.write_text("{broken", encoding="utf-8")
    v = AssetVerifier.from_path(paths.manifest, paths=paths)
    assert v.manifest_present
    for asset, aid in ((good, "llm:good"), (other, "corpus:medqa-memory")):
        st = v.check(asset, asset_id=aid)
        assert (st.usable, st.code) == (False, ErrorCode.MANIFEST_INVALID)
    with pytest.raises(AssetError) as info:
        v.require(good, asset_id="llm:good")
    assert info.value.code == ErrorCode.MANIFEST_INVALID


def test_AST_004_strict_scope_for_corpora(empty_root: Path) -> None:
    paths = Paths(root=empty_root)
    train = _asset(empty_root, "data/medqa_raw/train.jsonl", b'{"q": 1}\n')
    knowledge = _asset(empty_root, "data/med_knowledge/corpus.jsonl", b'{"t": 1}\n')
    model = _asset(empty_root, "models/phi-2.Q4_K_M.gguf")
    e_know = entry_for(knowledge, asset_id="corpus:med-knowledge", kind="corpus", paths=paths)
    e_model = entry_for(model, asset_id="llm:phi2", kind="gguf", paths=paths)
    manifest = _manifest_with(empty_root, e_know, e_model)
    strict = AssetVerifier(manifest, strict=True, paths=paths)
    st = strict.check(train, asset_id="corpus:medqa-memory")  # no entry: usable even in strict mode
    assert (st.usable, st.verified, st.in_manifest) == (True, False, False)
    assert strict.check(knowledge, asset_id="corpus:med-knowledge").verified
    st = AssetVerifier(None, strict=True, paths=paths).check(train, asset_id="corpus:medqa-memory")
    assert st.usable  # no manifest + strict: corpora still usable
    st = AssetVerifier(None, strict=True, paths=paths).check(model, asset_id="llm:phi2")
    assert (st.usable, st.code) == (False, ErrorCode.MANIFEST_MISSING)
    knowledge.write_bytes(b'{"t": 2}\n')  # same size, mismatching entry -> refused
    st = strict.check(knowledge, asset_id="corpus:med-knowledge")
    assert (st.usable, st.code) == (False, ErrorCode.ASSET_CHECKSUM_MISMATCH)
    st = AssetVerifier(manifest, strict=False, paths=paths).check(knowledge, asset_id="corpus:med-knowledge")
    assert not st.usable


def test_AST_004_hash_cache_per_path_size_mtime(empty_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = Paths(root=empty_root)
    f = _asset(empty_root, "models/cache.gguf", b"aaaa")
    manifest = _manifest_with(empty_root, entry_for(f, asset_id="llm:c", kind="gguf", paths=paths))
    calls: list[str] = []
    real = mf_mod.sha256_file
    monkeypatch.setattr(mf_mod, "sha256_file", lambda p, *a, **k: calls.append(str(p)) or real(p, *a, **k))
    mf_mod._clear_hash_cache()
    v = AssetVerifier(manifest, paths=paths)
    assert v.check(f, asset_id="llm:c").verified
    assert v.check(f, asset_id="llm:c").verified
    assert AssetVerifier(manifest, paths=paths).check(f, asset_id="llm:c").verified  # cache is per process
    assert len(calls) == 1
    st0 = f.stat()
    f.write_bytes(b"bbbb")  # same size, new mtime -> re-hashed
    os.utime(f, ns=(st0.st_atime_ns, st0.st_mtime_ns + 5_000_000_000))
    st = v.check(f, asset_id="llm:c")
    assert len(calls) == 2 and (st.usable, st.code) == (False, ErrorCode.ASSET_CHECKSUM_MISMATCH)


# ------------------------------------------------------------------------------------------------ AST-006
def test_AST_006_probe_hardware_never_imports_torch(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "from harness_lm.offline_asset_manager import probe_hardware\n"
        "r = probe_hardware(want_gpu=True)\n"
        "assert r.gpu is not None and r.total_ram_mb > 0 and r.cpu_count >= 1\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
        "r = probe_hardware(want_gpu=False)\n"
        "assert r.gpu is None and r.llama_gpu_offload is None\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr


def test_AST_006_probe_gpu_not_called_without_gpu_models(empty_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> GpuInfo:
        raise AssertionError("probe_gpu must not be called")

    monkeypatch.setattr(hw_mod, "probe_gpu", boom)
    mgr = OfflineAssetManager(EdgeConfig(), paths=Paths(root=empty_root))
    report = mgr.hardware()
    assert report.gpu is None and report.available_ram_mb > 0
    # with a GPU-capable model the probe asks for the GPU
    calls: list[bool] = []
    monkeypatch.setattr(hw_mod, "probe_gpu", lambda *a, **k: calls.append(True) or GpuInfo(available=False))
    data = _default_dict()
    data["llm"]["models"]["phi2"]["max_gpu_layers"] = 8
    mgr = OfflineAssetManager(EdgeConfig.model_validate(data), paths=Paths(root=empty_root))
    assert mgr.hardware().gpu is not None and calls == [True]
    mgr.hardware()
    assert calls == [True]  # cached


def test_AST_006_parse_nvidia_smi_samples() -> None:
    info = parse_nvidia_smi("3712, 4096, NVIDIA GeForce GTX 1650\n1000, 8192, Other GPU\n")
    assert info == GpuInfo(
        available=True, name="NVIDIA GeForce GTX 1650", total_vram_mb=4096.0, free_vram_mb=3712.0, source="nvidia-smi"
    )
    assert parse_nvidia_smi("\n  \n15000, 16384, Tesla T4, rev A\n").name == "Tesla T4, rev A"
    for bad in ("", "No devices were found", "N/A, N/A, X"):
        assert parse_nvidia_smi(bad).available is False


def test_AST_006_missing_nvidia_smi_or_failing_pynvml(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    failing = types.ModuleType("pynvml")

    def _fail() -> None:
        raise RuntimeError("NVML Shared Library Not Found")

    failing.nvmlInit = _fail  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pynvml", failing)
    monkeypatch.setattr(hw_mod.shutil, "which", lambda name: None)
    info = probe_gpu()
    assert info.available is False and info.source == "none"

    monkeypatch.setitem(sys.modules, "pynvml", None)  # not importable
    assert probe_gpu().available is False

    def raising_run(*a: Any, **k: Any) -> Any:
        raise subprocess.TimeoutExpired("nvidia-smi", 2.0)

    monkeypatch.setattr(hw_mod.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hw_mod.subprocess, "run", raising_run)
    assert probe_gpu(timeout_s=0.1).available is False

    monkeypatch.setattr(
        hw_mod.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="2048, 4096, Fake GPU\n", stderr=""),
    )
    assert probe_gpu() == GpuInfo(
        available=True, name="Fake GPU", total_vram_mb=4096.0, free_vram_mb=2048.0, source="nvidia-smi"
    )
    monkeypatch.setattr(
        hw_mod.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 9, stdout="", stderr="err")
    )
    assert probe_gpu().available is False


# ------------------------------------------------------------------------------------------------ AST-007
def _entry(max_gpu_layers: int = 32, n_layers: int = 32) -> LLMEntry:
    return LLMEntry(
        gguf="models/x.gguf", template="phi2", n_layers=n_layers, min_free_ram_mb=0, max_gpu_layers=max_gpu_layers
    )


_GPU = GpuInfo(available=True, name="g", total_vram_mb=4096.0, free_vram_mb=2048.0, source="nvidia-smi")


@pytest.mark.parametrize(
    ("env", "entry", "size_mb", "gpu", "offload", "reserve", "expected"),
    [
        (None, _entry(0), 1600.0, _GPU, True, 512, 0),  # max_gpu_layers 0
        (None, _entry(32), 1600.0, None, True, 512, 0),  # cpu_only profile / no probe
        (None, _entry(32), 1600.0, GpuInfo(available=False), True, 512, 0),  # no GPU
        (None, _entry(32), 1600.0, _GPU, False, 512, 0),  # llama.cpp without offload
        (None, _entry(32), 1600.0, _GPU, None, 512, 0),  # llama_cpp not importable
        (None, _entry(32), 1600.0, _GPU, True, 512, 30),  # floor((2048-512)/(1600/32)) = floor(30.72)
        (None, _entry(16), 1600.0, _GPU, True, 512, 16),  # capped at max_gpu_layers
        (None, _entry(64, n_layers=22), 660.0, _GPU, True, 0, 22),  # capped at n_layers
        (None, _entry(32), 1600.0, _GPU, True, 4096, 0),  # reserve > free -> floored at 0
        ("5", _entry(0), 1600.0, None, None, 512, 5),  # env override wins over everything
        ("0", _entry(32), 1600.0, _GPU, True, 0, 0),
    ],
)
def test_AST_007_gpu_layers_table(
    monkeypatch: pytest.MonkeyPatch,
    env: str | None,
    entry: LLMEntry,
    size_mb: float,
    gpu: GpuInfo | None,
    offload: bool | None,
    reserve: int,
    expected: int,
) -> None:
    if env is None:
        monkeypatch.delenv("HARNESS_LM_N_GPU_LAYERS", raising=False)
    else:
        monkeypatch.setenv("HARNESS_LM_N_GPU_LAYERS", env)
    assert gpu_layers_for(entry, size_mb, gpu, offload, reserve) == expected


def test_AST_007_cpu_only_profile_gives_zero_layers(empty_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARNESS_LM_N_GPU_LAYERS", raising=False)
    paths = Paths(root=empty_root)
    write_fake_gguf(paths.phi2_gguf, size=4 * MiB)
    data = _default_dict()
    data["llm"]["models"]["phi2"]["max_gpu_layers"] = 32
    probe = _probe(ram_mb=64_000, gpu=_GPU, offload=True)
    mgr = OfflineAssetManager(EdgeConfig.model_validate(data), paths=paths, probe=probe)
    assert mgr.select_llm(profile="default").n_gpu_layers == 32
    assert mgr.select_llm(profile="cpu_only").n_gpu_layers == 0


# ------------------------------------------------------------------------------------------------ AST-008
def _probe(ram_mb: float, gpu: GpuInfo | None = None, offload: bool | None = None) -> Any:
    def probe(*, want_gpu: bool) -> HardwareReport:
        return HardwareReport(
            cpu_count=4,
            total_ram_mb=max(ram_mb, 1.0) * 2,
            available_ram_mb=ram_mb,
            gpu=gpu if want_gpu else None,
            llama_gpu_offload=offload if want_gpu else None,
            probe_ms=0.1,
        )

    return probe


def test_AST_008_select_llm_only_installed_usable(empty_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARNESS_LM_N_GPU_LAYERS", raising=False)
    paths = Paths(root=empty_root)
    # nothing installed -> retrieval-only with a reason
    mgr = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(64_000))
    choice = mgr.select_llm()
    assert choice.model_id is None and choice.entry is None and "no usable model" in choice.reason
    assert mgr.installed_llms() == {}
    assert mgr.load_llm() is None  # nothing usable: None, no engine import needed
    with pytest.raises(AssetError) as info:
        mgr.select_llm("tinyllama")
    assert info.value.code == ErrorCode.ASSET_MISSING
    with pytest.raises(AssetError):
        mgr.load_llm("phi2")

    write_fake_gguf(paths.phi2_gguf, size=2048)
    mgr = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(64_000))
    choice = mgr.select_llm()
    assert (choice.model_id, choice.path, choice.n_gpu_layers) == ("phi2", "models/phi-2.Q4_K_M.gguf", 0)
    assert choice.entry == EdgeConfig().llm.models["phi2"]
    assert list(mgr.installed_llms()) == ["phi2"]
    assert mgr.select_llm("phi2").model_id == "phi2"
    with pytest.raises(AssetError):
        mgr.select_llm("not_configured")

    # low RAM, no installed TinyLlama -> keep the default with a warning (never an uninstalled model)
    low = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(1500))
    choice = low.select_llm()
    assert choice.model_id == "phi2" and choice.warnings and "low RAM" in choice.warnings[0]
    # profile compact without TinyLlama -> default + warning
    assert low.select_llm(profile="compact").model_id == "phi2"

    # TinyLlama installed: chosen under low RAM, not otherwise
    write_fake_gguf(paths.tinyllama_gguf, size=1024)
    low = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(1700))
    choice = low.select_llm()
    assert choice.model_id == "tinyllama" and "low RAM" in choice.reason
    assert low.select_llm(profile="default").model_id == "phi2"
    assert low.select_llm(profile="compact").model_id == "tinyllama"
    rich = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(64_000))
    assert rich.select_llm().model_id == "phi2"
    # compact requirement does not fit either -> keep default with warning
    tiny_ram = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(100))
    choice = tiny_ram.select_llm()
    assert choice.model_id == "phi2" and choice.warnings


def test_AST_008_refused_models_are_not_candidates(empty_root: Path) -> None:
    paths = Paths(root=empty_root)
    phi2 = write_fake_gguf(paths.phi2_gguf, size=2048)
    tiny = write_fake_gguf(paths.tinyllama_gguf, size=1024)
    write_manifest(
        [
            entry_for(phi2, asset_id="llm:phi2", kind="gguf", paths=paths),
            entry_for(tiny, asset_id="llm:tinyllama", kind="gguf", paths=paths),
        ],
        paths.manifest,
    )
    raw = bytearray(phi2.read_bytes())
    raw[-1] ^= 0xFF
    phi2.write_bytes(bytes(raw))  # tampered default
    mgr = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(64_000))
    assert mgr.installed_llms()["phi2"].code == ErrorCode.ASSET_CHECKSUM_MISMATCH
    choice = mgr.select_llm()
    assert choice.model_id == "tinyllama" and any("phi2" in w for w in choice.warnings)
    with pytest.raises(AssetError) as info:
        mgr.select_llm("phi2")
    assert info.value.code == ErrorCode.ASSET_CHECKSUM_MISMATCH
    tiny.write_bytes(b"x" * 1024)
    mgr = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(64_000))
    assert mgr.select_llm().model_id is None


def test_AST_008_report_lists_every_configured_asset(tmp_root: Path) -> None:
    paths = Paths(root=tmp_root)
    write_fake_gguf(paths.phi2_gguf, size=2048)
    mgr = OfflineAssetManager.from_config(paths=paths)
    mgr._probe = _probe(64_000)
    report = mgr.report()
    ids = {a.asset_id: a for a in report.assets}
    cfg = mgr.config
    for key in cfg.retriever.encoders:
        assert f"encoder:{key}:onnx" in ids and f"encoder:{key}:tokenizer" in ids
    for model_id in cfg.llm.models:
        assert f"llm:{model_id}" in ids
    assert "reranker" in ids and not ids["reranker"].exists
    assert ids["llm:phi2"].usable and not ids["llm:tinyllama"].exists
    assert ids["encoder:medqa_ft:onnx"].usable
    assert report.llm["model_id"] == "phi2"
    assert report.manifest_present is False and report.strict is False
    assert report.manifest_path == "models/manifest.json" and report.config_path == "config/edge_config.yaml"
    assert report.hardware["available_ram_mb"] == 64_000
    json.dumps(report.model_dump(mode="json"))


def test_AST_008_encoder_variant_and_reranker_dir(tmp_root: Path) -> None:
    paths = Paths(root=tmp_root)
    mgr = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(64_000))
    v = mgr.encoder_variant()
    assert v.key == "medqa_ft" and v.onnx_path == paths.medqa_onnx_int8
    with pytest.raises(AssetError):
        mgr.encoder_variant("rationale_ft")  # optional, not shipped
    with pytest.raises(AssetError):
        mgr.encoder_variant("unknown")
    # a tampered default encoder falls back to the next available one
    write_manifest(
        [entry_for(paths.medqa_onnx_int8, asset_id="encoder:medqa_ft:onnx", kind="encoder_onnx", paths=paths)],
        paths.manifest,
    )
    raw = bytearray(paths.medqa_onnx_int8.read_bytes())
    raw[100] ^= 0xFF
    paths.medqa_onnx_int8.write_bytes(bytes(raw))
    mgr = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(64_000))
    assert mgr.encoder_variant().key == "distilled"
    with pytest.raises(AssetError) as info:
        mgr.encoder_variant("medqa_ft")
    assert info.value.code == ErrorCode.ASSET_CHECKSUM_MISMATCH
    # reranker: missing -> None; present + unverified -> dir; tampered entry -> None
    assert mgr.reranker_dir() is None
    rdir = paths.reranker_local_dir
    rdir.mkdir(parents=True)
    cfg_file = rdir / "config.json"
    cfg_file.write_text("{}", encoding="utf-8")
    assert mgr.reranker_dir() == rdir
    write_manifest(
        [entry_for(cfg_file, asset_id="reranker:config.json", kind="reranker_file", paths=paths)], paths.manifest
    )
    cfg_file.write_text("[]", encoding="utf-8")
    assert OfflineAssetManager(EdgeConfig(), paths=paths).reranker_dir() is None


def test_AST_005_tampered_gguf_and_encoder_checksum_mismatch(tmp_root: Path, fake_llama_cpp, caplog) -> None:
    from harness_lm.rag_orchestrator import RagOrchestrator

    paths = Paths(root=tmp_root)
    phi2 = write_fake_gguf(paths.phi2_gguf, size=2048)
    dist_onnx = paths.distilled_onnx_int8
    dist_tok = paths.distilled_hf / "tokenizer.json"
    medqa_onnx = paths.medqa_onnx_int8
    medqa_tok = paths.medqa_hf / "tokenizer.json"
    write_manifest(
        [
            entry_for(phi2, asset_id="llm:phi2", kind="gguf", paths=paths),
            entry_for(medqa_onnx, asset_id="encoder:medqa_ft:onnx", kind="encoder_onnx", paths=paths),
            entry_for(medqa_tok, asset_id="encoder:medqa_ft:tokenizer", kind="tokenizer", paths=paths),
            entry_for(dist_onnx, asset_id="encoder:distilled:onnx", kind="encoder_onnx", paths=paths),
            entry_for(dist_tok, asset_id="encoder:distilled:tokenizer", kind="tokenizer", paths=paths),
        ],
        paths.manifest,
    )

    # Tamper GGUF and default medqa_ft ONNX
    raw_phi = bytearray(phi2.read_bytes())
    raw_phi[-1] ^= 0xFF
    phi2.write_bytes(bytes(raw_phi))

    raw_enc = bytearray(medqa_onnx.read_bytes())
    raw_enc[100] ^= 0xFF
    medqa_onnx.write_bytes(bytes(raw_enc))

    mgr = OfflineAssetManager(EdgeConfig(), paths=paths, probe=_probe(64_000))
    assert mgr.select_llm().model_id is None
    with pytest.raises(AssetError) as exc_info:
        mgr.load_llm("phi2")
    assert exc_info.value.code == ErrorCode.ASSET_CHECKSUM_MISMATCH

    with caplog.at_level("WARNING"):
        assert mgr.encoder_variant().key == "distilled"
    assert any("medqa_ft" in r.message for r in caplog.records)

    orc = RagOrchestrator.from_config(paths=paths)
    try:
        assert orc.engine is None
        assert "sha-256" in orc.llm_reason.lower() and "differs from the manifest" in orc.llm_reason.lower()
    finally:
        orc.close()
