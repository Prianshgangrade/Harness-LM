"""Tests for harness_lm.config: path resolution, settings validation, env overrides, student variants."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest

from harness_lm import config
from harness_lm.config import (
    GenerationSettings,
    Paths,
    RerankSettings,
    RetrievalSettings,
    available_student_variants,
    default_student_variant,
    student_variants,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ CFG-001
def test_CFG_001_paths_resolve_against_repo_root_from_any_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HARNESS_LM_ROOT", raising=False)
    elsewhere = tmp_path / "somewhere" / "else"
    elsewhere.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    p = Paths()
    assert p.root == REPO_ROOT.resolve()
    assert p.outputs_dir == REPO_ROOT.resolve() / "outputs"
    assert p.medqa_split("val") == REPO_ROOT.resolve() / "data" / "medqa_raw" / "val.jsonl"
    assert p.distilled_onnx_int8 == (
        REPO_ROOT.resolve() / "outputs" / "harness_lm" / "student_onnx" / "student_encoder_quantized.onnx"
    )
    assert p.medqa_onnx_int8.relative_to(p.root).as_posix() == "outputs/medqa_student_quantized.onnx"
    assert p.phi2_gguf.relative_to(p.root).as_posix() == "models/phi-2.Q4_K_M.gguf"
    assert p.medqa_training_metrics.relative_to(p.root).as_posix() == "outputs/medqa_training_metrics.json"
    assert p.artifact_sizes.relative_to(p.root).as_posix() == "outputs/artifact_sizes.json"
    assert p.medqa_eval_results.relative_to(p.root).as_posix() == "results/medqa_rag_eval.json"


def test_CFG_001_paths_root_in_fresh_process_from_other_cwd(tmp_path: Path):
    env = {k: v for k, v in os.environ.items() if k != "HARNESS_LM_ROOT"}
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    r = subprocess.run(
        [sys.executable, "-c", "from harness_lm.config import Paths; print(Paths().root)"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert Path(r.stdout.strip()).resolve() == REPO_ROOT.resolve()


def test_CFG_001_harness_lm_root_env_overrides(tmp_root: Path):
    p = Paths()
    assert p.root == tmp_root.resolve()
    assert p.data_dir == tmp_root.resolve() / "data"
    assert p.medqa_hf == tmp_root.resolve() / "outputs" / "medqa_student_hf"
    # an explicit root always wins over the environment
    other = tmp_root / "other"
    assert Paths(root=other).models_dir == other / "models"


def test_CFG_001_index_dir_sanitises_names(tmp_path: Path):
    p = Paths(root=tmp_path)
    assert p.index_dir("medqa_ft-hnsw").name == "faiss_index_medqa_ft-hnsw"
    assert p.index_dir("medqa_ft-hnsw").parent == p.distill_dir
    # path separators and traversal cannot escape the index folder
    bad = p.index_dir("../../etc/passwd")
    assert bad.parent == p.distill_dir
    assert "/" not in bad.name and "\\" not in bad.name and ".." not in bad.name
    assert p.index_dir("a b:c\\d").name == "faiss_index_a_b_c_d"


def test_CFG_001_index_dir_rejects_empty_name_and_never_escapes(tmp_path: Path):
    p = Paths(root=tmp_path)
    # names without any alphanumeric character are rejected (empty, separators only, dots only, ...)
    for bad_name in ("", "///", "..", "   ", "?*"):
        with pytest.raises(ValueError):
            p.index_dir(bad_name)
    # names mixing separators / dots with real characters are neutralised and stay inside the index folder
    for name in ("\u00e9/../x", "../../a", "a/..", "x?*y"):
        d = p.index_dir(name)
        assert d.parent == p.distill_dir
        assert d.name.startswith("faiss_index_")
        assert all(ch.isalnum() or ch in "-_" for ch in d.name)


def test_CFG_001_split_paths_validate(tmp_path: Path):
    p = Paths(root=tmp_path)
    for split in config.SPLITS:
        assert p.medqa_split(split) == tmp_path / "data" / "medqa_raw" / f"{split}.jsonl"
        assert p.retriever_split(split) == tmp_path / "data" / f"medqa_retriever_{split}.jsonl"
    for bad in ("validation", "dev", "TEST", "", "../train"):
        with pytest.raises(ValueError, match="split"):
            p.medqa_split(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="split"):
            p.retriever_split(bad)  # type: ignore[arg-type]


def test_CFG_001_paths_is_frozen(tmp_path: Path):
    p = Paths(root=tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.root = Path("x")  # type: ignore[misc]


# ------------------------------------------------------------------------------------------------ CFG-002
def test_CFG_002_retrieval_settings_defaults_and_validation():
    s = RetrievalSettings()
    assert (s.index_type, s.mode, s.top_k, s.rrf_k) == ("hnsw", "hybrid", 5, 60)
    assert s.min_semantic_confidence == pytest.approx(0.40)
    RetrievalSettings(index_type="flat", mode="bm25", top_k=1, max_length=8)
    bad_kwargs = [
        {"index_type": "ivf"},
        {"mode": "dense"},
        {"top_k": 0},
        {"max_length": 7},
        {"encode_batch_size": 0},
        {"rrf_k": 0},
        {"min_candidate_pool": 0},
        {"semantic_weight": -0.1},
        {"lexical_weight": -1.0},
    ]
    for kw in bad_kwargs:
        with pytest.raises(ValueError):
            RetrievalSettings(**kw)


def test_CFG_002_rerank_settings_validation():
    s = RerankSettings()
    assert s.model == config.RERANKER_MODEL and s.candidates >= s.keep >= 1
    for kw in ({"candidates": 0}, {"keep": 0}):
        with pytest.raises(ValueError):
            RerankSettings(**kw)


def test_CFG_002_generation_settings_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("HARNESS_LM_N_THREADS", raising=False)
    monkeypatch.delenv("HARNESS_LM_N_GPU_LAYERS", raising=False)
    g = GenerationSettings()
    assert g.n_ctx == 2048 and g.seed == 42 and g.n_gpu_layers == 0
    assert 1 <= g.n_threads <= 8
    assert g.resolved_model_path(Paths(root=tmp_path)) == tmp_path / "models" / config.PHI2_FILENAME
    custom = tmp_path / "x.gguf"
    assert GenerationSettings(model_path=custom).resolved_model_path() == custom
    for kw in (
        {"n_ctx": 255},
        {"n_threads": 0},
        {"max_tokens": 0},
        {"mcq_max_tokens": 0},
        {"temperature": -0.01},
        {"temperature": 2.5},
    ):
        with pytest.raises(ValueError):
            GenerationSettings(**kw)
    assert GenerationSettings(temperature=0.0).temperature == 0.0


def test_CFG_002_env_overrides_threads_and_gpu_layers(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HARNESS_LM_N_THREADS", "3")
    monkeypatch.setenv("HARNESS_LM_N_GPU_LAYERS", "35")
    g = GenerationSettings()
    assert g.n_threads == 3 and g.n_gpu_layers == 35
    # explicit arguments beat the environment
    g2 = GenerationSettings(n_threads=2, n_gpu_layers=0)
    assert g2.n_threads == 2 and g2.n_gpu_layers == 0
    monkeypatch.setenv("HARNESS_LM_N_GPU_LAYERS", "-1")  # llama.cpp: -1 = offload all layers
    assert GenerationSettings().n_gpu_layers == -1


@pytest.mark.parametrize("value", ["abc", "2.5", "", " "])
def test_CFG_002_invalid_thread_env_rejected(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("HARNESS_LM_N_THREADS", value)
    if value == "":
        # an empty variable means "unset" -> default thread count
        assert GenerationSettings().n_threads >= 1
        return
    with pytest.raises(ValueError, match="HARNESS_LM_N_THREADS"):
        GenerationSettings()


@pytest.mark.parametrize("value", ["0", "-4"])
def test_CFG_002_non_positive_thread_env_rejected(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("HARNESS_LM_N_THREADS", value)
    with pytest.raises(ValueError, match="HARNESS_LM_N_THREADS"):
        GenerationSettings()


@pytest.mark.parametrize("value", ["all", "1.5", "ten"])
def test_CFG_002_invalid_gpu_layers_env_rejected(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("HARNESS_LM_N_GPU_LAYERS", value)
    with pytest.raises(ValueError, match="HARNESS_LM_N_GPU_LAYERS"):
        GenerationSettings()


# ------------------------------------------------------------------------------------------------ CFG-003
def _make_variant_files(onnx_path: Path, hf_dir: Path) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(b"onnx")
    hf_dir.mkdir(parents=True, exist_ok=True)
    (hf_dir / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_CFG_003_student_variants_order(tmp_path: Path):
    p = Paths(root=tmp_path)
    variants = student_variants(p)
    assert [v.key for v in variants] == ["medqa_ft", "distilled"]
    assert variants[0].onnx_path == p.medqa_onnx_int8 and variants[0].hf_dir == p.medqa_hf
    assert variants[1].onnx_path == p.distilled_onnx_int8 and variants[1].hf_dir == p.distilled_hf
    assert variants[0].tokenizer_json == p.medqa_hf / "tokenizer.json"
    assert all(v.label for v in variants)


def test_CFG_003_availability_reflects_disk(tmp_path: Path):
    p = Paths(root=tmp_path)
    assert available_student_variants(p) == {}

    # onnx without tokenizer is not available
    p.distilled_onnx_int8.parent.mkdir(parents=True)
    p.distilled_onnx_int8.write_bytes(b"x")
    assert available_student_variants(p) == {}

    (p.distilled_hf).mkdir(parents=True)
    (p.distilled_hf / "tokenizer.json").write_text("{}", encoding="utf-8")
    avail = available_student_variants(p)
    assert list(avail) == ["distilled"]
    assert default_student_variant(p).key == "distilled"

    # tokenizer without onnx is not available either
    p.medqa_hf.mkdir(parents=True)
    (p.medqa_hf / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert list(available_student_variants(p)) == ["distilled"]

    p.medqa_onnx_int8.write_bytes(b"x")
    assert list(available_student_variants(p)) == ["medqa_ft", "distilled"]
    assert default_student_variant(p).key == "medqa_ft"


def test_CFG_003_default_variant_error_names_every_candidate(tmp_path: Path):
    p = Paths(root=tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        default_student_variant(p)
    msg = str(excinfo.value)
    for v in student_variants(p):
        assert str(v.onnx_path) in msg
        assert str(v.tokenizer_json) in msg


def test_CFG_003_defaults_use_env_root(tmp_root: Path):
    assert available_student_variants() == {}
    with pytest.raises(FileNotFoundError, match="medqa_student_quantized"):
        default_student_variant()
    p = Paths()
    _make_variant_files(p.medqa_onnx_int8, p.medqa_hf)
    assert default_student_variant().onnx_path == tmp_root.resolve() / "outputs" / "medqa_student_quantized.onnx"


def test_CFG_003_repo_ships_both_students(paths: Paths):
    avail = available_student_variants(paths)
    assert set(avail) == {"medqa_ft", "distilled"}
    assert default_student_variant(paths).key == "medqa_ft"
