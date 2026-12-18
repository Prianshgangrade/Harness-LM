"""Tests for harness_lm.config: paths, settings validation, precedence helpers, student variants, constants."""

from __future__ import annotations

import dataclasses
import os
import re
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
from harness_lm.errors import ConfigError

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
@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("HARNESS_LM_N_THREADS", "HARNESS_LM_N_GPU_LAYERS", "HARNESS_LM_ENCODE_WORKERS"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_CFG_002_retrieval_settings_defaults_and_validation(clean_env):
    s = RetrievalSettings()
    assert (s.index_type, s.mode, s.top_k, s.rrf_k) == ("hnsw", "hybrid", 5, 60)
    assert s.min_semantic_confidence == pytest.approx(0.40)
    assert s.min_bm25_confidence == pytest.approx(3.0)
    assert s.min_term_coverage == pytest.approx(0.5)
    assert s.lexical_weight == 1.0 and s.semantic_weight == 1.0
    assert s.encode_workers == min(8, os.cpu_count() or 1)
    RetrievalSettings(index_type="flat", mode="bm25", top_k=1, max_length=8, encode_workers=1, min_term_coverage=1.0)
    bad_kwargs = [
        {"index_type": "ivf"},
        {"mode": "dense"},
        {"top_k": 0},
        {"max_length": 7},
        {"encode_batch_size": 0},
        {"encode_workers": 0},
        {"encode_workers": -2},
        {"rrf_k": 0},
        {"min_candidate_pool": 0},
        {"semantic_weight": -0.1},
        {"lexical_weight": -1.0},
        {"min_term_coverage": -0.01},
        {"min_term_coverage": 1.01},
    ]
    for kw in bad_kwargs:
        with pytest.raises(ConfigError):
            RetrievalSettings(**kw)
    with pytest.raises(ValueError):  # ConfigError is a ValueError (legacy callers)
        RetrievalSettings(top_k=0)


def test_CFG_002_rerank_settings_validation():
    s = RerankSettings()
    assert s.model == config.RERANKER_MODEL and s.candidates >= s.keep >= 1
    for kw in ({"candidates": 0}, {"keep": 0}):
        with pytest.raises(ConfigError):
            RerankSettings(**kw)


def test_CFG_002_generation_settings_defaults_and_validation(clean_env, tmp_path: Path):
    g = GenerationSettings()
    assert g.n_ctx == 2048 and g.seed == 42 and g.n_gpu_layers == 0
    assert 1 <= g.n_threads <= 8
    assert (g.max_query_tokens, g.template, g.n_batch, g.use_mmap) == (256, "phi2", 512, True)
    assert (g.generation_timeout_s, g.lock_wait_timeout_s, g.mcq_style) == (120.0, 300.0, "letter")
    assert g.resolved_model_path(Paths(root=tmp_path)) == tmp_path / "models" / config.PHI2_FILENAME
    custom = tmp_path / "x.gguf"
    assert GenerationSettings(model_path=custom).resolved_model_path() == custom
    for template in config.TEMPLATES:
        assert GenerationSettings(template=template).template == template
    assert GenerationSettings(mcq_style="rationale", max_query_tokens=16).mcq_style == "rationale"
    for kw in (
        {"n_ctx": 255},
        {"n_threads": 0},
        {"n_gpu_layers": -1},
        {"max_tokens": 0},
        {"mcq_max_tokens": 0},
        {"temperature": -0.01},
        {"temperature": 2.5},
        {"max_query_tokens": 15},
        {"template": "llama3"},
        {"n_batch": 0},
        {"generation_timeout_s": 0.0},
        {"generation_timeout_s": -1.0},
        {"lock_wait_timeout_s": 0},
        {"mcq_style": "cot"},
        {"context_safety_margin": -1},
    ):
        with pytest.raises(ConfigError):
            GenerationSettings(**kw)
    assert GenerationSettings(temperature=0.0).temperature == 0.0


def test_CFG_002_settings_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        GenerationSettings(n_threads=1).n_ctx = 4096  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        RetrievalSettings(encode_workers=1).top_k = 3  # type: ignore[misc]


def test_CFG_002_resolve_encode_workers_precedence(clean_env):
    default = min(8, os.cpu_count() or 1)
    assert config.resolve_encode_workers() == default
    assert config.resolve_encode_workers(yaml_value=0) == default  # 0 = unset in the YAML
    assert config.resolve_encode_workers(yaml_value=-1) == default
    assert config.resolve_encode_workers(yaml_value=3) == 3  # YAML beats the default
    clean_env.setenv("HARNESS_LM_ENCODE_WORKERS", "5")
    assert config.resolve_encode_workers(yaml_value=3) == 5  # env beats YAML
    assert config.resolve_encode_workers(2, yaml_value=3) == 2  # CLI beats env
    assert RetrievalSettings().encode_workers == 5  # default_factory goes through the helper
    clean_env.setenv("HARNESS_LM_ENCODE_WORKERS", "")
    assert config.resolve_encode_workers(yaml_value=3) == 3  # blank = unset
    for bad_cli in (0, -1, True, 1.5, "2"):
        with pytest.raises(ConfigError):
            config.resolve_encode_workers(bad_cli)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["abc", "2.5", "0", "-3", "1e3"])
def test_CFG_002_encode_workers_env_rejects_bad_values(clean_env, value: str):
    clean_env.setenv("HARNESS_LM_ENCODE_WORKERS", value)
    with pytest.raises(ConfigError, match="HARNESS_LM_ENCODE_WORKERS") as excinfo:
        config.resolve_encode_workers()
    assert excinfo.value.code.value == "CONFIG_INVALID"
    with pytest.raises(ConfigError):
        RetrievalSettings()
    # an explicit CLI value never reads the environment
    assert config.resolve_encode_workers(4) == 4


def test_CFG_002_resolve_n_threads(clean_env):
    physical = None
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    cores = physical or os.cpu_count() or 1
    assert config.resolve_n_threads() == max(1, min(8, cores))
    assert config.resolve_n_threads(cap=1) == 1
    assert config.resolve_n_threads(cap=1000) == cores
    assert GenerationSettings().n_threads == config.resolve_n_threads()
    clean_env.setenv("HARNESS_LM_N_THREADS", "3")
    assert config.resolve_n_threads(cap=1) == 3  # env beats the cap
    g = GenerationSettings()
    assert g.n_threads == 3
    assert GenerationSettings(n_threads=2).n_threads == 2  # explicit arguments beat the environment


def test_CFG_002_resolve_n_threads_without_psutil(clean_env, monkeypatch: pytest.MonkeyPatch):
    import builtins

    real_import = builtins.__import__

    def no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("psutil missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_psutil)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert config.resolve_n_threads() == 6
    assert config.resolve_n_threads(cap=4) == 4
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert config.resolve_n_threads() == 1


def test_CFG_002_resolve_n_gpu_layers(clean_env):
    assert config.resolve_n_gpu_layers() is None
    assert GenerationSettings().n_gpu_layers == 0
    clean_env.setenv("HARNESS_LM_N_GPU_LAYERS", "35")
    assert config.resolve_n_gpu_layers() == 35
    assert GenerationSettings().n_gpu_layers == 35
    assert GenerationSettings(n_gpu_layers=0).n_gpu_layers == 0
    clean_env.setenv("HARNESS_LM_N_GPU_LAYERS", "0")
    assert config.resolve_n_gpu_layers() == 0


@pytest.mark.parametrize("name", ["HARNESS_LM_N_THREADS", "HARNESS_LM_N_GPU_LAYERS", "HARNESS_LM_ENCODE_WORKERS"])
@pytest.mark.parametrize("value", ["abc", "2.5", "ten", "1 2"])
def test_CFG_002_env_rejects_non_integers(clean_env, name: str, value: str):
    clean_env.setenv(name, value)
    resolver = {
        "HARNESS_LM_N_THREADS": config.resolve_n_threads,
        "HARNESS_LM_N_GPU_LAYERS": config.resolve_n_gpu_layers,
        "HARNESS_LM_ENCODE_WORKERS": config.resolve_encode_workers,
    }[name]
    with pytest.raises(ConfigError, match=name):
        resolver()


@pytest.mark.parametrize("name,value", [("HARNESS_LM_N_THREADS", "0"), ("HARNESS_LM_N_GPU_LAYERS", "-1")])
def test_CFG_002_env_rejects_out_of_range(clean_env, name: str, value: str):
    clean_env.setenv(name, value)
    with pytest.raises(ConfigError, match=name):
        GenerationSettings()


def test_CFG_002_blank_env_means_unset(clean_env):
    clean_env.setenv("HARNESS_LM_N_THREADS", " ")
    clean_env.setenv("HARNESS_LM_N_GPU_LAYERS", "")
    g = GenerationSettings()
    assert g.n_threads >= 1 and g.n_gpu_layers == 0


# ------------------------------------------------------------------------------------------------ CFG-003
def _make_variant_files(onnx_path: Path, hf_dir: Path) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(b"onnx")
    hf_dir.mkdir(parents=True, exist_ok=True)
    (hf_dir / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_CFG_003_student_variants_order(tmp_path: Path):
    p = Paths(root=tmp_path)
    variants = student_variants(p)
    assert [v.key for v in variants] == ["medqa_ft", "distilled", "rationale_ft"]
    assert variants[0].onnx_path == p.medqa_onnx_int8 and variants[0].hf_dir == p.medqa_hf
    assert variants[1].onnx_path == p.distilled_onnx_int8 and variants[1].hf_dir == p.distilled_hf
    assert variants[2].onnx_path == p.rationale_onnx_int8 and variants[2].hf_dir == p.rationale_hf
    assert variants[2].onnx_path.relative_to(tmp_path).as_posix() == "outputs/rationale_student_quantized.onnx"
    assert variants[2].hf_dir.relative_to(tmp_path).as_posix() == "outputs/rationale_student_hf"
    assert variants[0].tokenizer_json == p.medqa_hf / "tokenizer.json"
    assert all(v.label for v in variants) and len({v.label for v in variants}) == 3


def test_CFG_003_availability_reflects_disk(tmp_path: Path):
    p = Paths(root=tmp_path)
    assert available_student_variants(p) == {}

    # onnx without tokenizer is not available
    p.distilled_onnx_int8.parent.mkdir(parents=True)
    p.distilled_onnx_int8.write_bytes(b"x")
    assert available_student_variants(p) == {}

    p.distilled_hf.mkdir(parents=True)
    (p.distilled_hf / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert list(available_student_variants(p)) == ["distilled"]
    assert default_student_variant(p).key == "distilled"

    # tokenizer without onnx is not available either
    p.medqa_hf.mkdir(parents=True)
    (p.medqa_hf / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert list(available_student_variants(p)) == ["distilled"]

    p.medqa_onnx_int8.write_bytes(b"x")
    assert list(available_student_variants(p)) == ["medqa_ft", "distilled"]
    assert default_student_variant(p).key == "medqa_ft"

    _make_variant_files(p.rationale_onnx_int8, p.rationale_hf)
    assert list(available_student_variants(p)) == ["medqa_ft", "distilled", "rationale_ft"]
    assert default_student_variant(p).key == "medqa_ft"


def test_CFG_003_rationale_only(tmp_path: Path):
    p = Paths(root=tmp_path)
    _make_variant_files(p.rationale_onnx_int8, p.rationale_hf)
    assert list(available_student_variants(p)) == ["rationale_ft"]
    assert default_student_variant(p).key == "rationale_ft"


def test_CFG_003_default_variant_error_names_every_candidate(tmp_path: Path):
    p = Paths(root=tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        default_student_variant(p)
    msg = str(excinfo.value)
    for v in student_variants(p):
        assert str(v.onnx_path) in msg
        assert str(v.tokenizer_json) in msg
    assert "rationale_student_quantized.onnx" in msg


def test_CFG_003_defaults_use_env_root(empty_root: Path):
    assert available_student_variants() == {}
    with pytest.raises(FileNotFoundError, match="medqa_student_quantized"):
        default_student_variant()
    p = Paths()
    _make_variant_files(p.medqa_onnx_int8, p.medqa_hf)
    assert default_student_variant().onnx_path == empty_root.resolve() / "outputs" / "medqa_student_quantized.onnx"


def test_CFG_003_repo_ships_two_students(paths: Paths):
    """A fresh clone has medqa_ft and distilled; rationale_ft is absent until trained."""
    avail = available_student_variants(paths)
    assert {"medqa_ft", "distilled"} <= set(avail)
    assert default_student_variant(paths).key == "medqa_ft"
    tracked = subprocess.run(
        ["git", "ls-files", "outputs/rationale_student_quantized.onnx"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if not tracked.stdout.strip():  # not committed yet -> on a fresh clone it is absent
        assert "rationale_ft" not in available_student_variants(Paths(root=REPO_ROOT / "nonexistent-clone"))


def test_CFG_003_tmp_root_fixture_has_committed_students(tmp_root: Path):
    avail = available_student_variants(Paths())
    assert set(avail) == {"medqa_ft", "distilled"}
    for v in avail.values():
        assert v.onnx_path.is_relative_to(tmp_root.resolve()) or v.onnx_path.is_relative_to(tmp_root)
        assert not v.onnx_path.is_symlink()
        assert os.stat(v.onnx_path).st_nlink == 1  # a copy, never a hard link to the shipped file
    assert Paths().medqa_split("val").is_file()
    assert not Paths().medqa_split("train").exists()


# ------------------------------------------------------------------------------------------------ CFG-004
EXPECTED_RELATIVE = {
    "config_dir": "config",
    "edge_config": "config/edge_config.yaml",
    "manifest": "models/manifest.json",
    "llms_dir": "models/llms",
    "tinyllama_gguf": "models/llms/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "qwen_med_gguf": "models/llms/qwen2.5-1.5b-med-qlora.Q4_K_M.gguf",
    "qwen_base_dir": "models/hf/Qwen2.5-1.5B-Instruct",
    "medmcqa_dir": "data/medmcqa",
    "med_knowledge_dir": "data/med_knowledge",
    "med_knowledge_corpus": "data/med_knowledge/corpus.jsonl",
    "med_knowledge_manifest": "data/med_knowledge/build_manifest.json",
    "sft_dir": "data/sft",
    "rationale_hf": "outputs/rationale_student_hf",
    "rationale_onnx_fp32": "outputs/rationale_student.onnx",
    "rationale_onnx_int8": "outputs/rationale_student_quantized.onnx",
    "rationale_training_metrics": "outputs/rationale_training_metrics.json",
    "rationale_training_plot": "outputs/rationale_training_plot.png",
    "rationale_checkpoint_dir": "models/rationale_retriever_checkpoints/best",
    "qlora_dir": "outputs/qwen_med_qlora",
    "qlora_adapter_dir": "outputs/qwen_med_qlora/adapter",
    "qlora_merged_dir": "outputs/qwen_med_qlora/merged",
    "qlora_metrics": "outputs/qwen_med_qlora/qlora_metrics.json",
    "clinical_eval_results": "results/clinical_rag_eval.json",
    "confidence_calibration": "results/confidence_calibration.json",
    # main's members keep their paths
    "reranker_local_dir": "models/cross-encoder-ms-marco-MiniLM-L-6-v2",
    "phi2_gguf": "models/phi-2.Q4_K_M.gguf",
    "historical_results_dir": "results/historical",
}


def test_CFG_004_new_paths_resolve_under_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HARNESS_LM_CONFIG", raising=False)
    p = Paths(root=tmp_path)
    for name, rel in EXPECTED_RELATIVE.items():
        value = getattr(p, name)
        assert isinstance(value, Path), name
        assert value == tmp_path / rel, name
        assert p.relative(value) == rel, name


def test_CFG_004_split_members(tmp_path: Path):
    p = Paths(root=tmp_path)
    assert config.MEDMCQA_SPLITS == ("train", "validation")
    for split in config.MEDMCQA_SPLITS:
        assert p.relative(p.medmcqa_split(split)) == f"data/medmcqa/{split}.jsonl"
    for split in ("train", "val", "test"):
        assert p.relative(p.sft_split(split)) == f"data/sft/medmcqa_rationale_{split}.jsonl"
    for split in ("train", "val"):
        assert p.relative(p.rationale_retriever_split(split)) == f"data/rationale_retriever_{split}.jsonl"
    bad = {
        "medmcqa_split": ("val", "test", "dev", "", "../train", "TRAIN"),
        "sft_split": ("validation", "dev", "", "../x"),
        "rationale_retriever_split": ("test", "validation", "", "../x"),
    }
    for method, values in bad.items():
        for value in values:
            with pytest.raises(ValueError, match="split"):
                getattr(p, method)(value)


def test_CFG_004_relative_rejects_outside_root(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    p = Paths(root=root)
    assert p.relative(root / "models" / "x.gguf") == "models/x.gguf"
    assert p.relative("outputs/a/b.json") == "outputs/a/b.json"  # relative input = root-relative
    assert p.relative(root / "data" / ".." / "data" / "z.jsonl") == "data/z.jsonl"
    for outside in (tmp_path / "other" / "x.gguf", root / ".." / "x.txt", "../x.txt", tmp_path):
        with pytest.raises(ValueError, match="outside"):
            p.relative(outside)
    if os.name == "nt":
        other_drive = "Z:/x.gguf" if not str(root).upper().startswith("Z:") else "Y:/x.gguf"
        with pytest.raises(ValueError):
            p.relative(other_drive)


def test_CFG_004_harness_lm_config_overrides_edge_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    p = Paths(root=tmp_path)
    monkeypatch.delenv("HARNESS_LM_CONFIG", raising=False)
    assert p.edge_config == tmp_path / "config" / "edge_config.yaml"
    custom = tmp_path / "elsewhere" / "edge.yaml"
    monkeypatch.setenv("HARNESS_LM_CONFIG", str(custom))
    assert p.edge_config == custom
    monkeypatch.setenv("HARNESS_LM_CONFIG", "conf/alt.yaml")  # relative -> under root, not the CWD
    assert p.edge_config == tmp_path / "conf" / "alt.yaml"
    monkeypatch.setenv("HARNESS_LM_CONFIG", "")
    assert p.edge_config == tmp_path / "config" / "edge_config.yaml"


def test_CFG_004_repo_edge_config_path(paths: Paths, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HARNESS_LM_CONFIG", raising=False)
    assert paths.edge_config == REPO_ROOT / "config" / "edge_config.yaml"
    assert paths.edge_config.is_file()


# ------------------------------------------------------------------------------------------------ CFG-005 (integration)
PHI2_SHA = "324356668fa5ba9f4135de348447bb2bbe2467eaa1b8fcfb53719de62fbd2499"
SHARED_CONSTANTS = (
    "DEFAULT_CORPUS",
    "CORPUS_KEYS",
    "CORPUS_MEDQA_MEMORY",
    "CORPUS_MEDQA_MEMORY_DEMO",
    "CORPUS_MED_KNOWLEDGE",
    "CORPUS_DEMO",
    "CUSTOM_CORPUS_KEY_RE",
    "CUSTOM_CORPUS_CACHE_SIZE",
    "MEDMCQA_HF_REPO",
    "MEDMCQA_FILES",
    "MEDMCQA_SPLITS",
    "PUBMEDQA_HF_REPO",
    "PUBMEDQA_FILES",
    "QWEN_BASE_MODEL",
    "TINYLLAMA_REPO_ID",
    "TINYLLAMA_FILENAME",
    "QWEN_MED_GGUF_FILENAME",
    "LLAMA_CPP_REPO_URL",
    "LLAMA_CPP_TAG",
    "LLAMA_CPP_WHEEL_INDEX",
    "LLAMA_CPP_INSTALL_HINT",
    "OFFLINE_ENV_DEFAULTS",
    "TEMPLATES",
    "NEAR_DUP_NGRAM",
    "NEAR_DUP_THRESHOLD",
    "NEAR_DUP_STEM_JACCARD",
    "NEAR_DUP_MIN_SHARED_OPTIONS",
    "SHORT_STEM_WORDS",
    "SFT_TARGET_MAX_WORDS",
    "SFT_TARGET_MAX_TOKENS",
    "PINNED_SHA256",
    "IN_DOMAIN_PROBES",
    "OFF_DOMAIN_PROBE",
    "OFF_DOMAIN_CALIBRATION_QUERIES",
    "MAX_REQUEST_BYTES",
)


def test_CFG_005_corpus_and_dataset_constants():
    assert config.DEFAULT_CORPUS == "medqa-memory"
    assert config.CORPUS_KEYS == ("medqa-memory", "medqa-memory-demo", "med-knowledge", "demo")
    assert re.fullmatch(config.CUSTOM_CORPUS_KEY_RE, "custom-0123456789ab")
    for bad in ("custom-0123456789AB", "custom-0123", "../x.txt", "custom-0123456789abc", "C:/x.txt"):
        assert not re.fullmatch(config.CUSTOM_CORPUS_KEY_RE, bad), bad
    assert config.CUSTOM_CORPUS_CACHE_SIZE == 4
    assert config.MEDMCQA_HF_REPO == "openlifescienceai/medmcqa"
    assert config.MEDMCQA_FILES == {
        "train": "data/train-00000-of-00001.parquet",
        "validation": "data/validation-00000-of-00001.parquet",
    }
    assert config.PUBMEDQA_HF_REPO == "qiaojin/PubMedQA"
    assert config.PUBMEDQA_FILES == {
        "pqa_artificial": "pqa_artificial/train-00000-of-00001.parquet",
        "pqa_labeled": "pqa_labeled/train-00000-of-00001.parquet",
    }
    assert config.QWEN_BASE_MODEL == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config.TINYLLAMA_REPO_ID == "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
    assert config.LLAMA_CPP_REPO_URL == "https://github.com/ggml-org/llama.cpp"
    assert config.LLAMA_CPP_TAG and config.LLAMA_CPP_TAG.startswith("b") and config.LLAMA_CPP_TAG[1:].isdigit()
    assert config.LLAMA_CPP_WHEEL_INDEX == "https://abetlen.github.io/llama-cpp-python/whl/cpu"
    assert "llama-cpp-python" in config.LLAMA_CPP_INSTALL_HINT
    assert config.LLAMA_CPP_WHEEL_INDEX in config.LLAMA_CPP_INSTALL_HINT
    assert config.OFFLINE_ENV_DEFAULTS == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }
    assert config.TEMPLATES == ("phi2", "chatml", "zephyr")
    assert (config.NEAR_DUP_NGRAM, config.NEAR_DUP_THRESHOLD) == (8, 0.5)
    assert (config.NEAR_DUP_STEM_JACCARD, config.NEAR_DUP_MIN_SHARED_OPTIONS, config.SHORT_STEM_WORDS) == (0.5, 2, 8)
    assert (config.SFT_TARGET_MAX_WORDS, config.SFT_TARGET_MAX_TOKENS) == (150, 240)
    assert config.MAX_REQUEST_BYTES == 65536
    assert config.PINNED_SHA256["models/phi-2.Q4_K_M.gguf"] == PHI2_SHA
    for rel, sha in config.PINNED_SHA256.items():
        assert re.fullmatch(r"[0-9a-f]{64}", sha), rel
        assert not rel.startswith("/") and ".." not in rel.split("/")
    assert len(config.IN_DOMAIN_PROBES) == 3
    assert config.OFF_DOMAIN_PROBE == "how do I configure a kubernetes ingress controller"
    queries = config.OFF_DOMAIN_CALIBRATION_QUERIES
    assert len(queries) >= 40 and len(set(queries)) == len(queries)
    assert config.OFF_DOMAIN_PROBE in queries
    medical = re.compile(
        r"\b(patient|disease|symptom|pain|drug|dose|treatment|diagnos\w*|clinic\w*|medic\w*|infection|cancer|"
        r"heart|blood|fever|surgery|therapy|syndrome|pneumonia|vomiting)\b",
        re.I,
    )
    assert [q for q in queries if medical.search(q)] == []


def _defined_names(text: str) -> set[str]:
    return set(re.findall(r"^([A-Z][A-Z0-9_]+)\s*(?::[^=\n]+)?=", text, re.M))


def test_CFG_005_constants_are_imported_not_redefined():
    config_src = (REPO_ROOT / "src" / "harness_lm" / "config.py").read_text(encoding="utf-8")
    defined_in_config = _defined_names(config_src)
    assert set(SHARED_CONSTANTS) <= defined_in_config
    files = [p for p in (REPO_ROOT / "src").rglob("*.py") if p.name != "config.py"]
    files += list((REPO_ROOT / "scripts").glob("*.py")) + [REPO_ROOT / "app.py", REPO_ROOT / "rag_pipeline.py"]
    offenders = []
    for path in files:
        names = _defined_names(path.read_text(encoding="utf-8"))
        for name in sorted(names & set(SHARED_CONSTANTS)):
            offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}: {name}")
    # a module may re-export by alias (`TEMPLATES = config.TEMPLATES`) - that line names config explicitly
    real = []
    for item in offenders:
        rel, name = item.split(": ")
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if not re.search(rf"^{name}\s*(?::[^=\n]+)?=\s*(?:config|_config|cfg)\.{name}\b", text, re.M):
            real.append(item)
    assert real == [], f"constants redefined outside config.py: {real}"
