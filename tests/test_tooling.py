"""Repository tooling tests: packaging metadata, requirements files, .gitignore, harness self-test, agent pointers.

TOL-001/002/003/005/009 belong to area `tooling`; TOL-004 (light imports) and TOL-007 (merge cleanup) are
cross-cutting `integration` features verified after every module exists.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pkgutil
import re
import shutil
import subprocess
import sys
import uuid
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
DISPATCH = REPO_ROOT / "harness" / "hooks" / "dispatch.py"
# Built at runtime so this file does not itself contain the forbidden shim name.
FLOAT8_SHIM = "float8_" + "e8m0fnu"


def _pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _git() -> str:
    git = shutil.which("git")
    assert git, "git must be installed for the tooling tests"
    return git


def _names(reqs: list[str]) -> set[str]:
    return {canonicalize_name(Requirement(r).name) for r in reqs}


# ------------------------------------------------------------------------------------------------ TOL-001
def test_TOL_001_project_metadata():
    proj = _pyproject()
    assert proj["build-system"]["build-backend"] == "setuptools.build_meta"
    setuptools_req = [Requirement(r) for r in proj["build-system"]["requires"] if r.startswith("setuptools")]
    assert setuptools_req
    assert setuptools_req[0].specifier.contains("64") and not setuptools_req[0].specifier.contains("63")

    project = proj["project"]
    assert project["name"] == "harness-lm"
    spec = Requirement("python" + project["requires-python"]).specifier
    for ok in ("3.10", "3.11", "3.12"):
        assert spec.contains(ok), ok
    for bad in ("3.9", "3.13", "3.14"):
        assert not spec.contains(bad), bad

    core_reqs = {canonicalize_name(Requirement(r).name): Requirement(r) for r in project["dependencies"]}
    assert set(core_reqs) == {"numpy", "faiss-cpu", "onnxruntime", "tokenizers", "pydantic", "pyyaml", "psutil"}
    assert core_reqs["pydantic"].specifier.contains("2.6.0") and not core_reqs["pydantic"].specifier.contains("1.10")

    extras = project["optional-dependencies"]
    assert {"rerank", "llm", "app", "api", "train", "qlora", "dev"} <= set(extras)
    assert {"sentence-transformers", "torch", "transformers"} <= _names(extras["rerank"])
    assert _names(extras["llm"]) == {"llama-cpp-python"}
    assert "streamlit" in _names(extras["app"])
    assert _names(extras["api"]) == {"fastapi", "uvicorn"}
    assert {"torch", "transformers", "datasets", "ir-datasets", "onnx", "huggingface-hub"} <= _names(extras["train"])
    assert _names(extras["qlora"]) == {"peft", "accelerate", "bitsandbytes"}
    bnb = next(Requirement(r) for r in extras["qlora"] if Requirement(r).name == "bitsandbytes")
    assert bnb.marker is not None, "bitsandbytes needs a platform marker (no wheel everywhere)"
    assert "platform" in str(bnb.marker)
    assert {"pytest", "ruff", "httpx"} <= _names(extras["dev"])

    # httpx is a test dependency only; heavy deps never leak into the core runtime
    for extra, reqs in extras.items():
        if extra not in ("dev", "all"):
            assert "httpx" not in _names(reqs), f"httpx in extra {extra!r}"
    assert "httpx" not in core_reqs
    heavy = {"torch", "transformers", "sentence-transformers", "llama-cpp-python", "streamlit", "fastapi", "peft"}
    assert not set(core_reqs) & heavy

    assert project["scripts"]["harness-lm"] == "harness_lm.cli:main"
    assert proj["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]


def test_TOL_001_pytest_and_ruff_config():
    tool = _pyproject()["tool"]
    ini = tool["pytest"]["ini_options"]
    assert ini["testpaths"] == ["tests"]
    assert ini["pythonpath"] == ["src"]
    assert "--strict-markers" in ini["addopts"].split()
    declared = {m.split(":")[0].strip() for m in ini["markers"]}
    assert declared == {"network", "model", "gpu", "data", "api", "qlora"}

    ruff = tool["ruff"]
    assert ruff["line-length"] == 120
    assert ruff["target-version"] == "py310"
    assert "docs/archive" in ruff["extend-exclude"]
    assert {"E", "F", "I"} <= set(ruff["lint"]["select"])


def test_TOL_001_strict_markers_reject_unknown_marker(tmp_path: Path):
    test = tmp_path / "test_unknown_marker.py"
    test.write_text("import pytest\n\n@pytest.mark.not_a_marker\ndef test_x():\n    pass\n", encoding="utf-8")
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--strict-markers", str(test)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode != 0
    assert "not_a_marker" in r.stdout + r.stderr


def test_TOL_001_declared_markers_are_accepted(tmp_path: Path):
    """Every marker the design uses is registered in the repo's pytest config (strict markers)."""
    marks = "".join(f"@pytest.mark.{m}\n" for m in ("network", "model", "gpu", "data", "api", "qlora"))
    probe = tmp_path / "test_marker_probe.py"
    probe.write_text(f"import pytest\n\n{marks}def test_probe():\n    pass\n", encoding="utf-8")
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-c",
            str(REPO_ROOT / "pyproject.toml"),
            "--rootdir",
            str(tmp_path),
            str(probe),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "1 passed" in r.stdout


# ------------------------------------------------------------------------------------------------ TOL-002
def _parse_requirements(path: Path) -> tuple[list[str], list[Requirement]]:
    """Return (option lines, requirement lines) of a pip requirements file; fails on unparsable lines."""
    options: list[str] = []
    reqs: list[Requirement] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            options.append(line)
            continue
        reqs.append(Requirement(line))  # raises InvalidRequirement on garbage
    return options, reqs


def _by_name(reqs: list[Requirement]) -> dict[str, Requirement]:
    return {canonicalize_name(r.name): r for r in reqs}


def test_TOL_002_requirements_txt_matches_pyproject():
    from harness_lm import config

    options, reqs = _parse_requirements(REPO_ROOT / "requirements.txt")
    assert f"--extra-index-url {config.LLAMA_CPP_WHEEL_INDEX}" in options
    assert not any(o.startswith("-e") for o in options), "requirements.txt must not install the package (-e .)"
    have = _by_name(reqs)
    assert len(have) == len(reqs), "duplicate requirement lines"

    project = _pyproject()["project"]
    wanted: list[str] = list(project["dependencies"])
    for extra in ("rerank", "llm", "app", "api", "train"):
        wanted += project["optional-dependencies"][extra]
    wanted_names = set()
    for line in wanted:
        req = Requirement(line)
        name = canonicalize_name(req.name)
        wanted_names.add(name)
        assert name in have, f"{name} from pyproject missing in requirements.txt"
        assert str(have[name].specifier) == str(req.specifier), f"{name}: {have[name].specifier} != {req.specifier}"
    # nothing beyond core + those extras (qlora lives in requirements-gpu.txt, httpx in dev)
    assert set(have) == wanted_names, sorted(set(have) ^ wanted_names)
    assert not {"httpx", "peft", "accelerate", "bitsandbytes", "pytest", "ruff"} & set(have)
    for name, req in have.items():
        assert "nvrtc" not in name and name != "onnxruntime-gpu"
        assert "+" not in str(req.specifier), f"{name} pins a local (+cu) version"


def test_TOL_002_requirements_gpu_txt():
    path = REPO_ROOT / "requirements-gpu.txt"
    options, reqs = _parse_requirements(path)
    assert any(o.startswith("--extra-index-url https://download.pytorch.org/whl/cu") for o in options)
    assert "-r requirements.txt" in options
    have = _by_name(reqs)
    assert "torch" in have and have["torch"].specifier.contains("2.6.0")
    assert not have["torch"].specifier.contains("2.5.1")
    assert "+" not in str(have["torch"].specifier)
    # the CUDA torch line comes before the CPU runtime include
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    assert lines.index("torch>=2.6") < lines.index("-r requirements.txt")
    # the qlora extra, with the same ranges as pyproject
    qlora = {
        canonicalize_name(Requirement(r).name): Requirement(r)
        for r in _pyproject()["project"]["optional-dependencies"]["qlora"]
    }
    for name, req in qlora.items():
        assert name in have, f"{name} (qlora extra) missing in requirements-gpu.txt"
        assert str(have[name].specifier) == str(req.specifier)
        assert str(have[name].marker) == str(req.marker)
    for r in reqs:
        assert "nvrtc" not in canonicalize_name(r.name), r
        assert canonicalize_name(r.name) != "onnxruntime-gpu"
    text = path.read_text(encoding="utf-8").lower()
    assert "cu126" in text and "cu128" in text and "blackwell" in text  # comments explain how to pick the index


def test_TOL_002_requirement_floors_are_satisfiable():
    """Every range is satisfied by the versions installed together in the dev venv (a co-installable set).

    Packages that the CPU dev venv does not carry (api/qlora extras, ir_datasets) cannot be checked offline;
    the core/runtime ones must be installed.
    """
    must_be_installed = {"numpy", "faiss-cpu", "onnxruntime", "tokenizers", "pydantic", "pyyaml", "psutil"}
    must_be_installed |= {"torch", "transformers", "sentence-transformers", "llama-cpp-python", "streamlit"}
    checked = set()
    for fname in ("requirements.txt", "requirements-gpu.txt"):
        _, reqs = _parse_requirements(REPO_ROOT / fname)
        for req in reqs:
            name = canonicalize_name(req.name)
            try:
                installed = metadata.version(req.name)
            except metadata.PackageNotFoundError:
                assert name not in must_be_installed, f"{fname}: {req.name} is not installed in the dev venv"
                continue
            public = installed.split("+", 1)[0]
            assert req.specifier.contains(public, prereleases=True), f"{fname}: {req} vs installed {installed}"
            checked.add(name)
    assert must_be_installed <= checked


def test_TOL_002_no_float8_shim_and_gpu_probe_renamed():
    offenders = []
    skip = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}
    archive = REPO_ROOT / "docs" / "archive"
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        d = Path(dirpath)
        dirnames[:] = [n for n in dirnames if n not in skip and d / n != archive and not n.endswith(".egg-info")]
        for fn in filenames:
            if fn.endswith(".py"):
                p = d / fn
                if FLOAT8_SHIM in p.read_text(encoding="utf-8", errors="ignore"):
                    offenders.append(p.relative_to(REPO_ROOT).as_posix())
    assert offenders == [], f"torch float8 monkey-patch still present in: {offenders}"
    assert not (REPO_ROOT / "scripts" / "test_gpu.py").exists()
    assert (REPO_ROOT / "scripts" / "check_gpu.py").is_file()
    assert not (REPO_ROOT / "requirements-windows-cuda.txt").exists()


# ------------------------------------------------------------------------------------------------ TOL-003
NOT_IGNORED = [
    "outputs/harness_lm/student_onnx/student_encoder_quantized.onnx",
    "outputs/harness_lm/student_hf/config.json",
    "outputs/harness_lm/student_hf/tokenizer.json",
    "outputs/harness_lm/student_hf/tokenizer_config.json",
    "outputs/harness_lm/training_metrics.json",
    "outputs/harness_lm/best_metrics.json",
    "outputs/medqa_student_hf/config.json",
    "outputs/medqa_student_hf/tokenizer.json",
    "outputs/medqa_student_hf/tokenizer_config.json",
    "outputs/medqa_student_quantized.onnx",
    "outputs/medqa_training_metrics.json",
    "outputs/medqa_training_plot.png",
    "outputs/artifact_sizes.json",
    "outputs/rationale_student_hf/config.json",
    "outputs/rationale_student_hf/tokenizer.json",
    "outputs/rationale_student_hf/tokenizer_config.json",
    "outputs/rationale_student_quantized.onnx",
    "outputs/rationale_training_metrics.json",
    "outputs/rationale_training_plot.png",
    "outputs/qwen_med_qlora/qlora_metrics.json",
    "data/medqa_raw/val.jsonl",
    "data/med_knowledge/build_manifest.json",
    "config/edge_config.yaml",
    "results/medqa_rag_eval.json",
    "results/retriever_eval.json",
    "results/latency.json",
    "results/clinical_rag_eval.json",
    "results/clinical_rag_eval.predictions.jsonl",
    "results/confidence_calibration.json",
    "results/historical/README.md",
    "results/historical/medqa_top10_eval.json",
    "results/historical/run/predictions.jsonl",
    ".claude/settings.json",
    ".streamlit/config.toml",
    ".gitattributes",
    "src/harness_lm/config.py",
    "scripts/check_gpu.py",
    "tests/conftest.py",
    "requirements.txt",
    "requirements-gpu.txt",
    "pyproject.toml",
]
IGNORED = [
    "src/harness_lm.egg-info/PKG-INFO",
    "harness_lm.egg-info/SOURCES.txt",
    "build/lib/harness_lm/config.py",
    "dist/harness_lm-0.3.0-py3-none-any.whl",
    ".pytest_cache/v/cache/nodeids",
    ".ruff_cache/0.6.0/123",
    ".mypy_cache/3.12/x.json",
    ".streamlit/secrets.toml",
    ".claude/settings.local.json",
    ".env",
    ".env.local",
    ".venv/Scripts/python.exe",
    "src/harness_lm/__pycache__/config.cpython-312.pyc",
    "tools/llama.cpp/convert_hf_to_gguf.py",
    "models/phi-2.Q4_K_M.gguf",
    "models/manifest.json",
    "models/llms/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "models/llms/qwen2.5-1.5b-med-qlora.Q4_K_M.gguf",
    "models/hf/Qwen2.5-1.5B-Instruct/config.json",
    "models/cross-encoder-ms-marco-MiniLM-L-6-v2/config.json",
    "models/medqa_retriever_checkpoints/best/model.safetensors",
    "outputs/harness_lm/faiss_index_demo-hnsw/index.faiss",
    "outputs/harness_lm/faiss_index_demo-hnsw/metadata.json",
    "outputs/harness_lm/faiss_index_medqa-memory_medqa-ft_hnsw/metadata.json",
    "outputs/harness_lm/student_hf/model.safetensors",
    "outputs/harness_lm/student_onnx/student_encoder.onnx",
    "outputs/medqa_student.onnx",
    "outputs/medqa_student_hf/model.safetensors",
    "outputs/rationale_student.onnx",
    "outputs/rationale_student_hf/model.safetensors",
    "outputs/qwen_med_qlora/adapter/adapter_model.safetensors",
    "outputs/qwen_med_qlora/adapter/adapter_config.json",
    "outputs/qwen_med_qlora/merged/config.json",
    "outputs/qwen_med_qlora_synthetic/qlora_metrics.json",
    "outputs/harness_lm_synthetic/student_onnx/student_encoder_quantized.onnx",
    "outputs/medqa_synthetic/medqa_training_metrics.json",
    "outputs/scratch.txt",
    "data/medqa_raw/train.jsonl",
    "data/medqa_raw/test.jsonl",
    "data/medqa_retriever_train.jsonl",
    "data/medqa_retriever_val.jsonl",
    "data/medqa_retriever_manifest.json",
    "data/medqa_teacher_margins.pt",
    "data/medmcqa/train.jsonl",
    "data/medmcqa/validation.jsonl",
    "data/med_knowledge/corpus.jsonl",
    "data/sft/medmcqa_rationale_train.jsonl",
    "data/rationale_retriever_train.jsonl",
    "data/nfcorpus/corpus.jsonl",
    "weights.bin",
    "checkpoint.pt",
    "checkpoint.pth",
    "somewhere/model.safetensors",
    "somewhere/model.onnx",
    "somewhere/model.gguf",
    "results/plot.png",
]


def _check_ignore(repo: Path, rel_paths: list[str]) -> subprocess.CompletedProcess:
    # bytes I/O: text mode on Windows would send CRLF and git would look up "path\r"
    r = subprocess.run(
        [_git(), "check-ignore", "--no-index", "--stdin"],
        cwd=repo,
        input=("\n".join(rel_paths) + "\n").encode("utf-8"),
        capture_output=True,
        timeout=60,
    )
    assert r.returncode in (0, 1), r.stderr
    return r


def _ignored_set(repo: Path, rel_paths: list[str]) -> set[str]:
    for rel in rel_paths:
        f = repo / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    out = _check_ignore(repo, rel_paths).stdout.decode("utf-8", "replace")
    return {ln.strip().replace("\\", "/") for ln in out.splitlines() if ln.strip()}


def test_TOL_003_gitignore_keeps_artifacts_and_ignores_the_rest(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run([_git(), "init", "-q", str(repo)], check=True, capture_output=True, timeout=60)
    shutil.copy(REPO_ROOT / ".gitignore", repo / ".gitignore")
    ignored = _ignored_set(repo, NOT_IGNORED + IGNORED)
    wrongly_ignored = sorted(set(NOT_IGNORED) & ignored)
    not_ignored = sorted(set(IGNORED) - ignored)
    assert wrongly_ignored == [], f"committed artifacts would be ignored: {wrongly_ignored}"
    assert not_ignored == [], f"should be ignored: {not_ignored}"


def test_TOL_003_real_repo_artifacts_not_ignored():
    """The artifacts actually shipped in this checkout are not ignored by the real .gitignore."""
    shipped = [
        rel
        for rel in NOT_IGNORED
        if (REPO_ROOT / rel).is_file() and rel.startswith(("outputs/", "data/", "config/", "results/"))
    ]
    assert "outputs/medqa_student_quantized.onnx" in shipped
    assert "data/medqa_raw/val.jsonl" in shipped
    r = _check_ignore(REPO_ROOT, shipped)
    assert r.returncode == 1 and not r.stdout.strip(), r.stdout


def test_TOL_003_gitattributes_and_stray_files():
    assert not (REPO_ROOT / "package-lock.json").exists()
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    # .claude/settings.json is shared harness config: it must not be ignored by a broad pattern
    assert not re.search(r"^\.claude/?\s*$", text, re.M)
    attrs = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"^\*\.sh\s+.*\beol=lf\b", attrs, re.M), ".gitattributes must keep *.sh LF"
    r = subprocess.run(
        [_git(), "check-attr", "eol", "--", "harness/quality_gate.sh", "harness/hooks/run.sh"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("eol: lf") == 2, r.stdout
    for sh in ("harness/quality_gate.sh", "harness/hooks/run.sh"):
        assert b"\r\n" not in (REPO_ROOT / sh).read_bytes(), f"{sh} has CRLF line endings"


# ------------------------------------------------------------------------------------------------ TOL-004 (integration)
HEAVY_MODULES = (
    "torch",
    "transformers",
    "sentence_transformers",
    "llama_cpp",
    "streamlit",
    "datasets",
    "fastapi",
    "uvicorn",
    "peft",
    "bitsandbytes",
    "httpx",
    "pandas",
    "pyarrow",
)
LIGHT_EXCLUDED = {"harness_lm.training", "harness_lm.local_api.app"}


def _light_modules() -> list[str]:
    src = REPO_ROOT / "src"
    mods = ["harness_lm"]
    for info in pkgutil.walk_packages([str(src / "harness_lm")], prefix="harness_lm."):
        if info.name not in LIGHT_EXCLUDED:
            mods.append(info.name)
    return sorted(set(mods))


def test_TOL_004_every_module_is_listed():
    mods = _light_modules()
    for required in ("harness_lm.config", "harness_lm.errors", "harness_lm.offline", "harness_lm.contracts"):
        assert required in mods
    assert "harness_lm.local_api" in mods  # the package itself must import without fastapi
    assert not set(mods) & LIGHT_EXCLUDED


@pytest.mark.parametrize("module", _light_modules())
def test_TOL_004_module_imports_without_heavy_deps(module: str):
    code = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module!r})\n"
        f"print(json.dumps(sorted(m for m in {list(HEAVY_MODULES)!r} if m in sys.modules)))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180
    )
    assert r.returncode == 0, f"import {module} failed:\n{r.stderr[-2000:]}"
    loaded = json.loads(r.stdout.strip().splitlines()[-1])
    assert loaded == [], f"import {module} pulled in heavy modules {loaded}"


# ------------------------------------------------------------------------------------------------ TOL-005
def _run_dispatch(*args: str, root: Path | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("HARNESS_ROOT", None)
    if root is not None:
        env["HARNESS_ROOT"] = str(root)
    return subprocess.run(
        [sys.executable, str(DISPATCH), *args],
        cwd=root or REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )


def _load_dispatch(root: Path, monkeypatch: pytest.MonkeyPatch):
    """Import a fresh copy of dispatch.py whose ROOT is `root` (ROOT is read at import time)."""
    monkeypatch.setenv("HARNESS_ROOT", str(root))
    spec = importlib.util.spec_from_file_location(f"_dispatch_{uuid.uuid4().hex}", DISPATCH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert root == mod.ROOT
    return mod


def _feature(fid: str, area: str, passes: bool = False, test_cmd: str | None = None) -> dict:
    return {
        "id": fid,
        "area": area,
        "role": "SYSTEM",
        "description": f"description of {fid}",
        "test_cmd": test_cmd or f"python -m pytest tests/test_x.py -q -k {fid.replace('-', '_')}",
        "passes": passes,
    }


def _write_features(root: Path, feats: list | dict, meta: dict | None = None) -> None:
    doc = {"meta": meta or {"project": "tmp"}, "features": feats} if isinstance(feats, list) else feats
    (root / "harness").mkdir(parents=True, exist_ok=True)
    (root / "harness" / "features.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")


def _git_commit_all(root: Path) -> None:
    git = _git()
    base = [git, "-c", "user.name=harness-test", "-c", "user.email=harness@test.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run([git, "init", "-q", str(root)], check=True, capture_output=True, timeout=60)
    subprocess.run([*base, "add", "-A"], cwd=root, check=True, capture_output=True, timeout=60)
    subprocess.run([*base, "commit", "-q", "-m", "base"], cwd=root, check=True, capture_output=True, timeout=60)


def test_TOL_005_repo_features_file_is_valid():
    r = _run_dispatch("check-features")
    assert r.returncode == 0, r.stdout + r.stderr


def test_TOL_005_validate_features_against_git_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "proj"
    base = [_feature("TOL-001", "tooling"), _feature("CFG-001", "config"), _feature("TOL-004", "integration")]
    _write_features(root, base)
    _git_commit_all(root)
    d = _load_dispatch(root, monkeypatch)
    assert d.validate_features() == []  # a moved id (TOL-004) in area integration is accepted
    assert _run_dispatch("check-features", root=root).returncode == 0

    # reworded description -> rejected
    reworded = json.loads(json.dumps(base))
    reworded[0]["description"] = "something easier"
    _write_features(root, reworded)
    errs = d.validate_features()
    assert any("TOL-001" in e and "description" in e and "changed" in e for e in errs), errs
    r = _run_dispatch("check-features", root=root)
    assert r.returncode == 1 and "description" in r.stdout

    # edited test_cmd -> rejected
    edited = json.loads(json.dumps(base))
    edited[1]["test_cmd"] = "true"
    _write_features(root, edited)
    assert any("CFG-001" in e and "test_cmd" in e for e in d.validate_features())

    # added feature -> rejected
    _write_features(root, [*base, _feature("CFG-002", "config")])
    assert any("added/removed/reordered" in e for e in d.validate_features())

    # reordered -> rejected
    _write_features(root, list(reversed(base)))
    assert any("added/removed/reordered" in e for e in d.validate_features())

    # meta changed -> rejected
    _write_features(root, base, meta={"project": "other"})
    assert any(e.startswith("meta") for e in d.validate_features())

    # passes=true without a test that names the id -> rejected
    flipped = json.loads(json.dumps(base))
    flipped[0]["passes"] = True
    _write_features(root, flipped)
    errs = d.validate_features()
    assert any("TOL-001" in e and "passes=true" in e for e in errs), errs

    # ... and accepted once a test carries the id
    (root / "tests").mkdir()
    (root / "tests" / "test_x.py").write_text("def test_TOL_001_something():\n    pass\n", encoding="utf-8")
    assert d.validate_features() == []


def test_TOL_005_validate_features_schema_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "proj"
    d = _load_dispatch(root, monkeypatch)
    bad_role = _feature("TOL-001", "tooling")
    bad_role["role"] = "ROBOT"
    wrong_prefix = _feature("CFG-009", "tooling")
    missing_field = _feature("TOL-003", "tooling")
    del missing_field["test_cmd"]
    not_bool = _feature("TOL-004", "tooling")
    not_bool["passes"] = "yes"
    _write_features(
        root, [bad_role, _feature("TOL-002", "tooling"), _feature("TOL-002", "tooling"), wrong_prefix, missing_field]
    )
    errs = d.validate_features()
    joined = "\n".join(errs)
    assert "role must be one of" in joined
    assert "duplicate id" in joined
    assert "CFG-009" in joined and "id prefix must be TOL" in joined  # wrong prefix outside integration
    assert "fields must be exactly" in joined
    _write_features(root, [not_bool, _feature("bad", "nowhere")])
    joined = "\n".join(d.validate_features())
    assert "passes must be a boolean" in joined
    assert "id must match" in joined and "unknown area" in joined
    # integration accepts any KNOWN prefix, but not an unknown one
    _write_features(root, [_feature("OFL-003", "integration"), _feature("XYZ-001", "integration")])
    errs = d.validate_features()
    assert not any("OFL-003" in e for e in errs), errs
    assert any("XYZ-001" in e and "id prefix" in e for e in errs), errs
    (root / "harness" / "features.json").write_text("{not json", encoding="utf-8")
    assert "invalid JSON" in d.validate_features()[0]


def test_TOL_005_check_features_skips_old_schema_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "proj"
    old = {"features": [{"id": "F01", "name": "old antigravity feature", "status": "done"}]}
    _write_features(root, old)
    _git_commit_all(root)
    new = [_feature("TOL-001", "tooling"), _feature("CFG-001", "config")]
    _write_features(root, new)
    r = _run_dispatch("check-features", root=root)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "note:" in r.stdout and "not in the current schema" in r.stdout
    assert "features.json OK" in r.stdout


def test_TOL_005_area_kexpr(tmp_path: Path):
    root = tmp_path / "proj"
    feats = [
        _feature("TOL-001", "tooling"),
        _feature("TOL-002", "tooling", test_cmd="python harness/verify_local.py all"),  # not a pytest feature
        _feature("TOL-003", "tooling"),
        _feature("CFG-001", "config"),
        _feature("TOL-004", "integration"),  # a moved id belongs to integration, not tooling
    ]
    _write_features(root, feats)
    r = _run_dispatch("area-kexpr", "tooling", root=root)
    assert r.returncode == 0 and r.stdout.strip() == "TOL_001 or TOL_003", r.stdout
    assert _run_dispatch("area-kexpr", "integration", root=root).stdout.strip() == "TOL_004"
    assert _run_dispatch("area-kexpr", "config", root=root).stdout.strip() == "CFG_001"
    assert _run_dispatch("area-kexpr", "data", root=root).stdout.strip() == ""
    assert _run_dispatch("area-kexpr", "no-such-area", root=root).returncode == 1


def test_TOL_005_area_kexpr_matches_repo_features():
    feats = json.loads((REPO_ROOT / "harness" / "features.json").read_text(encoding="utf-8"))["features"]
    for area in ("tooling", "config", "offline", "integration"):
        want = [f["id"].replace("-", "_") for f in feats if f["area"] == area and "pytest" in f["test_cmd"]]
        r = _run_dispatch("area-kexpr", area)
        assert r.returncode == 0
        assert r.stdout.strip() == " or ".join(want)


def _crafted_files() -> dict[str, tuple[str, str | None]]:
    """rel path -> (content, expected rule substring or None for 'must be clean')."""
    secret = "hf_" + "Ab3" * 12  # built at runtime: this test file must not itself look like a secret
    html_flag = "unsafe_allow_html" + "=True"
    remote = "https" + "://example.com/x"
    return {
        # B1 heavy top-level import in the library; allowed in training.py and inside functions
        "src/harness_lm/heavy.py": ("from __future__ import annotations\nimport torch\n", "heavy dependency 'torch'"),
        "src/harness_lm/heavy2.py": ("from llama_cpp import Llama\n", "heavy dependency 'llama_cpp'"),
        "src/harness_lm/training.py": ("import torch\nimport transformers\n", None),
        "src/harness_lm/lazy.py": ("def f():\n    import torch\n    return torch\n", None),
        # B1: fastapi/uvicorn/starlette only in local_api/app.py (not its __init__ or bind)
        "src/harness_lm/local_api/app.py": (
            "from fastapi import FastAPI\nimport uvicorn\nfrom starlette.types import ASGIApp\n",
            None,
        ),
        "src/harness_lm/local_api/__init__.py": ("import fastapi\n", "heavy dependency 'fastapi'"),
        "src/harness_lm/local_api/bind.py": ("import uvicorn\n", "heavy dependency 'uvicorn'"),
        "src/harness_lm/api2.py": ("from fastapi import FastAPI\n", "heavy dependency 'fastapi'"),
        # B2 artifact path literals outside config.py (tests exempt)
        "scripts/paths.py": ('MODEL = "models/phi-2.Q4_K_M.gguf"\n', "hard-coded artifact path"),
        "src/harness_lm/paths2.py": ("P = './outputs/x.onnx'\n", "hard-coded artifact path"),
        "src/harness_lm/config.py": (f'ROOT = "outputs/harness_lm"\nURL = "{remote}"\n', None),
        "tests/test_paths.py": ('P = "data/medqa_raw/val.jsonl"\n', None),
        # B3 print in the library (cli.py exempt)
        "src/harness_lm/printer.py": ("def f():\n    print('hi')\n", "print() in a library module"),
        "src/harness_lm/cli.py": ("def main():\n    print('ok')\n", None),
        # B4 answer-bearing passages outside data.py
        "scripts/leak.py": ("TEXT = 'Correct Answer: B'\n", "Correct Answer"),
        "src/harness_lm/data.py": ("TEXT = 'Correct answer: B'\n", None),
        # B5 unsafe HTML outside ui.py
        "app.py": (f"st.markdown(x, {html_flag})\n", "unsafe_allow_html=True outside"),
        "src/harness_lm/ui.py": (f"st.markdown(x, {html_flag})\n", None),
        # B6 embedded secrets (harness/ and docs/ are skipped)
        "scripts/secret.py": (f"TOKEN = '{secret}'\n", "embedded secret"),
        "harness/notes.py": (f"TOKEN = '{secret}'\n", None),
        # B7 network clients / remote URLs in runtime code (loopback URLs are fine; scripts may download)
        "src/harness_lm/net.py": ("import requests\n", "network client import"),
        "src/harness_lm/net2.py": ("from urllib import request\n", "network client import"),
        "src/harness_lm/url.py": (f'HOME = "{remote}"\n', "non-loopback URL"),
        "src/harness_lm/loopback.py": ('URL = "http://127.0.0.1:8000/health"\nU2 = "http://localhost:8501/"\n', None),
        "scripts/fetch.py": (f'URL = "{remote}"\n', None),
        # B8 Hugging Face loads in runtime code must be local-only
        "src/harness_lm/hfload.py": (
            "def f(AutoModel):\n    return AutoModel.from_pretrained(\n        'x',\n    )\n",
            "local_files_only=True",
        ),
        "src/harness_lm/hfok.py": (
            "def f(AutoModel, CrossEncoder):\n"
            "    a = AutoModel.from_pretrained('x', local_files_only=True)\n"
            "    return CrossEncoder('y', local_files_only=True)\n",
            None,
        ),
    }


def test_TOL_005_scan_file_flags_each_boundary_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "proj"
    files = _crafted_files()
    for rel, (content, _) in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    d = _load_dispatch(root, monkeypatch)
    for rel, (_, expected) in files.items():
        problems = d.scan_file(root / rel)
        if expected is None:
            assert problems == [], f"{rel} should be clean, got {problems}"
        else:
            assert any(expected in msg and rel in msg for msg in problems), (
                f"{rel}: expected {expected!r} in {problems}"
            )

    # whole-tree scan via the CLI reports every violation and exits 1 (harness/ is not a scan root)
    r = _run_dispatch("check-boundaries", root=root)
    assert r.returncode == 1
    for rel, (_, expected) in files.items():
        if expected is not None:
            assert rel in r.stdout, f"{rel} missing from check-boundaries output:\n{r.stdout}"
    assert "harness/notes.py" not in r.stdout and "tests/test_paths.py" not in r.stdout


def test_TOL_005_check_boundaries_per_area(tmp_path: Path):
    root = tmp_path / "proj"
    lib = root / "src" / "harness_lm"
    lib.mkdir(parents=True)
    (lib / "data.py").write_text("def f():\n    print('planted in the data area')\n", encoding="utf-8")
    (lib / "offline.py").write_text("import logging\n\nlogger = logging.getLogger(__name__)\n", encoding="utf-8")
    (lib / "errors.py").write_text("import torch\n", encoding="utf-8")  # owned by area config
    r = _run_dispatch("check-boundaries", "offline", root=root)
    assert r.returncode == 0 and "boundaries OK" in r.stdout, r.stdout
    r = _run_dispatch("check-boundaries", "config", root=root)
    assert r.returncode == 1 and "src/harness_lm/errors.py" in r.stdout and "data.py" not in r.stdout
    r = _run_dispatch("check-boundaries", "data", root=root)
    assert r.returncode == 1 and "src/harness_lm/data.py" in r.stdout and "errors.py" not in r.stdout
    r = _run_dispatch("check-boundaries", root=root)  # whole repo: both
    assert r.returncode == 1 and "data.py" in r.stdout and "errors.py" in r.stdout
    assert _run_dispatch("check-boundaries", "no-such-area", root=root).returncode == 2


def test_TOL_005_clean_tree_passes_boundaries(tmp_path: Path):
    root = tmp_path / "proj"
    (root / "src" / "harness_lm").mkdir(parents=True)
    (root / "src" / "harness_lm" / "ok.py").write_text(
        "import logging\n\nlogger = logging.getLogger(__name__)\n", encoding="utf-8"
    )
    r = _run_dispatch("check-boundaries", root=root)
    assert r.returncode == 0, r.stdout
    assert "boundaries OK" in r.stdout


def test_TOL_005_phase0_areas_pass_their_boundary_scan():
    for area in ("tooling", "config", "offline"):
        r = _run_dispatch("check-boundaries", area)
        assert r.returncode == 0, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ TOL-007 (integration)
REMOVED = [
    "src/harness_lm/api.py",
    "src/harness_lm/orchestrator.py",
    "src/harness_lm/dashboard_client.py",
    "src/harness_lm/hybrid_retriever/encoder.py",
    "src/harness_lm/hybrid_retriever/reranker.py",
    "src/harness_lm/hybrid_retriever/corpus.py",
    "src/harness_lm/offline_asset_manager/config.py",
    "harness/verify_offline.py",
    "scripts/run_offline.sh",
    "scripts/run_offline.ps1",
    "tests/test_dashboard.py",
    "context/01-repo-audit.md",
    "context/02-edge-architecture.md",
    "context/03-module-contracts.md",
    "context/04-model-manifest.md",
]
# references are allowed only in these places (they document the removal)
REFERENCE_OK = (
    "CLAUDE.md",
    "context/",
    "tests/test_tooling.py",
    "harness/features.json",
    "harness/progress.md",
    "harness/doc_claims.json",
    "results/historical/",
)


def _reference_patterns() -> list[tuple[str, re.Pattern]]:
    pats = []
    for rel in REMOVED:
        p = Path(rel)
        if rel.startswith("src/harness_lm/"):
            mod = ".".join(Path(rel[len("src/") :]).with_suffix("").parts)
            pats.append((rel, re.compile(rf"\b{re.escape(mod)}\b|\b{re.escape(rel)}\b")))
            if p.parent.name in ("hybrid_retriever", "offline_asset_manager"):
                pats.append((rel, re.compile(rf"\b{p.parent.name}/{p.name}\b")))
        else:
            pats.append((rel, re.compile(rf"(?<![\w-]){re.escape(p.name)}(?![\w-])")))
    return pats


def test_TOL_007_removed_files_do_not_exist():
    present = [rel for rel in REMOVED if (REPO_ROOT / rel).exists()]
    assert present == [], f"files the merge removes still exist: {present}"


def test_TOL_007_no_references_to_removed_files():
    r = subprocess.run(
        [_git(), "ls-files", "-co", "--exclude-standard"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    candidates = [ln for ln in r.stdout.splitlines() if ln and not ln.startswith(REFERENCE_OK)]
    exts = {".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml", ".sh", ".ps1", ".cfg", ".ini"}
    pats = _reference_patterns()
    offenders = []
    for rel in candidates:
        path = REPO_ROOT / rel
        if path.suffix not in exts or not path.is_file() or rel.startswith("docs/archive/"):
            continue
        if rel in REMOVED:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for removed, pat in pats:
            if pat.search(text):
                offenders.append(f"{rel} -> {removed}")
    assert offenders == [], f"references to removed files: {offenders}"


# ------------------------------------------------------------------------------------------------ TOL-009
DELETED_CONTEXT = ("01-repo-audit", "02-edge-architecture", "03-module-contracts", "04-model-manifest")


def _agent_pointer_files() -> list[Path]:
    files = [REPO_ROOT / "GEMINI.md"]
    agents = REPO_ROOT / ".agents"
    if agents.is_dir():
        files += sorted(p for p in agents.rglob("*") if p.is_file())
    return files


def test_TOL_009_pointer_files_point_to_the_one_harness():
    gemini = (REPO_ROOT / "GEMINI.md").read_text(encoding="utf-8")
    assert "CLAUDE.md" in gemini
    for ctx in ("01-architecture", "02-api-contracts", "03-data-models", "04-domain-rules"):
        assert f"context/{ctx}.md" in gemini, ctx
    for path in _agent_pointer_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".md":
            assert "CLAUDE.md" in text or "context/" in text, f"{rel} does not point to the harness"
        assert not re.search(r"lexical_weight\D{0,20}0\.35|0\.35\s*lexical", text), f"{rel}: stale lexical_weight 0.35"
        assert "unittest" not in text.lower(), f"{rel}: unittest-only rule (the harness uses pytest)"
        for deleted in DELETED_CONTEXT:
            assert deleted not in text, f"{rel}: references deleted context file {deleted}"
        assert "verify_offline.py" not in text and "run_offline" not in text, rel


def test_TOL_009_agent_hooks_run_the_shared_dispatcher():
    hooks = REPO_ROOT / ".agents" / "hooks.json"
    if hooks.exists():
        doc = json.loads(hooks.read_text(encoding="utf-8"))
        commands = re.findall(r'"command"\s*:\s*"([^"]+)"', json.dumps(doc))
        assert commands, "no hook commands in .agents/hooks.json"
        assert all(c == "sh harness/hooks/run.sh post-edit" for c in commands), commands
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    commands = [h["command"] for entries in settings["hooks"].values() for e in entries for h in e["hooks"]]
    assert commands
    assert all("harness/hooks/run.sh" in c for c in commands), commands
    events = set(settings["hooks"])
    assert {"SessionStart", "PostToolUse", "Stop"} <= events
    assert (REPO_ROOT / "harness" / "hooks" / "run.sh").is_file()
