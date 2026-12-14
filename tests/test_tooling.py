"""Repository tooling tests: packaging metadata, requirements files, .gitignore, import hygiene, harness self-test."""

from __future__ import annotations

import importlib.util
import json
import os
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
HEAVY_MODULES = ("torch", "transformers", "sentence_transformers", "llama_cpp", "streamlit", "datasets")
# Built at runtime so this file does not itself contain the forbidden shim name.
FLOAT8_SHIM = "float8_" + "e8m0fnu"


def _pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _git() -> str:
    git = shutil.which("git")
    assert git, "git must be installed for the tooling tests"
    return git


# ------------------------------------------------------------------------------------------------ TOL-001
def test_TOL_001_project_metadata():
    proj = _pyproject()
    assert proj["build-system"]["build-backend"] == "setuptools.build_meta"
    setuptools_req = [Requirement(r) for r in proj["build-system"]["requires"] if r.startswith("setuptools")]
    assert (
        setuptools_req and setuptools_req[0].specifier.contains("64") and not setuptools_req[0].specifier.contains("63")
    )

    project = proj["project"]
    assert project["name"] == "harness-lm"
    spec = Requirement("python" + project["requires-python"]).specifier
    for ok in ("3.10", "3.11", "3.12"):
        assert spec.contains(ok), ok
    for bad in ("3.9", "3.13", "3.14"):
        assert not spec.contains(bad), bad

    core = {canonicalize_name(Requirement(r).name) for r in project["dependencies"]}
    assert core == {"numpy", "faiss-cpu", "onnxruntime", "tokenizers"}

    extras = project["optional-dependencies"]
    assert {"rerank", "llm", "app", "train", "dev"} <= set(extras)

    def names(extra: str) -> set[str]:
        return {canonicalize_name(Requirement(r).name) for r in extras[extra]}

    assert {"sentence-transformers", "torch"} <= names("rerank")
    assert "llama-cpp-python" in names("llm")
    assert "streamlit" in names("app")
    assert {"torch", "transformers", "datasets", "ir-datasets", "onnx"} <= names("train")
    assert {"pytest", "ruff"} <= names("dev")
    # heavy deps never leak into the core runtime
    assert not core & {"torch", "transformers", "sentence-transformers", "llama-cpp-python", "streamlit"}

    assert project["scripts"]["harness-lm"] == "harness_lm.cli:main"
    assert proj["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]


def test_TOL_001_pytest_and_ruff_config():
    tool = _pyproject()["tool"]
    ini = tool["pytest"]["ini_options"]
    assert ini["testpaths"] == ["tests"]
    assert ini["pythonpath"] == ["src"]
    assert "--strict-markers" in ini["addopts"].split()
    declared = {m.split(":")[0].strip() for m in ini["markers"]}
    assert declared == {"network", "model", "gpu"}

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
    options, reqs = _parse_requirements(REPO_ROOT / "requirements.txt")
    assert "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu" in options
    assert not any(o.startswith("-e") for o in options), "requirements.txt must not install the package (-e .)"
    have = _by_name(reqs)
    assert len(have) == len(reqs), "duplicate requirement lines"

    project = _pyproject()["project"]
    wanted: list[str] = list(project["dependencies"])
    for extra in ("rerank", "llm", "app", "train"):
        wanted += project["optional-dependencies"][extra]
    for line in wanted:
        req = Requirement(line)
        name = canonicalize_name(req.name)
        assert name in have, f"{name} from pyproject missing in requirements.txt"
        assert str(have[name].specifier) == str(req.specifier), f"{name}: {have[name].specifier} != {req.specifier}"
    # no CUDA-only or broken pins in the CPU file
    for name, req in have.items():
        assert "nvrtc" not in name and name != "onnxruntime-gpu"
        assert "+" not in str(req.specifier), f"{name} pins a local (+cu) version"


def test_TOL_002_requirements_gpu_txt():
    path = REPO_ROOT / "requirements-gpu.txt"
    options, reqs = _parse_requirements(path)
    assert any(o.startswith("--extra-index-url https://download.pytorch.org/whl/cu") for o in options)
    assert "-r requirements.txt" in options
    have = _by_name(reqs)
    assert (
        "torch" in have and have["torch"].specifier.contains("2.6.0") and not have["torch"].specifier.contains("2.5.1")
    )
    assert "+" not in str(have["torch"].specifier)
    # the CUDA torch line comes before the CPU runtime include
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    assert lines.index("torch>=2.6") < lines.index("-r requirements.txt")
    text = path.read_text(encoding="utf-8").lower()
    for forbidden in ("nvidia-cuda-nvrtc", "onnxruntime-gpu"):
        assert not any(forbidden in canonicalize_name(r.name) for r in reqs), forbidden
    assert "cu126" in text and "cu128" in text and "blackwell" in text  # comments explain how to pick the CUDA index


def test_TOL_002_requirement_floors_are_satisfiable():
    """Every range is satisfied by the versions installed together in the dev venv (a co-installable set).

    Packages of the training extra that the CPU dev venv does not carry (e.g. ir_datasets, only used by
    scripts/distill.py on the GPU machine) cannot be checked offline; the core/runtime ones must be installed.
    """
    must_be_installed = {"numpy", "faiss-cpu", "onnxruntime", "tokenizers", "torch", "transformers"}
    must_be_installed |= {"sentence-transformers", "llama-cpp-python", "streamlit"}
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
    "data/medqa_raw/val.jsonl",
    "results/medqa_rag_eval.json",
    "results/retriever_eval.json",
    "results/latency.json",
    "results/historical/README.md",
    "results/historical/medqa_top10_eval.json",
    "results/historical/run/predictions.jsonl",
    ".claude/settings.json",
    ".streamlit/config.toml",
    "src/harness_lm/config.py",
    "scripts/check_gpu.py",
    "tests/conftest.py",
    "requirements.txt",
    "requirements-gpu.txt",
    "pyproject.toml",
]
IGNORED = [
    "src/harness_lm.egg-info/PKG-INFO",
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
    "models/phi-2.Q4_K_M.gguf",
    "models/cross-encoder-ms-marco-MiniLM-L-6-v2/config.json",
    "models/medqa_retriever_checkpoints/best/model.safetensors",
    "outputs/harness_lm/faiss_index_demo-hnsw/index.faiss",
    "outputs/harness_lm/faiss_index_demo-hnsw/metadata.json",
    "outputs/harness_lm/student_hf/model.safetensors",
    "outputs/harness_lm/student_onnx/student_encoder.onnx",
    "outputs/medqa_student.onnx",
    "outputs/medqa_student_hf/model.safetensors",
    "outputs/harness_lm_synthetic/student_onnx/student_encoder_quantized.onnx",
    "outputs/medqa_synthetic/medqa_training_metrics.json",
    "outputs/scratch.txt",
    "data/medqa_raw/train.jsonl",
    "data/medqa_raw/test.jsonl",
    "data/medqa_retriever_train.jsonl",
    "data/medqa_retriever_val.jsonl",
    "data/medqa_teacher_margins.pt",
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
    shipped = [rel for rel in NOT_IGNORED if (REPO_ROOT / rel).is_file() and rel.startswith(("outputs/", "data/"))]
    assert "outputs/medqa_student_quantized.onnx" in shipped
    r = _check_ignore(REPO_ROOT, shipped)
    assert r.returncode == 1 and not r.stdout.strip(), r.stdout


def test_TOL_003_stray_files_removed():
    assert not (REPO_ROOT / "package-lock.json").exists()
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    # .claude/settings.json is shared harness config: it must not be ignored by a broad pattern
    assert not re.search(r"^\.claude/?\s*$", text, re.M)


# ------------------------------------------------------------------------------------------------ TOL-004
LIGHT_MODULES = [
    "harness_lm",
    "harness_lm.config",
    "harness_lm.data",
    "harness_lm.vector_store",
    "harness_lm.onnx_utils",
    "harness_lm.prompts",
    "harness_lm.generation",
    "harness_lm.rerank",
    "harness_lm.pipeline",
    "harness_lm.evaluation",
    "harness_lm.ui",
    "harness_lm.cli",
]


@pytest.mark.parametrize("module", LIGHT_MODULES)
def test_TOL_004_module_imports_without_heavy_deps(module: str):
    code = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module!r})\n"
        f"print(json.dumps(sorted(m for m in {list(HEAVY_MODULES)!r} if m in sys.modules)))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, f"import {module} failed:\n{r.stderr[-2000:]}"
    loaded = json.loads(r.stdout.strip().splitlines()[-1])
    assert loaded == [], f"import {module} pulled in heavy modules {loaded}"


# ------------------------------------------------------------------------------------------------ TOL-005
def _run_dispatch(cmd: str, root: Path | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("HARNESS_ROOT", None)
    if root is not None:
        env["HARNESS_ROOT"] = str(root)
    return subprocess.run(
        [sys.executable, str(DISPATCH), cmd],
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


def test_TOL_005_repo_passes_harness_checks():
    r = _run_dispatch("check-features")
    assert r.returncode == 0, r.stdout + r.stderr
    r = _run_dispatch("check-boundaries")
    assert r.returncode == 0, r.stdout + r.stderr


def _feature(fid: str, area: str, passes: bool = False) -> dict:
    return {
        "id": fid,
        "area": area,
        "role": "SYSTEM",
        "description": f"description of {fid}",
        "test_cmd": f"python -m pytest tests/test_x.py -q -k {fid.replace('-', '_')}",
        "passes": passes,
    }


def _write_features(root: Path, feats: list[dict], meta: dict | None = None) -> None:
    doc = {"meta": meta or {"project": "tmp"}, "features": feats}
    (root / "harness").mkdir(parents=True, exist_ok=True)
    (root / "harness" / "features.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")


def _git_commit_all(root: Path) -> None:
    git = _git()
    base = [git, "-c", "user.name=harness-test", "-c", "user.email=harness@test.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run([git, "init", "-q", str(root)], check=True, capture_output=True, timeout=60)
    subprocess.run([*base, "add", "-A"], cwd=root, check=True, capture_output=True, timeout=60)
    subprocess.run([*base, "commit", "-q", "-m", "base"], cwd=root, check=True, capture_output=True, timeout=60)


def test_TOL_005_validate_features_against_git_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "proj"
    base = [_feature("TOL-001", "tooling"), _feature("CFG-001", "config")]
    _write_features(root, base)
    _git_commit_all(root)
    d = _load_dispatch(root, monkeypatch)
    assert d.validate_features() == []
    assert _run_dispatch("check-features", root).returncode == 0

    # reworded description -> rejected
    reworded = json.loads(json.dumps(base))
    reworded[0]["description"] = "something easier"
    _write_features(root, reworded)
    errs = d.validate_features()
    assert any("TOL-001" in e and "description" in e and "changed" in e for e in errs), errs
    r = _run_dispatch("check-features", root)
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
    assert "id prefix must be TOL" in joined
    assert "fields must be exactly" in joined
    _write_features(root, [not_bool, _feature("bad", "nowhere")])
    joined = "\n".join(d.validate_features())
    assert "passes must be a boolean" in joined
    assert "id must match" in joined and "unknown area" in joined
    (root / "harness" / "features.json").write_text("{not json", encoding="utf-8")
    assert "invalid JSON" in d.validate_features()[0]


def _crafted_files() -> dict[str, tuple[str, str | None]]:
    """rel path -> (content, expected rule substring or None for 'must be clean')."""
    secret = "hf_" + "Ab3" * 12  # built at runtime: this test file must not itself look like a secret
    html_flag = "unsafe_allow_html" + "=True"
    return {
        # B1 heavy top-level import in the library; allowed in training.py and inside functions
        "src/harness_lm/heavy.py": ("from __future__ import annotations\nimport torch\n", "heavy dependency 'torch'"),
        "src/harness_lm/heavy2.py": ("from llama_cpp import Llama\n", "heavy dependency 'llama_cpp'"),
        "src/harness_lm/training.py": ("import torch\nimport transformers\n", None),
        "src/harness_lm/lazy.py": ("def f():\n    import torch\n    return torch\n", None),
        # B2 artifact path literals outside config.py (tests exempt)
        "scripts/paths.py": ('MODEL = "models/phi-2.Q4_K_M.gguf"\n', "hard-coded artifact path"),
        "src/harness_lm/paths2.py": ("P = './outputs/x.onnx'\n", "hard-coded artifact path"),
        "src/harness_lm/config.py": ('ROOT = "outputs/harness_lm"\n', None),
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
    r = _run_dispatch("check-boundaries", root)
    assert r.returncode == 1
    for rel, (_, expected) in files.items():
        if expected is not None:
            assert rel in r.stdout, f"{rel} missing from check-boundaries output:\n{r.stdout}"
    assert "harness/notes.py" not in r.stdout and "tests/test_paths.py" not in r.stdout


def test_TOL_005_clean_tree_passes_boundaries(tmp_path: Path):
    root = tmp_path / "proj"
    (root / "src" / "harness_lm").mkdir(parents=True)
    (root / "src" / "harness_lm" / "ok.py").write_text(
        "import logging\n\nlogger = logging.getLogger(__name__)\n", encoding="utf-8"
    )
    r = _run_dispatch("check-boundaries", root)
    assert r.returncode == 0, r.stdout
    assert "boundaries OK" in r.stdout
