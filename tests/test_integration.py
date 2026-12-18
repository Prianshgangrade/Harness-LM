"""Integration tests: repo-wide harness checks & single implementations (INT-001, INT-002)."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

from conftest import REPO_ROOT


def _runtime_sources() -> list[Path]:
    return [*sorted((REPO_ROOT / "src" / "harness_lm").rglob("*.py")), REPO_ROOT / "app.py"]


# ================================================================================================ INT-001
def test_INT_001_repo_checks_and_every_area_has_existing_named_test() -> None:
    for check in ("check-features", "check-boundaries"):
        proc = subprocess.run(
            [sys.executable, "harness/hooks/dispatch.py", check],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{check} failed:\n{proc.stdout}\n{proc.stderr}"

    data = json.loads((REPO_ROOT / "harness" / "features.json").read_text(encoding="utf-8"))
    by_area: dict[str, list[dict]] = {}
    for feat in data["features"]:
        by_area.setdefault(feat["area"], []).append(feat)

    # Map each test file -> set of test function names in it
    test_names_cache: dict[Path, list[str]] = {}

    def _names_in(path: Path) -> list[str]:
        if path not in test_names_cache:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            test_names_cache[path] = [
                n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
            ]
        return test_names_cache[path]

    all_test_files = sorted((REPO_ROOT / "tests").glob("test_*.py"))
    for area, feats in by_area.items():
        pytest_feats = [f for f in feats if "pytest" in f.get("test_cmd", "")]
        assert pytest_feats, f"area {area!r} has no pytest features"
        matched = False
        for f in pytest_feats:
            cmd = f["test_cmd"]
            m_file = re.search(r"(tests/test_[\w]+\.py)", cmd)
            m_k = re.search(r"-k\s+([A-Za-z0-9_]+)", cmd)
            files = [REPO_ROOT / m_file.group(1)] if m_file else all_test_files
            token = m_k.group(1) if m_k else f["id"].replace("-", "_")
            for tf in files:
                if tf.is_file() and any(token in name for name in _names_in(tf)):
                    matched = True
                    break
            if matched:
                break
        assert matched, f"area {area!r} has no existing test function matching its pytest features"


# ================================================================================================ INT-002
def test_INT_002_single_implementations_source_scan() -> None:
    llama_importers: list[str] = []
    session_callers: list[str] = []
    template_literal_files: list[str] = []
    budget_callers: list[str] = []
    confidence_callers: list[str] = []
    option_parser_callers: list[str] = []

    for path in _runtime_sources():
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=rel)

        for lit in ("Instruct:", "<|im_start|>", "<|assistant|>"):
            if lit in text and rel not in template_literal_files:
                template_literal_files.append(f"{rel}:{lit}")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "llama_cpp" or alias.name.startswith("llama_cpp."):
                        llama_importers.append(rel)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "llama_cpp" or node.module.startswith("llama_cpp."):
                    llama_importers.append(rel)
            elif isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name == "InferenceSession":
                    session_callers.append(rel)
                elif name == "fit_passages_to_budget":
                    budget_callers.append(rel)
                elif name == "assess_retrieval_confidence":
                    confidence_callers.append(rel)
                elif name == "parse_option_letter":
                    option_parser_callers.append(rel)

    assert all(p.startswith("src/harness_lm/edge_llm_engine/") for p in llama_importers), llama_importers
    assert set(session_callers) == {"src/harness_lm/onnx_utils.py"}, session_callers
    assert all(item.startswith("src/harness_lm/prompts.py:") for item in template_literal_files), template_literal_files
    assert set(budget_callers) <= {"src/harness_lm/pipeline.py", "src/harness_lm/sft.py"}, budget_callers
    assert set(confidence_callers) == {"src/harness_lm/pipeline.py"}, confidence_callers
    assert set(option_parser_callers) <= {"src/harness_lm/pipeline.py", "src/harness_lm/evaluation.py"}, (
        option_parser_callers
    )
