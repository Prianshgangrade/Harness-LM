"""Documentation checks (features DOC-001..DOC-004).

DOC-001  every command in README.md / docs/COMMANDS.md refers to an existing script/module and uses only flags that
         its argparse parser accepts (checked against the real `--help` output, cached per command).
DOC-002  every decimal number / percentage in README.md's Results section is present in a results JSON file the
         section cites; README.md repeats no contradicted claim from harness/doc_claims.json.
DOC-003  results/historical/README.md explains the pre-fix numbers and names every historical JSON file; the old
         results/medqa_top10_eval.json is no longer at the top level of results/.
DOC-004  docs/*.md (docs/archive excluded) repeat no contradicted claim and carry the "pending regeneration" note.

Lines containing the word "historical" are exempt from the doc_claims patterns (harness/doc_claims.json).
"""

from __future__ import annotations

import functools
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
COMMANDS = REPO / "docs" / "COMMANDS.md"
HISTORICAL_DIR = REPO / "results" / "historical"
HISTORICAL_README = HISTORICAL_DIR / "README.md"
CLAIMS_FILE = REPO / "harness" / "doc_claims.json"
CLI_SUBCOMMANDS = ("ask", "index", "eval-medqa", "info", "serve")


# ------------------------------------------------------------------------------------------------ helpers
def _claims() -> tuple[list[re.Pattern[str]], str]:
    data = json.loads(CLAIMS_FILE.read_text(encoding="utf-8"))
    return [re.compile(c["pattern"]) for c in data["claims"]], data.get("exempt_line_word", "historical")


def _claim_violations(path: Path) -> list[str]:
    patterns, exempt = _claims()
    hits = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if exempt in line:
            continue
        for pat in patterns:
            if pat.search(line):
                hits.append(f"{path.relative_to(REPO)}:{lineno}: /{pat.pattern}/ in {line.strip()[:120]!r}")
    return hits


def _code_block_lines(text: str) -> list[str]:
    """Logical lines inside fenced code blocks (backslash continuations joined)."""
    lines: list[str] = []
    for block in re.findall(r"^```[^\n]*\n(.*?)^```", text, flags=re.M | re.S):
        pending = ""
        for raw in block.splitlines():
            if raw.rstrip().endswith("\\"):
                pending += raw.rstrip()[:-1] + " "
                continue
            lines.append((pending + raw).strip())
            pending = ""
        if pending:
            lines.append(pending.strip())
    return [line for line in lines if line]


@functools.cache
def _help_text(target: tuple[str, ...]) -> str:
    """`--help` output for ("script", path) or ("cli", subcommand-or-empty)."""
    kind, value = target
    if kind == "script":
        cmd = [sys.executable, str(REPO / value), "--help"]
    else:
        cmd = [sys.executable, "-m", "harness_lm.cli", *([value] if value else []), "--help"]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", env=env, timeout=300)
    assert proc.returncode == 0, f"{' '.join(cmd)} exited {proc.returncode}: {proc.stderr[-2000:]}"
    return proc.stdout


def _flag_in_help(flag: str, help_text: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text) is not None


def _cli_target(args: list[str]) -> tuple[str, str]:
    """Help target for `harness-lm ARGS`: the named subcommand, `ask` for a bare question, else top level."""
    for tok in args:
        if tok in CLI_SUBCOMMANDS:
            return ("cli", tok)
    positionals = [t for t in args if not t.startswith("-") and not t.startswith("[") and not t.startswith("{")]
    return ("cli", "ask") if positionals else ("cli", "")


def _parse_command(line: str) -> tuple[str | None, tuple[str, str] | None, list[str]]:
    """Return (path that must exist, help target or None, flags) for a documented command line.

    Lines that do not invoke a project entry point (pip, pytest, ruff, git, venv, cd, ...) return (None, None, []).
    """
    try:
        tokens = shlex.split(line, comments=True)
    except ValueError:
        tokens = line.split()
    if not tokens:
        return None, None, []
    flags = [t.split("=", 1)[0] for t in tokens if t.startswith("--")]
    head = tokens[0]
    if head == "harness-lm":
        return None, _cli_target(tokens[1:]), flags
    if head in ("streamlit",) and len(tokens) >= 3 and tokens[1] == "run":
        return tokens[2], None, []
    if head == "bash" and len(tokens) >= 2 and tokens[1].endswith(".sh"):
        return tokens[1], None, []
    if head not in ("python", "python3", "py"):
        return None, None, []
    rest = tokens[1:]
    while rest and re.fullmatch(r"-\d+(\.\d+)?", rest[0]):  # py -3.12
        rest = rest[1:]
    if not rest:
        return None, None, []
    if rest[0] == "-m":
        if len(rest) >= 2 and rest[1] == "harness_lm.cli":
            return None, _cli_target(rest[2:]), flags
        return None, None, []  # pytest, ruff, venv, pip ...
    script = rest[0]
    if not script.endswith(".py"):
        return None, None, []
    if script.startswith("scripts/"):
        return script, ("script", script), flags
    if script == "rag_pipeline.py":
        args = rest[1:]
        if args and args[0] in CLI_SUBCOMMANDS:
            return script, ("cli", args[0]), flags
        return script, ("script", script), flags
    return script, None, []  # other repo scripts (harness/*.py): existence only


def _documented_commands() -> list[tuple[str, str]]:
    found = []
    for doc in (README, COMMANDS):
        for line in _code_block_lines(doc.read_text(encoding="utf-8")):
            path, target, _ = _parse_command(line)
            if path or target:
                found.append((doc.name, line))
    return found


def _heading_target(heading: str) -> tuple[str, str] | None:
    m = re.search(r"`(scripts/[\w]+\.py)`", heading)
    if m:
        return ("script", m.group(1))
    if "`rag_pipeline.py`" in heading:
        return ("script", "rag_pipeline.py")
    m = re.search(r"`harness-lm(?: ([\w-]+))?", heading)
    if m:
        sub = m.group(1) or ""
        return ("cli", sub if sub in CLI_SUBCOMMANDS else "")
    return None


def _commands_table_flags() -> list[tuple[str, tuple[str, str], str]]:
    """(heading, help target, flag) for every flag in the first column of a table under a command heading."""
    out = []
    target = None
    heading = ""
    for line in COMMANDS.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            heading = line
            target = _heading_target(line) if line.startswith("### ") else None
            continue
        if target and line.startswith("|"):
            cells = line.split("|")
            if len(cells) > 2:
                for flag in re.findall(r"(?<![\w-])--[a-z0-9][a-z0-9-]*", cells[1]):
                    out.append((heading, target, flag))
    return out


# ------------------------------------------------------------------------------------------------ DOC-001
def test_DOC_001_commands_found_in_docs():
    cmds = _documented_commands()
    assert sum(1 for doc, _ in cmds if doc == "README.md") >= 5
    assert sum(1 for doc, _ in cmds if doc == "COMMANDS.md") >= 20
    # every entry point is documented in COMMANDS.md
    text = COMMANDS.read_text(encoding="utf-8")
    for script in sorted((REPO / "scripts").glob("*.py")):
        assert f"scripts/{script.name}" in text, f"docs/COMMANDS.md does not document scripts/{script.name}"
    for sub in CLI_SUBCOMMANDS:
        assert f"harness-lm {sub}" in text


@pytest.mark.parametrize("doc,line", _documented_commands())
def test_DOC_001_command_exists_and_flags_accepted(doc, line):
    path, target, flags = _parse_command(line)
    if path:
        assert (REPO / path).is_file(), f"{doc}: {line!r} refers to missing {path}"
    if target:
        help_text = _help_text(target)
        unknown = [f for f in flags if not _flag_in_help(f, help_text)]
        assert not unknown, f"{doc}: {line!r} uses flags not in {target} --help: {unknown}"


def test_DOC_001_commands_md_table_flags_accepted():
    rows = _commands_table_flags()
    assert len(rows) >= 60, "expected flag tables under the command headings of docs/COMMANDS.md"
    bad = [f"{h} -> {flag}" for h, target, flag in rows if not _flag_in_help(flag, _help_text(target))]
    assert not bad, f"flags documented in docs/COMMANDS.md but not accepted by argparse: {bad}"


# ------------------------------------------------------------------------------------------------ DOC-002
def _results_section(text: str) -> str:
    m = re.search(r"^## Results[^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    assert m, "README.md has no '## Results' section"
    return m.group(1)


def _numeric_leaves(obj) -> list[float]:
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [v for x in obj.values() for v in _numeric_leaves(x)]
    if isinstance(obj, (list, tuple)):
        return [v for x in obj for v in _numeric_leaves(x)]
    return []


# A number is a metric unless it is a confidence level ("95 % CI") or a significance threshold ("p < 0.05");
# p-values written as "p = 0.012" are metrics and must be in the JSON.
_NUMBER = re.compile(r"(?<![\w.@/\-])(\d+(?:\.\d+)?)(\s?%)?(?!\w)(?!\.\d)")
_NOT_METRIC_AFTER = re.compile(r"\s*(CI|confidence|interval)\b", re.I)
_NOT_METRIC_BEFORE = re.compile(r"(\bp\s*[<>≤≥]\s*|\bWilson\s*)$", re.I)


def _metric_numbers(section: str) -> list[tuple[str, float, int, bool]]:
    out = []
    for m in _NUMBER.finditer(section):
        num, pct = m.group(1), bool(m.group(2))
        if "." not in num and not pct:
            continue
        if pct and _NOT_METRIC_AFTER.match(section, m.end()):
            continue
        if _NOT_METRIC_BEFORE.search(section[max(0, m.start() - 12) : m.start()]):
            continue
        decimals = len(num.split(".", 1)[1]) if "." in num else 0
        out.append((m.group(0).strip(), float(num), decimals, pct))
    return out


def _matches(value: float, decimals: int, pct: bool, candidates: list[float]) -> bool:
    tol = 0.5 * 10**-decimals + 1e-9
    for v in candidates:
        if abs(v - value) <= tol:
            return True
        if pct and abs(v * 100 - value) <= tol:
            return True
    return False


def test_DOC_002_results_numbers_backed_by_cited_json():
    section = _results_section(README.read_text(encoding="utf-8"))
    cited = sorted(set(re.findall(r"results/[\w./-]+?\.json", section)))
    assert "results/retriever_eval.json" in cited
    loaded = {p: json.loads((REPO / p).read_text(encoding="utf-8")) for p in cited if (REPO / p).is_file()}
    assert loaded, f"the Results section cites no existing JSON file ({cited})"
    values = [v for payload in loaded.values() for v in _numeric_leaves(payload)]
    numbers = _metric_numbers(section)
    assert numbers, "the Results section quotes no numbers at all"
    unbacked = [raw for raw, val, dec, pct in numbers if not _matches(val, dec, pct, values)]
    assert not unbacked, f"README Results numbers not found in cited JSON {sorted(loaded)}: {unbacked}"


def test_DOC_002_retriever_table_matches_json():
    section = _results_section(README.read_text(encoding="utf-8"))
    payload = json.loads((REPO / "results" / "retriever_eval.json").read_text(encoding="utf-8"))
    assert payload["split"] == "test"
    assert str(payload["candidate_pool"]) in section
    for res in payload["encoders"].values():
        assert str(res["n"]) in section
        for key in ("mrr_at_10", "recall_at_10", "option_accuracy"):
            assert f"{res[key]:.4f}" in section, f"{key}={res[key]:.4f} missing from README Results"


def test_DOC_002_results_section_has_medqa_markers_and_historical_link():
    text = README.read_text(encoding="utf-8")
    section = _results_section(text)
    begin, end = "<!-- MEDQA_RAG_TABLE:BEGIN -->", "<!-- MEDQA_RAG_TABLE:END -->"
    assert section.count(begin) == 1 and section.count(end) == 1
    assert section.index(begin) < section.index(end)
    assert "results/medqa_rag_eval.json" in section
    assert "results/historical/README.md" in section


def test_DOC_002_readme_has_no_contradicted_claims():
    assert not _claim_violations(README)


def test_DOC_002_readme_states_supported_python_and_disclaimer():
    text = README.read_text(encoding="utf-8")
    assert "3.10–3.12" in text or "3.10-3.12" in text
    assert "not medical advice" in text


# ------------------------------------------------------------------------------------------------ DOC-003
def test_DOC_003_historical_readme_explains_invalid_numbers():
    assert HISTORICAL_README.is_file()
    text = HISTORICAL_README.read_text(encoding="utf-8")
    low = text.lower()
    assert "leakage" in low
    assert "parser" in low
    assert "last-epoch" in low or "last epoch" in low
    assert re.search(r"\bn\s*=\s*20\b", low)
    for needle in ("correct answer", "first 5 characters", "nfcorpus test", "cls pooling", "confidence interval"):
        assert needle in low, f"results/historical/README.md does not mention {needle!r}"


def test_DOC_003_historical_json_files_moved_and_named():
    files = sorted(HISTORICAL_DIR.glob("*.json"))
    names = {f.name for f in files}
    assert {
        "medqa_top10_eval.json",
        "distill_training_metrics_v1.json",
        "distill_best_metrics_v1.json",
    } <= names
    text = HISTORICAL_README.read_text(encoding="utf-8")
    for f in files:
        json.loads(f.read_text(encoding="utf-8"))
        assert f.name in text, f"{f.name} is not explained in results/historical/README.md"
    assert not (REPO / "results" / "medqa_top10_eval.json").exists()


def test_DOC_003_historical_numbers_labelled():
    assert not _claim_violations(HISTORICAL_README), "every line quoting an old number must say 'historical'"


# ------------------------------------------------------------------------------------------------ DOC-004
def _docs_files() -> list[Path]:
    return sorted(p for p in (REPO / "docs").glob("*.md") if p.is_file())


def test_DOC_004_docs_present():
    names = {p.name for p in _docs_files()}
    assert "COMMANDS.md" in names
    assert len(names) >= 6
    assert (REPO / "docs" / "archive").is_dir()


@pytest.mark.parametrize("path", _docs_files(), ids=lambda p: p.name)
def test_DOC_004_docs_have_no_contradicted_claims(path):
    hits = _claim_violations(path)
    assert not hits, "\n".join(hits)


@pytest.mark.parametrize("path", _docs_files(), ids=lambda p: p.name)
def test_DOC_004_docs_carry_pending_regeneration_note(path):
    head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:20]).lower()
    assert "pending regeneration" in head, f"{path.name}: missing the 'pending regeneration' note near the top"
    assert "results/" in head or "readme" in head


# ------------------------------------------------------------------------------------------------ DOC-005
def test_DOC_005_readme_and_commands_document_edge_stack_api_manifest_and_gpu_workflow():
    from harness_lm.config import LLAMA_CPP_TAG

    readme = README.read_text(encoding="utf-8")
    commands = COMMANDS.read_text(encoding="utf-8")
    combined = readme + "\n" + commands
    low = combined.lower()

    for required in (
        "medqa-memory",
        "medqa-memory-demo",
        "download_medqa.py",
        "harness-lm index",
        "calibrate_confidence.py",
        "harness-lm serve",
        "GET /health",
        "GET /metrics",
        "POST /retrieve",
        "POST /query",
        "urllib.request",
        "edge_config.yaml",
        "prepare_offline_bundle.py",
        "build_medical_datasets.py",
        "preprocess_medqa.py",
        "distill.py",
        "--variant medqa",
        "--variant rationale",
        "finetune_qwen_qlora.py",
        "export_qwen_gguf.py",
        LLAMA_CPP_TAG,
        "eval_clinical_rag.py",
        "for research and demo use only. Answers are not medical advice.",
    ):
        assert required in combined, f"README/COMMANDS missing required DOC-005 item: {required}"

    assert "proves integrity since bundling" in low and "not authenticity" in low
    assert "test aid" in low and "air gap" in low
    assert "loopback" in low
    assert "reading comprehension" in low or "reading-comprehension" in low
