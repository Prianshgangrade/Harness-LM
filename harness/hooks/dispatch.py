#!/usr/bin/env python3
"""Harness hook + helper dispatcher (stdlib only, Python >= 3.9).

    python harness/hooks/dispatch.py <command>

Commands
  session-start     Claude Code SessionStart hook: print where the previous session stopped (stdout -> model context).
  post-edit         Claude Code PostToolUse hook (Edit|Write|MultiEdit): lint the edited .py file, validate
                    features.json, check boundary rules. Exit 2 + stderr = feedback the model must fix.
  stop              Claude Code Stop hook: if the active area has changed files, run its quick quality gate and
                    refuse to stop (exit 2) while it fails. Never loops: stop_hook_active => allow.
  status            Print passing/total per area and the next unpassed feature.
  sync-progress     Rewrite the AUTO block in harness/progress.md from features.json.
  check-features    Validate features.json (schema, unique ids, only `passes` changed vs git HEAD, passes=true =>
                    a test mentioning the id exists).
  check-boundaries [area]  Static scan of rules B1-B8 (context/04 section 10): whole repo, or the area's owned files.
  area-prefix <a>   Print the feature-id prefix of an area (used by quality_gate.sh); `all` prints every area key.
  area-paths <a>    Print the files an area owns (ruff checks the .py ones; space separated).
  area-kexpr <a>    Print the pytest -k expression of the area's pytest feature ids ("" if none).

Env: HARNESS_ROOT overrides the repo root (used by the harness's own tests).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

ROOT = Path(os.environ.get("HARNESS_ROOT") or Path(__file__).resolve().parents[2])
FEATURES = ROOT / "harness" / "features.json"
PROGRESS = ROOT / "harness" / "progress.md"

# area key -> (feature-id prefix, files the area OWNS; ruff checks them). BUILD_ORDER = insertion order: every area
# depends only on earlier ones (context/01 section 11). Each file belongs to exactly one area.
AREAS: Dict[str, Tuple[str, List[str]]] = {
    "tooling": ("TOL", ["tests/conftest.py", "tests/test_tooling.py"]),
    "config": (
        "CFG",
        ["src/harness_lm/config.py", "src/harness_lm/errors.py", "src/harness_lm/contracts.py", "tests/test_config.py"],
    ),
    "offline": ("OFL", ["src/harness_lm/offline.py", "harness/offline_guard.py", "tests/test_offline.py"]),
    "data": (
        "DAT",
        ["src/harness_lm/data.py", "scripts/download_medqa.py", "scripts/preprocess_medqa.py", "tests/test_data.py"],
    ),
    "generation": ("GEN", ["src/harness_lm/prompts.py", "src/harness_lm/generation.py", "tests/test_generation.py"]),
    "retrieval": ("RET", ["src/harness_lm/vector_store.py", "tests/test_vector_store.py"]),
    "encoder": ("ENC", ["src/harness_lm/onnx_utils.py", "scripts/quantize_onnx.py", "tests/test_encoder.py"]),
    "engine": ("ENG", ["src/harness_lm/edge_llm_engine", "tests/test_edge_llm_engine.py"]),
    "assets": (
        "AST",
        [
            "src/harness_lm/offline_asset_manager",
            "scripts/prepare_offline_bundle.py",
            "config/edge_config.yaml",
            "tests/test_offline_asset_manager.py",
        ],
    ),
    "knowledge": (
        "KNW",
        ["src/harness_lm/knowledge.py", "scripts/build_medical_datasets.py", "tests/test_knowledge.py"],
    ),
    "pipeline": (
        "PIP",
        [
            "src/harness_lm/pipeline.py",
            "src/harness_lm/rerank.py",
            "src/harness_lm/__init__.py",
            "tests/test_pipeline.py",
        ],
    ),
    "hybrid": (
        "HYB",
        [
            "src/harness_lm/corpora.py",
            "src/harness_lm/hybrid_retriever",
            "scripts/calibrate_confidence.py",
            "tests/test_hybrid_retriever.py",
        ],
    ),
    "orchestrator": ("ORC", ["src/harness_lm/rag_orchestrator", "tests/test_rag_orchestrator.py"]),
    "eval": (
        "EVL",
        [
            "src/harness_lm/evaluation.py",
            "scripts/eval_retriever.py",
            "scripts/eval_pubmedqa.py",
            "tests/test_evaluation.py",
        ],
    ),
    "clinical-eval": (
        "CEV",
        ["src/harness_lm/clinical_eval.py", "scripts/eval_clinical_rag.py", "tests/test_clinical_eval.py"],
    ),
    "training": (
        "TRN",
        [
            "src/harness_lm/training.py",
            "scripts/distill.py",
            "scripts/finetune_medqa.py",
            "scripts/search_compare.py",
            "tests/test_training.py",
        ],
    ),
    "qlora": (
        "QLR",
        [
            "src/harness_lm/sft.py",
            "scripts/finetune_qwen_qlora.py",
            "scripts/export_qwen_gguf.py",
            "tests/test_qlora.py",
        ],
    ),
    "api": ("API", ["src/harness_lm/local_api", "tests/test_local_api.py"]),
    "cli": (
        "CLI",
        [
            "src/harness_lm/cli.py",
            "rag_pipeline.py",
            "scripts/download_model.py",
            "scripts/check_gpu.py",
            "tests/test_cli.py",
        ],
    ),
    "app": ("APP", ["app.py", "src/harness_lm/ui.py", ".streamlit/config.toml", "tests/test_app.py"]),
    "docs": ("DOC", ["README.md", "docs", "results/historical/README.md", "tests/test_docs.py"]),
    # cross-cutting checks that need later areas; features keep their original ids (any known prefix) or use INT
    "integration": ("INT", ["tests/test_integration.py"]),
    "local-model": ("LLM", ["tests/test_local_model.py"]),
    "gpu": ("GPU", ["tests/test_gpu_training.py"]),
}
# Areas whose features may carry another area's prefix (moved cross-cutting features keep stable ids).
MULTI_PREFIX_AREAS = {"integration"}
# Harness files owned by the human/architect (context/01 section 11); listed for reference, never ruff-gated by area.
HUMAN_OWNED = [
    "harness/hooks",
    "harness/quality_gate.sh",
    "harness/verify_local.py",
    "harness/run_features.py",
    "context",
    "CLAUDE.md",
    ".claude/settings.json",
]
BUILD_ORDER = list(AREAS)
FEATURE_FIELDS = ["id", "area", "role", "description", "test_cmd", "passes"]
ROLES = {"DEVELOPER", "REVIEWER", "SYSTEM"}
ID_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
SKIP_DIRS = {
    "node_modules",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "outputs",
    "models",
    "data",
    "results",
}
SRC_EXT = {".py", ".toml", ".json", ".md", ".txt", ".cfg", ".ini", ".sh"}


# ------------------------------------------------------------------------------------------------ helpers
def load_features() -> dict:
    return json.loads(FEATURES.read_text(encoding="utf-8"))


def active_area() -> Optional[str]:
    if not PROGRESS.exists():
        return None
    m = re.search(r"\*\*Area:\*\*\s*`?([a-z0-9_-]+)`?", PROGRESS.read_text(encoding="utf-8"))
    return m.group(1) if m and m.group(1) in AREAS else None


def iter_files(base: Path) -> Iterator[Path]:
    if base.is_file():
        yield base
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix in SRC_EXT:
                try:
                    if p.stat().st_size <= 1_000_000:
                        yield p
                except OSError:
                    pass


def counts(features: List[dict]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for f in features:
        c = out.setdefault(f["area"], [0, 0])
        c[1] += 1
        c[0] += 1 if f["passes"] else 0
    return out


def next_feature(features: List[dict], prefer: Optional[str] = None) -> Optional[dict]:
    order = {a: i for i, a in enumerate(BUILD_ORDER)}
    todo = [f for f in features if not f["passes"]]
    if prefer:
        mine = [f for f in todo if f["area"] == prefer]
        if mine:
            return mine[0]
    return min(todo, key=lambda f: order.get(f["area"], 99), default=None)


# ------------------------------------------------------------------------------------------------ check-features
def _git_head_features() -> Optional[dict]:
    try:
        r = subprocess.run(
            ["git", "show", "HEAD:./harness/features.json"],
            cwd=ROOT,
            capture_output=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
        )
        return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


NOTES: List[str] = []  # informational messages printed by check-features (not errors)


def _in_current_schema(doc: object) -> bool:
    """True if `doc` looks like this harness's features.json ({meta: {...}, features: [{FEATURE_FIELDS...}]})."""
    if not isinstance(doc, dict) or not isinstance(doc.get("meta"), dict):
        return False
    feats = doc.get("features")
    if not isinstance(feats, list) or not feats:
        return False
    return all(isinstance(f, dict) and list(f.keys()) == FEATURE_FIELDS for f in feats)


def validate_features() -> List[str]:
    errs: List[str] = []
    try:
        doc = load_features()
    except (OSError, ValueError) as e:
        return [f"features.json unreadable/invalid JSON: {e}"]
    feats = doc.get("features")
    if not isinstance(doc.get("meta"), dict) or not isinstance(feats, list) or not feats:
        return ["features.json must be {meta: {...}, features: [...]} with a non-empty features list"]
    seen = set()
    for i, f in enumerate(feats):
        where = f"features[{i}]"
        if not isinstance(f, dict) or list(f.keys()) != FEATURE_FIELDS:
            errs.append(f"{where}: fields must be exactly {FEATURE_FIELDS} in that order")
            continue
        fid = f["id"]
        where = str(fid)
        if not (isinstance(fid, str) and ID_RE.match(fid)):
            errs.append(f"{where}: id must match {ID_RE.pattern}")
        if fid in seen:
            errs.append(f"{where}: duplicate id")
        seen.add(fid)
        if f["role"] not in ROLES:
            errs.append(f"{where}: role must be one of {sorted(ROLES)}")
        if f["area"] not in AREAS:
            errs.append(f"{where}: unknown area {f['area']!r}")
        elif isinstance(fid, str) and not fid.startswith(AREAS[f["area"]][0] + "-"):
            known = {pfx for pfx, _ in AREAS.values()}
            if not (f["area"] in MULTI_PREFIX_AREAS and fid.split("-")[0] in known):
                errs.append(f"{where}: id prefix must be {AREAS[f['area']][0]} for area {f['area']}")
        for k in ("description", "test_cmd"):
            if not (isinstance(f[k], str) and f[k].strip()):
                errs.append(f"{where}: {k} must be a non-empty string")
        if not isinstance(f["passes"], bool):
            errs.append(f"{where}: passes must be a boolean")
    # immutability vs git HEAD: only `passes` may change (skipped while no commit contains the file)
    base = _git_head_features()
    if base and not _in_current_schema(base):
        NOTES.append(
            "git HEAD's harness/features.json is not in the current schema (e.g. the antigravity F01-F23 format); "
            "skipping the only-`passes`-changed comparison until a commit contains the current file"
        )
        base = None
    if base:
        if base.get("meta") != doc.get("meta"):
            errs.append("meta: changed vs git HEAD (only `passes` flags may change; propose edits to the human)")
        bfe = base.get("features", [])
        if [f.get("id") for f in bfe] != [f.get("id") for f in feats]:
            errs.append("features: ids added/removed/reordered vs git HEAD (not allowed)")
        else:
            for b, n in zip(bfe, feats):
                for k in FEATURE_FIELDS[:-1]:
                    if b.get(k) != n.get(k):
                        errs.append(f"{n.get('id')}: `{k}` changed vs git HEAD (only `passes` may change)")
    # passes=true requires a test under tests/ (or harness/verify_local.py for env checks) that carries the id
    tests_dir = ROOT / "tests"
    test_texts = (
        [
            p.read_text(encoding="utf-8", errors="ignore")
            for p in iter_files(tests_dir)
            if p.suffix == ".py" and p.name.startswith("test_")
        ]
        if tests_dir.is_dir()
        else []
    )
    for f in feats:
        if not (isinstance(f, dict) and f.get("passes") is True and isinstance(f.get("id"), str)):
            continue
        if "pytest" not in f.get("test_cmd", ""):
            continue  # verified by a script (verify_local.py), not by a named test
        ids = {f["id"], f["id"].replace("-", "_")}
        if not any(any(i in t for i in ids) for t in test_texts):
            errs.append(
                f"{f['id']}: passes=true but no tests/test_*.py mentions {f['id']} "
                f"(name tests test_{f['id'].replace('-', '_')}_*)"
            )
    return errs


# ------------------------------------------------------------------------------------------------ check-boundaries
# Rule B1: the library imports light. Heavy/optional deps may only be imported inside functions, except where
# HEAVY_ALLOWED grants specific modules to a path prefix (those modules are imported lazily by everything else).
HEAVY_TOP_RE = re.compile(
    r"^(?:import|from)\s+(torch|transformers|sentence_transformers|llama_cpp|streamlit|datasets|ir_datasets|matplotlib"
    r"|fastapi|uvicorn|starlette|peft|bitsandbytes|accelerate|httpx|pandas|pyarrow)\b",
    re.M,
)
HEAVY_ALLOWED: Dict[str, Tuple[str, ...]] = {
    "src/harness_lm/training.py": ("torch", "transformers"),
    # only the app module; local_api/__init__.py and bind.py must import without fastapi (CLI-010)
    "src/harness_lm/local_api/app.py": ("fastapi", "uvicorn", "starlette"),
}
# Rule B2: artifact/data paths are defined once in src/harness_lm/config.py.
PATH_LITERAL_RE = re.compile(r"""["'](?:\./)?(?:outputs|models|data|results)/[^"'\s]*["']""")
PATH_OK = ("src/harness_lm/config.py",)
# Rule B3: library modules log, they do not print (CLI entry points and scripts may print).
PRINT_RE = re.compile(r"^\s*print\(", re.M)
PRINT_OK = ("src/harness_lm/cli.py",)
# Rule B4: evaluation never builds a knowledge corpus from the split it scores without the leakage guard.
LEAK_RE = re.compile(r"Correct Answer", re.I)
LEAK_OK = ("src/harness_lm/data.py",)
# Rule B5: no unescaped document/user text in HTML. app.py passes untrusted text only through ui.py helpers.
UNSAFE_HTML_RE = re.compile(r"unsafe_allow_html\s*=\s*True")
UNSAFE_HTML_OK = ("src/harness_lm/ui.py",)
# Rule B6: no embedded secrets / tokens.
SECRET_RES = [
    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
SECRET_SKIP = ("harness/", "context/", "CLAUDE.md", "docs/")
# Rule B7: runtime code (library + dashboard) has no network client and no non-loopback URL (offline after setup).
NET_IMPORT_RE = re.compile(
    r"^(?:import|from)\s+(requests|httpx|urllib3|aiohttp|urllib\.request|http\.client)\b|^from\s+urllib\s+import\s+request\b",
    re.M,
)
URL_RE = re.compile(r"""["'][^"'\n]*https?://(?!(?:127\.0\.0\.1|localhost)[:/"'])""")
NET_OK = ("src/harness_lm/config.py",)
# Rule B8: Hugging Face loaders in runtime code must stay local (local_files_only=True).
HF_LOAD_RE = re.compile(r"(?:\.from_pretrained|\bCrossEncoder|\bSentenceTransformer)\(")
HF_LOAD_OK = ("src/harness_lm/training.py",)
SCAN_ROOTS = ("src", "scripts", "app.py", "rag_pipeline.py", "tests")


def _call_has_local_only(text: str, open_paren_end: int) -> bool:
    """True if the call whose '(' ends at `open_paren_end` passes local_files_only=True (balanced-paren scan)."""
    depth, i = 1, open_paren_end
    while i < len(text) and depth:
        ch = text[i]
        depth += 1 if ch == "(" else -1 if ch == ")" else 0
        i += 1
    return re.search(r"\blocal_files_only\s*=\s*True\b", text[open_paren_end:i]) is not None


def scan_file(path: Path) -> List[str]:
    try:
        rel = path.resolve().relative_to(ROOT.resolve()).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
    except (OSError, ValueError):
        return []
    out: List[str] = []
    is_py = path.suffix == ".py"
    is_test = rel.startswith("tests/")
    in_lib = rel.startswith("src/harness_lm/")
    if is_py and in_lib:
        allowed: Tuple[str, ...] = ()
        for prefix, mods in HEAVY_ALLOWED.items():
            if rel == prefix or (prefix.endswith("/") and rel.startswith(prefix)):
                allowed = mods
        for m in HEAVY_TOP_RE.finditer(text):
            if m.group(1) not in allowed:
                out.append(
                    f"{rel}: top-level import of heavy dependency '{m.group(1)}'; import it inside the function that "
                    "needs it (the package must import with only the core dependencies installed)"
                )
                break
    if is_py and not is_test and rel not in PATH_OK and rel.split("/")[0] in SCAN_ROOTS:
        m = PATH_LITERAL_RE.search(text)
        if m:
            out.append(f"{rel}: hard-coded artifact path {m.group(0)}; use harness_lm.config (single source of paths)")
    if is_py and in_lib and rel not in PRINT_OK and PRINT_RE.search(text):
        out.append(f"{rel}: print() in a library module; use logging.getLogger(__name__)")
    if is_py and not is_test and rel not in LEAK_OK and rel.split("/")[0] in SCAN_ROOTS and LEAK_RE.search(text):
        out.append(
            f"{rel}: builds answer-bearing passages ('Correct Answer'); only harness_lm.data may, behind the split guard"
        )
    if is_py and not is_test and rel not in UNSAFE_HTML_OK and UNSAFE_HTML_RE.search(text):
        out.append(f"{rel}: unsafe_allow_html=True outside harness_lm.ui; render via ui helpers that escape text")
    runtime = is_py and not is_test and (in_lib or rel == "app.py")
    if runtime and rel not in NET_OK:
        m = NET_IMPORT_RE.search(text)
        if m:
            out.append(f"{rel}: network client import '{m.group(0).strip()}' in runtime code (rule B7: offline)")
        m = URL_RE.search(text)
        if m:
            out.append(
                f"{rel}: non-loopback URL literal {m.group(0)[:60]!r} in runtime code; keep URLs in config.py (B7)"
            )
    if runtime and rel not in HF_LOAD_OK:
        for m in HF_LOAD_RE.finditer(text):
            if not _call_has_local_only(text, m.end()):
                line = text.count("\n", 0, m.start()) + 1
                out.append(f"{rel}:{line}: Hugging Face load without local_files_only=True (rule B8: offline)")
                break
    if not rel.startswith(SECRET_SKIP):
        for rx in SECRET_RES:
            if rx.search(text):
                out.append(f"{rel}: looks like an embedded secret/token ({rx.pattern[:24]}...)")
                break
    return out


def check_boundaries(area: Optional[str] = None) -> List[str]:
    """Scan the whole repo, or only the files owned by `area` (so an area gate is not failed by other areas)."""
    errs: List[str] = []
    bases = [ROOT / top for top in SCAN_ROOTS] if area is None else [ROOT / p for p in AREAS[area][1]]
    for base in bases:
        if base.exists():
            for p in iter_files(base):
                errs += scan_file(p)
    return errs


# ------------------------------------------------------------------------------------------------ status / progress
def status_text(features: List[dict]) -> str:
    c = counts(features)
    total = sum(v[1] for v in c.values())
    passing = sum(v[0] for v in c.values())
    lines = [f"Passing features: {passing} / {total}"]
    for a in BUILD_ORDER:
        if a in c:
            lines.append(f"  {a:<14} {c[a][0]:>3} / {c[a][1]:<3}")
    nf = next_feature(features, active_area())
    if nf:
        lines.append(f"Next unpassed feature: {nf['id']} [{nf['area']}/{nf['role']}] {nf['description']}")
        lines.append(f"  test_cmd: {nf['test_cmd']}")
    else:
        lines.append("All features pass.")
    return "\n".join(lines)


def sync_progress() -> bool:
    if not PROGRESS.exists():
        return False
    feats = load_features()["features"]
    c = counts(feats)
    total, passing = sum(v[1] for v in c.values()), sum(v[0] for v in c.values())
    rows = "\n".join(f"| {a} | {c[a][0]} | {c[a][1]} |" for a in BUILD_ORDER if a in c)
    nf = next_feature(feats, active_area())
    nxt = f"`{nf['id']}` ({nf['area']}) - {nf['description']}\n\n`{nf['test_cmd']}`" if nf else "All features pass."
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    block = (
        "<!-- AUTO:BEGIN (maintained by `python harness/hooks/dispatch.py sync-progress`; do not edit by hand) -->\n"
        f"**Passing features: {passing} / {total}**  (synced {stamp}Z)\n\n"
        f"| Area | Passing | Total |\n|---|---|---|\n{rows}\n\n**Next unpassed feature:** {nxt}\n"
        "<!-- AUTO:END -->"
    )
    text = PROGRESS.read_text(encoding="utf-8")
    new, n = re.subn(r"<!-- AUTO:BEGIN.*?<!-- AUTO:END -->", lambda _m: block, text, flags=re.S)
    if n == 0:
        return False
    if new != text:
        PROGRESS.write_text(new, encoding="utf-8", newline="\n")
    return True


def area_kexpr(area: str) -> Optional[str]:
    """pytest -k expression selecting exactly the pytest features of `area` ("" if it has none; None if unknown)."""
    if area not in AREAS:
        return None
    ids = [
        f["id"].replace("-", "_")
        for f in load_features().get("features", [])
        if f.get("area") == area and "pytest" in str(f.get("test_cmd", ""))
    ]
    return " or ".join(ids)


# ------------------------------------------------------------------------------------------------ hooks
def read_hook_input() -> dict:
    try:
        data = sys.stdin.read()
        return json.loads(data) if data.strip() else {}
    except (OSError, ValueError):
        return {}


def run(cmd: List[str], cwd: Path, timeout: int = 90) -> Tuple[int, str]:
    try:
        r = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace"
        )
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except FileNotFoundError:
        return 127, f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s: {' '.join(cmd)}"


def venv_python() -> str:
    for cand in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if cand.is_file():
            return str(cand)
    return sys.executable


def find_bash() -> Optional[str]:
    """A real bash. On Windows `bash` on PATH is often the WSL launcher; prefer Git for Windows' bash."""
    git = shutil.which("git")
    if git:
        root = Path(git).resolve().parent.parent
        for candidate in (root / "bin" / "bash.exe", root / "usr" / "bin" / "bash.exe"):
            if candidate.is_file():
                return str(candidate)
    found = shutil.which("bash")
    return None if found is None or "system32" in found.lower() else found


def cmd_session_start() -> int:
    try:
        feats = load_features()["features"]
    except (OSError, ValueError) as e:
        print(f"[harness] features.json unreadable: {e}")
        return 0
    print(
        "[harness] Resuming the HARNESS-LM build. Before coding: read CLAUDE.md, harness/progress.md and the "
        "context/ file for the area you touch."
    )
    print(f"[harness] Active area: {active_area() or '(none set in progress.md)'}")
    print(status_text(feats))
    if PROGRESS.exists():
        txt = PROGRESS.read_text(encoding="utf-8")
        m = re.search(r"## Blockers\s*\n(.*?)(?=\n## |\Z)", txt, re.S)
        if m and m.group(1).strip() and "(none)" not in m.group(1):
            print("Blockers recorded in progress.md:\n" + m.group(1).strip())
    print(
        "[harness] Rules: one area at a time; flip `passes` only after its test_cmd exits 0 in this session; never "
        "edit context/ to match code; never evaluate on the split the knowledge corpus or training used; never "
        "report a metric you did not reproduce; gpu/model features are run by the human on the GPU machine; "
        "finish by updating harness/progress.md."
    )
    return 0


def cmd_post_edit() -> int:
    data = read_hook_input()
    ti = data.get("tool_input") or {}
    fp = ti.get("file_path") or (data.get("tool_response") or {}).get("filePath") or ""
    if not fp:
        return 0
    path = Path(fp)
    path = path if path.is_absolute() else ROOT / path
    try:
        rel = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return 0
    if rel == "harness/features.json":
        errs = validate_features()
        if errs:
            print("features.json violates the harness rules:\n  - " + "\n  - ".join(errs[:20]), file=sys.stderr)
            return 2
        sync_progress()
        return 0
    if not path.is_file():
        return 0
    problems = scan_file(path)
    if problems:
        print("Boundary violation (context/04 section 10):\n  - " + "\n  - ".join(problems), file=sys.stderr)
        return 2
    if path.suffix == ".py":
        rc, out = run([venv_python(), "-m", "ruff", "check", "--quiet", str(path)], ROOT)
        if rc != 0 and "No module named ruff" not in out:
            print(f"ruff found problems in {rel} (fix them):\n{out.strip()}", file=sys.stderr)
            return 2
    return 0


def _changed_paths(paths: List[str]) -> bool:
    rc, out = run(["git", "status", "--porcelain", "--", *paths], ROOT, timeout=20)
    return rc == 0 and bool(out.strip())


def cmd_stop() -> int:
    data = read_hook_input()
    if data.get("stop_hook_active"):
        return 0
    area = active_area()
    if not area or area in ("local-model", "gpu"):
        return 0  # those areas need hardware the agent may not have; the human runs them
    paths = [p for p in AREAS[area][1] if (ROOT / p).exists()]
    if not paths or not _changed_paths(paths):
        return 0  # nothing changed in the active area (or not a git repo): don't nag
    bash = find_bash()
    if not bash:
        return 0
    rc, out = run([bash, "harness/quality_gate.sh", area, "--quick"], ROOT, timeout=270)
    if rc != 0:
        tail = "\n".join(out.strip().splitlines()[-60:])
        print(
            f"Quality gate FAILED for '{area}' - fix before finishing (lint + CPU tests must pass):\n{tail}",
            file=sys.stderr,
        )
        return 2
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # hook output is read as UTF-8; Windows defaults to cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "session-start":
        return cmd_session_start()
    if cmd == "post-edit":
        return cmd_post_edit()
    if cmd == "stop":
        return cmd_stop()
    if cmd == "status":
        print(status_text(load_features()["features"]))
        return 0
    if cmd == "sync-progress":
        ok = sync_progress()
        print("progress.md synced" if ok else "progress.md missing or has no AUTO block")
        return 0 if ok else 1
    if cmd == "check-features":
        errs = validate_features()
        for note in NOTES:
            print(f"note: {note}")
        print("features.json OK" if not errs else "features.json INVALID:\n  - " + "\n  - ".join(errs))
        return 1 if errs else 0
    if cmd == "check-boundaries":
        area = sys.argv[2] if len(sys.argv) > 2 else None
        if area is not None and area not in AREAS:
            print(f"unknown area {area!r}")
            return 2
        errs = check_boundaries(area)
        print("boundaries OK" if not errs else "BOUNDARY VIOLATIONS:\n  - " + "\n  - ".join(errs))
        return 1 if errs else 0
    if cmd == "area-kexpr" and len(sys.argv) > 2:
        expr = area_kexpr(sys.argv[2])
        if expr is None:
            return 1
        print(expr)
        return 0
    if cmd in ("area-prefix", "area-paths") and len(sys.argv) > 2:
        arg = sys.argv[2]
        if cmd == "area-prefix" and arg == "all":
            print(" ".join(BUILD_ORDER))
            return 0
        if arg not in AREAS:
            return 1
        prefix, paths = AREAS[arg]
        if cmd == "area-prefix":
            print(prefix)
        else:  # ruff targets: owned .py files and directories (ruff only lints Python files inside directories)
            print(" ".join(p for p in paths if (ROOT / p).exists() and ((ROOT / p).is_dir() or p.endswith(".py"))))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
