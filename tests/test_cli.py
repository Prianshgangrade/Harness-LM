"""CLI tests (CLI-001..CLI-007): harness_lm.cli, the rag_pipeline.py shim and scripts/download_model.py.

Every run that could write an index cache uses a temporary HARNESS_LM_ROOT holding copies of the committed
encoders (and no models/, so Phi-2 is "missing"); nothing is written into the repository.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from harness_lm import cli
from harness_lm import data as data_mod

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
INT8_QUERY = "How does INT8 quantization shrink models?"


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def copied_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repo-shaped root with copies of both committed INT8 students and val.jsonl, but no models/ content."""
    from harness_lm.config import Paths

    src = Paths(root=REPO)
    root = tmp_path_factory.mktemp("cli_root")
    (root / "pyproject.toml").write_text("[project]\nname='tmp'\n", encoding="utf-8")
    dst = Paths(root=root)
    for onnx_src, onnx_dst, hf_src, hf_dst in (
        (src.medqa_onnx_int8, dst.medqa_onnx_int8, src.medqa_hf, dst.medqa_hf),
        (src.distilled_onnx_int8, dst.distilled_onnx_int8, src.distilled_hf, dst.distilled_hf),
    ):
        onnx_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_src, onnx_dst)
        hf_dst.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copy2(hf_src / name, hf_dst / name)
    dst.medqa_raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src.medqa_split("val"), dst.medqa_split("val"))
    dst.models_dir.mkdir(parents=True, exist_ok=True)
    dst.results_dir.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def croot(copied_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HARNESS_LM_ROOT", str(copied_root))
    monkeypatch.delenv("HARNESS_LM_N_THREADS", raising=False)
    monkeypatch.delenv("HARNESS_LM_N_GPU_LAYERS", raising=False)
    return copied_root


def _env(root: Path | None = None, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HARNESS_LM_")}
    if root is not None:
        env["HARNESS_LM_ROOT"] = str(root)
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


def _run(args: list[str], cwd: Path, env: dict[str, str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PY, *args], cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", timeout=timeout
    )


def _load_script(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def shim() -> ModuleType:
    return _load_script(REPO / "rag_pipeline.py", "rag_pipeline_shim_under_test")


@pytest.fixture(scope="module")
def dl() -> ModuleType:
    return _load_script(REPO / "scripts" / "download_model.py", "download_model_under_test")


# ------------------------------------------------------------------------------------------------ CLI-001
def test_CLI_001_info_reports_root_encoders_phi2_threads(croot: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HARNESS_LM_N_THREADS", "3")
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"Root: {croot}" in out and "HARNESS_LM_ROOT" in out
    assert "medqa_ft" in out and "distilled" in out
    assert out.count(" found ") == 2 and " MB" in out
    assert "Phi-2 GGUF: absent" in out and "download_model.py" in out
    assert "llama_cpp importable:" in out
    assert "Reranker local copy: absent" in out
    assert "train missing" in out and "val present" in out and "test missing" in out
    assert "n_threads=3" in out and "HARNESS_LM_N_THREADS=3" in out
    assert "Versions: python" in out and "onnxruntime" in out


def test_CLI_001_info_subprocess_from_other_cwd_resolves_repo_root(tmp_path: Path) -> None:
    proc = _run(["-m", "harness_lm.cli", "info"], cwd=tmp_path, env=_env())
    assert proc.returncode == 0, proc.stderr
    assert f"Root: {REPO}" in proc.stdout
    assert "medqa_ft" in proc.stdout and " found " in proc.stdout
    assert "Phi-2 GGUF: present" in proc.stdout  # downloaded on this machine
    assert "Threads:" in proc.stdout


# ------------------------------------------------------------------------------------------------ CLI-002
def test_CLI_002_ask_no_generate_prints_ranked_passages(croot: Path, capsys) -> None:
    rc = cli.main(["ask", INT8_QUERY, "--no-generate", "--top-k", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines()[0] == cli.DISCLAIMER
    assert "Encoder: medqa_ft" in out
    for rank in (1, 2, 3):
        assert f"[{rank}] Score" in out
    assert "[4] Score" not in out
    assert "Cos " in out and "BM25 " in out
    first = out[out.index("[1] Score") :].splitlines()[1].lower()
    assert "quantiz" in first or "int8" in first
    assert "Generation skipped (--no-generate)" in out
    from harness_lm.config import Paths
    from harness_lm.ui import index_name

    assert Paths(root=croot).index_dir(index_name("demo", "medqa_ft", "hnsw")).is_dir()
    # second run reuses the cache
    assert cli.main([INT8_QUERY, "--no-generate"]) == 0  # bare question == ask
    assert "loaded from cache" in capsys.readouterr().out


def test_CLI_002_ask_json_is_valid_and_complete(croot: Path, capsys) -> None:
    rc = cli.main(["ask", INT8_QUERY, "--no-generate", "--json", "--encoder", "distilled", "--top-k", "2"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert set(payload) == {"query", "results", "confidence", "answer", "abstained", "timings_ms"}
    assert payload["query"] == INT8_QUERY and payload["answer"] is None and payload["abstained"] is False
    assert len(payload["results"]) == 2
    for r in payload["results"]:
        assert {"text", "score", "semantic_score", "bm25_score"} <= set(r)
        assert -1.0 <= r["semantic_score"] <= 1.0
    assert payload["confidence"]["confident"] is True
    assert {"retrieve", "rerank", "generate", "total"} <= set(payload["timings_ms"])
    assert cli.DISCLAIMER in captured.err and "distilled" in captured.err  # human text goes to stderr


def test_CLI_002_off_domain_query_warns_low_confidence(croot: Path, capsys) -> None:
    assert cli.main(["ask", "what model of car should I buy", "--no-generate", "--mode", "bm25"]) == 0
    out = capsys.readouterr().out
    assert "Warning: Low retrieval confidence" in out and "Warning: low retrieval confidence (" not in out


def test_CLI_002_custom_txt_corpus_is_not_persisted(croot: Path, tmp_path: Path, capsys) -> None:
    corpus = tmp_path / "notes.txt"
    corpus.write_text("Metformin lowers hepatic glucose output.\n\nAspirin inhibits COX enzymes.\n", encoding="utf-8")
    before = sorted(p.name for p in (croot / "outputs" / "harness_lm").iterdir())
    assert cli.main(["ask", "what inhibits COX", "--no-generate", "--corpus", str(corpus), "--mode", "bm25"]) == 0
    out = capsys.readouterr().out
    assert "custom (2 passages" in out and "Aspirin inhibits COX" in out
    assert sorted(p.name for p in (croot / "outputs" / "harness_lm").iterdir()) == before


def test_CLI_002_subprocess_from_other_cwd(copied_root: Path, tmp_path: Path) -> None:
    proc = _run(
        ["-m", "harness_lm.cli", "ask", INT8_QUERY, "--no-generate", "--json", "--corpus", "demo"],
        cwd=tmp_path,
        env=_env(copied_root),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert len(payload["results"]) == 5 and payload["answer"] is None


def test_CLI_002_subprocess_real_root_resolution_from_other_cwd(tmp_path: Path) -> None:
    # Root resolved from the package location (no HARNESS_LM_ROOT); a custom corpus is never persisted,
    # so nothing is written into the repository.
    corpus = tmp_path / "demo.txt"
    corpus.write_text("\n".join(data_mod.DEMO_DOCUMENTS), encoding="utf-8")
    proc = _run(
        ["-m", "harness_lm.cli", "ask", INT8_QUERY, "--no-generate", "--corpus", str(corpus)],
        cwd=tmp_path,
        env=_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert "Encoder: medqa_ft" in proc.stdout and str(REPO) in proc.stdout
    assert "[1] Score" in proc.stdout and "Cos " in proc.stdout and "BM25 " in proc.stdout


def test_CLI_002_non_cp1252_text_with_redirected_output_does_not_crash(copied_root: Path, tmp_path: Path) -> None:
    """Without PYTHONIOENCODING a Windows pipe/redirect is cp1252; '≤' in a passage must not crash the CLI."""
    corpus = tmp_path / "c.txt"
    corpus.write_text("Platelet count ≤ 50,000/mm3 indicates severe thrombocytopenia.\nAspirin.\n", encoding="utf-8")
    env = _env(copied_root)
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTHONUTF8", None)
    for extra in ([], ["--json"]):
        proc = subprocess.run(
            [PY, "-m", "harness_lm.cli", "ask", "platelet count", "--no-generate", "--corpus", str(corpus), *extra],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        assert "≤".encode() in proc.stdout


def test_CLI_002_global_debug_flag_before_bare_question(croot: Path, capsys) -> None:
    assert cli.main(["--debug", INT8_QUERY, "--no-generate", "--corpus", "demo"]) == 0
    assert "[1] Score" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ CLI-003
def test_CLI_003_missing_phi2_degrades_to_retrieval_only(croot: Path, capsys) -> None:
    rc = cli.main(["ask", INT8_QUERY])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[1] Score" in out
    assert "Generation unavailable: Phi-2 GGUF not found at" in out
    assert "run python scripts/download_model.py" in out
    assert "Retrieval-only mode" in out


def test_CLI_003_missing_phi2_json_keeps_stdout_valid(croot: Path, capsys) -> None:
    assert cli.main(["ask", INT8_QUERY, "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["answer"] is None and payload["results"]
    assert "Generation unavailable" in captured.err


def test_CLI_003_missing_phi2_subprocess(copied_root: Path, tmp_path: Path) -> None:
    proc = _run(["-m", "harness_lm.cli", INT8_QUERY], cwd=tmp_path, env=_env(copied_root))
    assert proc.returncode == 0, proc.stderr
    assert "Generation unavailable" in proc.stdout and "download_model.py" in proc.stdout
    assert "Traceback" not in proc.stderr


# ------------------------------------------------------------------------------------------------ CLI-004
def test_CLI_004_shim_help_exits_0(tmp_path: Path) -> None:
    proc = _run([str(REPO / "rag_pipeline.py"), "--help"], cwd=tmp_path, env=_env())
    assert proc.returncode == 0, proc.stderr
    assert "--query" in proc.stdout and "--eval-medqa" in proc.stdout


def test_CLI_004_translate_legacy_flags(shim: ModuleType) -> None:
    assert shim.translate_legacy(["--query", "Q?", "--retrieval-mode", "bm25", "--index-type", "flat"]) == [
        "ask",
        "Q?",
        "--mode",
        "bm25",
        "--index-type",
        "flat",
    ]
    assert shim.translate_legacy(["--eval-medqa", "--num-eval-samples", "7"]) == ["eval-medqa", "--limit", "7"]
    assert shim.translate_legacy([]) == ["ask", cli.DEFAULT_QUERY]
    assert shim.translate_legacy(["--query", "Q", "--abstain-low-confidence", "--rebuild-index"]) == [
        "ask",
        "Q",
        "--rebuild-index",
    ]
    with pytest.raises(ValueError, match="--encoder"):
        shim.translate_legacy(["--onnx-path", "x.onnx"])


def test_CLI_004_shim_forwards_to_cli(shim: ModuleType, monkeypatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(shim, "cli_main", lambda argv: seen.append(list(argv)) or 0)
    assert shim.main(["--eval-medqa", "--num-eval-samples", "3"]) == 0
    assert shim.main(["info"]) == 0
    assert shim.main(["ask", "Q", "--json"]) == 0
    assert shim.main(["A bare question"]) == 0
    assert seen == [["eval-medqa", "--limit", "3"], ["info"], ["ask", "Q", "--json"], ["A bare question"]]


def test_CLI_004_shim_query_runs_end_to_end(shim: ModuleType, croot: Path, capsys) -> None:
    assert shim.main(["--query", INT8_QUERY, "--no-generate", "--abstain-low-confidence"]) == 0
    out = capsys.readouterr().out
    assert "[1] Score" in out and cli.DISCLAIMER in out
    assert shim.main(["--student-hf", "some/dir"]) == 2
    assert "--encoder" in capsys.readouterr().err
    assert shim.main(["--bogus-flag"]) == 2
    # --eval-medqa reaches eval-medqa: the temp root has no train split -> runtime failure naming the download
    assert shim.main(["--eval-medqa", "--num-eval-samples", "2"]) == 1
    assert "download_medqa.py" in capsys.readouterr().err


def test_CLI_004_shim_subprocess_query(copied_root: Path, tmp_path: Path) -> None:
    proc = _run(
        [str(REPO / "rag_pipeline.py"), "--query", INT8_QUERY, "--no-generate", "--json"],
        cwd=tmp_path,
        env=_env(copied_root),
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["query"] == INT8_QUERY


# ------------------------------------------------------------------------------------------------ CLI-005
@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["ask"],
        ["ask", "q", "--mode", "fuzzy"],
        ["ask", "q", "--top-k", "0"],
        ["ask", "q", "--encoder", "nope"],
        ["eval-medqa", "--limit", "-1"],
        ["eval-medqa", "--eval-split", "train"],
        ["bogus-option-only", "--nope"],
        ["--nope"],
    ],
)
def test_CLI_005_usage_errors_exit_2(argv: list[str], croot: Path, capsys) -> None:
    assert cli.main(argv) == 2
    assert "error" in capsys.readouterr().err


def test_CLI_005_val_half_requires_eval_split_val(croot: Path, capsys) -> None:
    assert cli.main(["eval-medqa", "--corpus-split", "val-half", "--eval-split", "test"]) == 2
    assert "only allowed with --eval-split val" in capsys.readouterr().err


def test_CLI_005_custom_corpus_missing_file_is_usage_error(croot: Path, tmp_path: Path, capsys) -> None:
    assert cli.main(["ask", "q", "--no-generate", "--corpus", str(tmp_path / "missing.txt")]) == 2


def _examples(n: int, prefix: str) -> list:
    return [
        data_mod.MedQAExample(
            question=f"{prefix} question number {i} about drug {i}?",
            answer=f"Drug{i}",
            answer_idx="A",
            options=(("A", f"Drug{i}"), ("B", "Placebo"), ("C", "Saline"), ("D", "Vitamin"), ("E", "Water")),
        )
        for i in range(n)
    ]


def _no_pipeline(*a, **k):
    raise AssertionError("the pipeline must not be loaded before the leakage check")


def test_CLI_005_overlap_is_refused_with_leakage_error(croot: Path, monkeypatch, capsys) -> None:
    corpus = _examples(6, "train")
    evaluation = _examples(4, "test") + [corpus[2]]  # one shared question

    def fake_load(split, paths=None, limit=None):
        return list(corpus if split == "train" else evaluation)

    monkeypatch.setattr(data_mod, "load_medqa_split", fake_load)
    monkeypatch.setattr(cli, "_load_pipeline", _no_pipeline)
    assert cli.main(["eval-medqa", "--configs", "quick"]) == 1
    err = capsys.readouterr().err
    assert "LeakageError" in err and "Leakage: 1 of 5 eval question(s)" in err and "Evaluation refused" in err
    assert "Traceback" not in err


def test_CLI_005_debug_shows_traceback(croot: Path, monkeypatch, capsys) -> None:
    corpus = _examples(3, "x")
    monkeypatch.setattr(data_mod, "load_medqa_split", lambda split, paths=None, limit=None: list(corpus))
    monkeypatch.setattr(cli, "_load_pipeline", _no_pipeline)
    assert cli.main(["eval-medqa", "--debug"]) == 1
    err = capsys.readouterr().err
    assert "Traceback" in err and "LeakageError" in err


def _fake_loader(fake_encoder, generator, reranker=None):
    from harness_lm.config import RetrievalSettings
    from harness_lm.pipeline import RAGPipeline

    calls: list[dict] = []

    def load(variant_key, *, settings, load_reranker, load_generator, paths):
        calls.append({"variant": variant_key, "load_reranker": load_reranker, "load_generator": load_generator})
        pipe = RAGPipeline(fake_encoder, RetrievalSettings(index_type="flat"), reranker=reranker, generator=generator)
        return pipe, ([] if reranker is not None else ["Cross-encoder re-ranker unavailable (offline)"])

    return load, calls


def test_CLI_005_val_half_with_val_runs_and_writes_results(
    croot: Path, tmp_path: Path, monkeypatch, capsys, fake_encoder, fake_generator
) -> None:
    load, calls = _fake_loader(fake_encoder, fake_generator)
    monkeypatch.setattr(cli, "_load_pipeline", load)
    out_path = tmp_path / "eval.json"
    argv = ["eval-medqa", "--eval-split", "val", "--corpus-split", "val-half", "--limit", "6", "--seed", "1"]
    rc = cli.main([*argv, "--output", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert calls and calls[0]["load_reranker"] is True and calls[0]["load_generator"] is True
    assert "skipping hybrid_top10_rerank3" in captured.err  # reranker unavailable -> config skipped
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["schema"] == "harness-lm.results.v1" and "provenance" in doc
    assert doc["eval_split"] == "val" and doc["corpus_split"] == "val-half" and doc["n"] == 6
    assert doc["seed"] == 1 and doc["limit"] == 6
    assert doc["leakage_check"]["overlap"] == 0
    val = data_mod.load_medqa_split("val")
    half, _ = data_mod.hash_split(val, 0.5)
    assert doc["leakage_check"]["corpus_questions"] == len({e.key for e in half})
    assert set(doc["configs"]) == {"hybrid_top3", "semantic_top3"}
    assert "hybrid_top3" in doc["paired_vs_closed_book"] and "closed_book" in doc
    out = captured.out
    assert "accuracy" in out and "95% CI" in out and "parse fail" in out and "McNemar p" in out
    assert "closed_book" in out and "hybrid_top3" in out


def test_CLI_005_reranker_config_kept_when_reranker_loads(
    croot: Path, tmp_path: Path, monkeypatch, capsys, fake_encoder, fake_generator, fake_reranker
) -> None:
    load, _ = _fake_loader(fake_encoder, fake_generator, reranker=fake_reranker)
    monkeypatch.setattr(cli, "_load_pipeline", load)
    out_path = tmp_path / "eval.json"
    argv = ["eval-medqa", "--eval-split", "val", "--corpus-split", "val-half", "--limit", "3", "--no-closed-book"]
    assert cli.main([*argv, "--output", str(out_path)]) == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(doc["configs"]) == {"hybrid_top3", "semantic_top3", "hybrid_top10_rerank3"}
    assert "closed_book" not in doc and fake_reranker.calls


def test_CLI_005_eval_without_generator_exits_1(croot: Path, monkeypatch, capsys, fake_encoder) -> None:
    load, _ = _fake_loader(fake_encoder, None)
    monkeypatch.setattr(cli, "_load_pipeline", load)
    rc = cli.main(["eval-medqa", "--eval-split", "val", "--corpus-split", "val-half", "--configs", "quick"])
    assert rc == 1
    assert "download_model.py" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ CLI-006
class _FakeFile:
    def __init__(self, content: bytes = b"GGUF\x03\x00\x00\x00payload", fail: bool = False) -> None:
        self.content, self.fail = content, fail
        self.calls: list[dict] = []

    def __call__(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise OSError("network unreachable")
        path = Path(kw["local_dir"]) / kw["filename"]
        path.write_bytes(self.content)
        return str(path)


class _FakeSnapshot:
    def __init__(self, files: tuple[str, ...] = ("config.json", "tokenizer.json", "model.safetensors")) -> None:
        self.files = files
        self.calls: list[dict] = []

    def __call__(self, **kw):
        self.calls.append(kw)
        for name in self.files:
            (Path(kw["local_dir"]) / name).write_bytes(b"{}")
        return kw["local_dir"]


def test_CLI_006_downloads_verifies_and_is_idempotent(tmp_root: Path, dl: ModuleType, capsys) -> None:
    from harness_lm.config import PHI2_FILENAME, PHI2_REPO_ID, Paths

    fake = _FakeFile()
    assert dl.main([], file_downloader=fake) == 0
    target = Paths().phi2_gguf
    assert target.is_file() and target.read_bytes().startswith(b"GGUF")
    assert fake.calls == [{"repo_id": PHI2_REPO_ID, "filename": PHI2_FILENAME, "local_dir": str(Paths().models_dir)}]
    assert "local_dir_use_symlinks" not in fake.calls[0]
    assert dl.main([], file_downloader=fake) == 0  # second run: valid file present -> no download
    assert len(fake.calls) == 1 and "already present" in capsys.readouterr().out
    assert dl.main(["--force"], file_downloader=fake) == 0
    assert len(fake.calls) == 2


def test_CLI_006_invalid_existing_file_is_redownloaded(tmp_root: Path, dl: ModuleType) -> None:
    from harness_lm.config import Paths

    target = Paths().phi2_gguf
    target.write_bytes(b"<html>error page</html>")
    fake = _FakeFile()
    assert dl.main([], file_downloader=fake) == 0
    assert len(fake.calls) == 1 and target.read_bytes().startswith(b"GGUF")


def test_CLI_006_bad_magic_after_download_exits_1(tmp_root: Path, dl: ModuleType, capsys) -> None:
    from harness_lm.config import Paths

    assert dl.main([], file_downloader=_FakeFile(content=b"NOTGGUF")) == 1
    assert "GGUF magic" in capsys.readouterr().err
    assert not Paths().phi2_gguf.exists()


def test_CLI_006_download_failure_exits_1(tmp_root: Path, dl: ModuleType, capsys) -> None:
    assert dl.main([], file_downloader=_FakeFile(fail=True)) == 1
    assert "network unreachable" in capsys.readouterr().err


def test_CLI_006_reranker_local_copy(tmp_root: Path, dl: ModuleType, capsys) -> None:
    from harness_lm.config import RERANKER_MODEL, Paths

    snap = _FakeSnapshot()
    assert dl.main(["--reranker"], file_downloader=_FakeFile(), snapshot_downloader=snap) == 0
    local = Paths().reranker_local_dir
    assert (local / "config.json").is_file() and (local / "model.safetensors").is_file()
    assert snap.calls[0]["repo_id"] == RERANKER_MODEL
    assert snap.calls[0]["local_dir"] == str(local.with_name(local.name + ".partial"))  # swapped in when complete
    assert not local.with_name(local.name + ".partial").exists()
    patterns = snap.calls[0]["allow_patterns"]
    assert "config.json" in patterns and "*.safetensors" in patterns and "tokenizer.json" in patterns
    assert dl.main(["--reranker", "--skip-phi2"], snapshot_downloader=snap) == 0
    assert len(snap.calls) == 1  # already complete -> skipped
    from harness_lm.rerank import resolve_reranker_model

    assert resolve_reranker_model(paths=Paths()) == str(local)


def test_CLI_006_incomplete_reranker_download_exits_1(tmp_root: Path, dl: ModuleType, capsys) -> None:
    from harness_lm.config import Paths

    snap = _FakeSnapshot(files=("config.json",))
    assert dl.main(["--reranker", "--skip-phi2"], snapshot_downloader=snap) == 1
    assert "incomplete" in capsys.readouterr().err
    local = Paths().reranker_local_dir
    assert not local.exists() and not local.with_name(local.name + ".partial").exists()


def test_CLI_006_failed_reranker_download_leaves_nothing_and_partial_dir_is_ignored(
    tmp_root: Path, dl: ModuleType, capsys
) -> None:
    from harness_lm.config import RERANKER_MODEL, Paths
    from harness_lm.rerank import resolve_reranker_model

    def boom(**kw):
        (Path(kw["local_dir"]) / "config.json").write_bytes(b"{}")
        raise OSError("proxy refused")

    assert dl.main(["--reranker", "--skip-phi2"], snapshot_downloader=boom) == 1
    assert "proxy refused" in capsys.readouterr().err
    local = Paths().reranker_local_dir
    assert not local.exists()
    # a folder left behind by older versions / manual copies is ignored unless complete
    local.mkdir(parents=True)
    (local / "config.json").write_bytes(b"{}")
    assert resolve_reranker_model(paths=Paths()) == RERANKER_MODEL
    assert cli.main(["info"]) == 0
    assert "INCOMPLETE" in capsys.readouterr().out


def test_CLI_006_help_subprocess(tmp_path: Path) -> None:
    proc = _run([str(REPO / "scripts" / "download_model.py"), "--help"], cwd=tmp_path, env=_env(), timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "--reranker" in proc.stdout


# ------------------------------------------------------------------------------------------------ CLI-007
def test_CLI_007_check_gpu_reports_cuda(tmp_path: Path) -> None:
    proc = _run([str(REPO / "scripts" / "check_gpu.py")], cwd=tmp_path, env=_env(), timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "CUDA" in proc.stdout
    assert "CUDA available:" in proc.stdout
