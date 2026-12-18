"""Tests for harness_lm.offline (offline env policy + socket guard) and the offline integration checks.

OFL-001/002 belong to area `offline`; OFL-003..006 are cross-cutting `integration` features verified after the
entry points (cli, app, local_api, hybrid_retriever, rag_orchestrator) exist.
"""

from __future__ import annotations

import importlib
import os
import re
import socket
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from harness_lm import config, offline
from harness_lm.errors import ErrorCode, OfflineViolationError

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOCKED_IP = "203.0.113.1"  # TEST-NET-3 (RFC 5737): never routable, so a leak cannot reach anything


@pytest.fixture
def clean_offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*config.OFFLINE_ENV_DEFAULTS, "HARNESS_LM_ALLOW_NETWORK", "HARNESS_LM_SOCKET_GUARD"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def guard_off():
    offline.disable_socket_guard()
    yield
    offline.disable_socket_guard()


# ------------------------------------------------------------------------------------------------ OFL-001
def test_OFL_001_apply_sets_every_default(clean_offline_env) -> None:
    assert not offline.offline_env_active()
    result = offline.apply_offline_env()
    assert result == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }
    for name, value in config.OFFLINE_ENV_DEFAULTS.items():
        assert os.environ[name] == value
    assert offline.offline_env_active()


def test_OFL_001_setdefault_semantics_user_value_wins(clean_offline_env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "true")
    result = offline.apply_offline_env()
    assert os.environ["HF_HUB_OFFLINE"] == "0" and result["HF_HUB_OFFLINE"] == "0"
    assert os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "true"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    # the user explicitly turned the hub back online -> not "offline active"
    assert not offline.offline_env_active()


def test_OFL_001_allow_network_opt_out(clean_offline_env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS_LM_ALLOW_NETWORK", "1")
    assert offline.apply_offline_env() == {}
    for name in config.OFFLINE_ENV_DEFAULTS:
        assert name not in os.environ
    assert not offline.offline_env_active()
    # any other value does not opt out
    monkeypatch.setenv("HARNESS_LM_ALLOW_NETWORK", "true")
    offline.apply_offline_env()
    assert offline.offline_env_active()


def test_OFL_001_explicit_enabled_argument(clean_offline_env, monkeypatch: pytest.MonkeyPatch) -> None:
    assert offline.apply_offline_env(enabled=False) == {}
    assert not offline.offline_env_active()
    monkeypatch.setenv("HARNESS_LM_ALLOW_NETWORK", "1")
    offline.apply_offline_env(enabled=True)  # an explicit True wins over the env opt-out
    assert offline.offline_env_active()


def test_OFL_001_idempotent(clean_offline_env) -> None:
    first = offline.apply_offline_env()
    snapshot = dict(os.environ)
    second = offline.apply_offline_env()
    assert first == second
    assert dict(os.environ) == snapshot


def test_OFL_001_offline_env_active_needs_both_flags(clean_offline_env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert not offline.offline_env_active()
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    assert offline.offline_env_active()
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "true")
    assert not offline.offline_env_active()


# ------------------------------------------------------------------------------------------------ OFL-002
def _originals() -> dict[str, object]:
    return {
        "connect": socket.socket.connect,
        "connect_ex": socket.socket.connect_ex,
        "sendto": socket.socket.sendto,
        "sendmsg": getattr(socket.socket, "sendmsg", None),
        "create_connection": socket.create_connection,
        "getaddrinfo": socket.getaddrinfo,
        "gethostbyname": socket.gethostbyname,
        "gethostbyname_ex": socket.gethostbyname_ex,
    }


def _assert_blocked(fn, *args) -> OfflineViolationError:
    with pytest.raises(OfflineViolationError) as excinfo:
        fn(*args)
    err = excinfo.value
    assert err.code == ErrorCode.OFFLINE_POLICY_VIOLATION
    assert err.component == "offline" and err.recoverable is False
    return err


def test_OFL_002_blocks_every_patched_entry_point(guard_off) -> None:
    offline.enable_socket_guard()
    assert offline.socket_guard_active()
    _assert_blocked(socket.create_connection, (BLOCKED_IP, 80))
    _assert_blocked(socket.getaddrinfo, "example.com", 443)
    _assert_blocked(socket.getaddrinfo, BLOCKED_IP, 443)
    _assert_blocked(socket.gethostbyname, "huggingface.co")
    _assert_blocked(socket.gethostbyname_ex, "huggingface.co")
    tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        err = _assert_blocked(tcp.connect, (BLOCKED_IP, 80))
        assert BLOCKED_IP in str(err) and err.details["operation"] == "socket.connect"
        _assert_blocked(tcp.connect_ex, (BLOCKED_IP, 80))
        _assert_blocked(udp.sendto, b"x", (BLOCKED_IP, 53))
        _assert_blocked(udp.sendto, b"x", 0, (BLOCKED_IP, 53))  # flags form
        if hasattr(udp, "sendmsg"):
            _assert_blocked(udp.sendmsg, [b"x"], [], 0, (BLOCKED_IP, 53))
    finally:
        tcp.close()
        udp.close()
    with pytest.raises(OfflineViolationError):  # IPv6 public address
        socket.create_connection(("2001:db8::1", 80))


def test_OFL_002_allows_loopback(guard_off) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    port = server.getsockname()[1]
    accepted: list[socket.socket] = []

    def accept_all() -> None:
        for _ in range(3):
            try:
                conn, _ = server.accept()
            except OSError:
                return
            accepted.append(conn)

    t = threading.Thread(target=accept_all, daemon=True)
    t.start()
    try:
        with offline.socket_guard():
            for host in ("127.0.0.1", "localhost"):
                with socket.create_connection((host, port), timeout=5):
                    pass
            c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            c.settimeout(5)
            try:
                assert c.connect_ex(("127.0.0.1", port)) == 0
            finally:
                c.close()
            assert socket.getaddrinfo("localhost", port)
            assert socket.gethostbyname("localhost").startswith("127.")
            u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                u.sendto(b"ping", ("127.0.0.1", port))
            finally:
                u.close()
        t.join(timeout=10)  # every connection completed the handshake; wait until all three were accepted
    finally:
        server.close()
        t.join(timeout=5)
        for conn in accepted:
            conn.close()
    assert len(accepted) == 3


def test_OFL_002_loopback_classification() -> None:
    for host in ("127.0.0.1", "127.8.9.10", "::1", "[::1]", "localhost", "LOCALHOST", "::ffff:127.0.0.1", None, ""):
        assert offline.is_loopback_host(host), host
    for host in (BLOCKED_IP, "8.8.8.8", "example.com", "huggingface.co", "2001:db8::1", "10.0.0.1", 12345):
        assert not offline.is_loopback_host(host), host
    assert offline.is_loopback_host(b"localhost")


def test_OFL_002_ipv6_loopback_allowed(guard_off) -> None:
    if not socket.has_ipv6:
        pytest.fail("IPv6 support is required for this check")  # never a silent skip
    try:
        server = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        server.bind(("::1", 0))
    except OSError as exc:  # IPv6 disabled on this host: classification is still covered above
        assert offline.is_loopback_host("::1"), exc
        return
    server.listen(1)
    port = server.getsockname()[1]
    try:
        with offline.socket_guard():
            c = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            c.settimeout(5)
            try:
                c.connect(("::1", port))
            finally:
                c.close()
    finally:
        server.close()


def test_OFL_002_af_unix_allowed(guard_off, tmp_path: Path) -> None:
    af_unix = getattr(socket, "AF_UNIX", None)
    with offline.socket_guard():
        if af_unix is None:  # very old Windows builds: AF_UNIX absent -> the code path cannot occur
            assert not hasattr(socket, "AF_UNIX")
            return
        path = str(tmp_path / "s.sock")
        try:
            server = socket.socket(af_unix, socket.SOCK_STREAM)
            server.bind(path)
        except OSError as exc:  # AF_UNIX not supported by this kernel/filesystem
            assert "OfflineViolation" not in type(exc).__name__
            return
        server.listen(1)
        try:
            c = socket.socket(af_unix, socket.SOCK_STREAM)
            try:
                c.connect(path)  # a filesystem path is never blocked
            finally:
                c.close()
        finally:
            server.close()


def test_OFL_002_disable_restores_exact_originals(guard_off) -> None:
    before = _originals()
    had_connect_in_dict = "connect" in vars(socket.socket)
    offline.enable_socket_guard()
    patched = _originals()
    for name in before:
        if before[name] is not None:
            assert patched[name] is not before[name], name
    offline.enable_socket_guard()  # idempotent: no double wrapping
    assert _originals() == patched
    offline.disable_socket_guard()
    after = _originals()
    for name, original in before.items():
        assert after[name] is original, name
    assert ("connect" in vars(socket.socket)) == had_connect_in_dict
    assert not offline.socket_guard_active()
    offline.disable_socket_guard()  # idempotent
    assert _originals() == after


def test_OFL_002_context_manager_nests(guard_off) -> None:
    before = _originals()
    with offline.socket_guard():
        with offline.socket_guard():
            assert offline.socket_guard_active()
        assert offline.socket_guard_active()  # inner exit keeps the outer guard
        with pytest.raises(OfflineViolationError):
            socket.create_connection((BLOCKED_IP, 80))
    assert not offline.socket_guard_active()
    assert _originals() == before
    # a guard enabled outside the context survives the context
    offline.enable_socket_guard()
    with offline.socket_guard():
        pass
    assert offline.socket_guard_active()
    offline.disable_socket_guard()
    # the guard is removed even when the block raises
    with pytest.raises(RuntimeError), offline.socket_guard():
        raise RuntimeError("boom")
    assert not offline.socket_guard_active()


def test_OFL_002_maybe_enable(guard_off, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARNESS_LM_SOCKET_GUARD", raising=False)
    assert offline.maybe_enable_socket_guard() is False
    assert not offline.socket_guard_active()
    assert offline.maybe_enable_socket_guard(config_flag=True) is True
    offline.disable_socket_guard()
    monkeypatch.setenv("HARNESS_LM_SOCKET_GUARD", "1")
    assert offline.maybe_enable_socket_guard() is True
    assert offline.socket_guard_active()


def test_OFL_002_violation_is_a_harness_error() -> None:
    err = OfflineViolationError("x", component="offline", details={"host": BLOCKED_IP}, recoverable=False)
    assert isinstance(err, RuntimeError)
    assert err.to_dict() == {
        "code": "OFFLINE_POLICY_VIOLATION",
        "message": "x",
        "component": "offline",
        "recoverable": False,
        "details": {"host": BLOCKED_IP},
    }


def test_OFL_002_harness_offline_guard_reexports(guard_off) -> None:
    sys.path.insert(0, str(REPO_ROOT))
    try:
        guard = importlib.import_module("harness.offline_guard")
    finally:
        sys.path.remove(str(REPO_ROOT))
    assert guard.enable_offline_guard is offline.enable_socket_guard
    assert guard.disable_offline_guard is offline.disable_socket_guard
    assert guard.offline_guard_context is offline.socket_guard
    assert guard.OfflineViolationError is OfflineViolationError
    with guard.offline_guard_context(), pytest.raises(guard.OfflineViolationError):
        socket.create_connection((BLOCKED_IP, 80))
    assert not offline.socket_guard_active()


def test_OFL_002_guard_in_fresh_process() -> None:
    """The guard works in a fresh interpreter (as harness/verify_local.py uses it) and blocks DNS lookups."""
    code = (
        "import socket, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from harness.offline_guard import enable_offline_guard, OfflineViolationError\n"
        "enable_offline_guard()\n"
        "try:\n"
        "    socket.getaddrinfo('huggingface.co', 443)\n"
        "except OfflineViolationError:\n"
        "    print('BLOCKED')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "BLOCKED"


# ------------------------------------------------------------------------------------------------ OFL-003 (integration)
def _src_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in config.OFFLINE_ENV_DEFAULTS}
    env.pop("HARNESS_LM_ALLOW_NETWORK", None)
    env.pop("HARNESS_LM_SOCKET_GUARD", None)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


def test_OFL_003_cli_info_applies_offline_env_and_guard() -> None:
    code = (
        "import json, os, socket, sys\n"
        "from harness_lm import cli, offline\n"
        "from harness_lm.errors import OfflineViolationError\n"
        "rc = cli.main(['info', '--json'])\n"
        "state = {'rc': rc, 'offline': offline.offline_env_active(), 'guard': offline.socket_guard_active()}\n"
        "try:\n"
        f"    socket.create_connection(({BLOCKED_IP!r}, 80), timeout=1)\n"
        "    state['blocked'] = False\n"
        "except OfflineViolationError:\n"
        "    state['blocked'] = True\n"
        "except OSError:\n"
        "    state['blocked'] = False\n"
        "sys.stderr.write('STATE=' + json.dumps(state) + '\\n')\n"
    )
    for guard in ("0", "1"):
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            env=_src_env(HARNESS_LM_SOCKET_GUARD=guard),
            cwd=REPO_ROOT,
        )
        m = re.search(r"STATE=(\{.*\})", r.stderr)
        assert m, r.stdout + r.stderr
        import json

        state = json.loads(m.group(1))
        assert state["rc"] == 0, r.stdout + r.stderr
        assert state["offline"] is True
        assert re.search(r"offline", r.stdout, re.I)
        assert state["guard"] is (guard == "1")
        if guard == "1":
            assert state["blocked"] is True


def test_OFL_003_app_and_api_call_the_same_helpers() -> None:
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    api_src = (REPO_ROOT / "src" / "harness_lm" / "local_api" / "app.py").read_text(encoding="utf-8")
    cli_src = (REPO_ROOT / "src" / "harness_lm" / "cli.py").read_text(encoding="utf-8")
    for name, src in (("app.py", app_src), ("local_api/app.py", api_src), ("cli.py", cli_src)):
        assert "apply_offline_env" in src, name
        assert "maybe_enable_socket_guard" in src, name
    # app.py applies the env before importing streamlit or any heavy module
    first_apply = app_src.index("apply_offline_env(")
    for heavy in ("import streamlit", "from harness_lm.rag_orchestrator", "import torch"):
        if heavy in app_src:
            assert app_src.index(heavy) > first_apply, heavy


# ------------------------------------------------------------------------------------------------ OFL-004 (integration)
RUNTIME_FILES = [p for p in (REPO_ROOT / "src" / "harness_lm").rglob("*.py") if p.name != "training.py"] + [
    REPO_ROOT / "app.py"
]
HF_LOAD = re.compile(r"(?:\.from_pretrained|\bCrossEncoder|\bSentenceTransformer)\(")


def _call_args(text: str, start: int) -> str:
    depth, i = 1, start
    while i < len(text) and depth:
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        i += 1
    return text[start:i]


def test_OFL_004_runtime_sources_are_offline_only() -> None:
    net_import = re.compile(
        r"^\s*(?:import|from)\s+(requests|httpx|urllib3|aiohttp|urllib\.request|http\.client)\b", re.M
    )
    url = re.compile(r"""["'][^"'\n]*https?://(?!(?:127\.0\.0\.1|localhost)[:/"'])""")
    problems = []
    for path in RUNTIME_FILES:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for m in HF_LOAD.finditer(text):
            if "local_files_only=True" not in _call_args(text, m.end()):
                problems.append(f"{rel}: HF load without local_files_only=True")
        if net_import.search(text):
            problems.append(f"{rel}: network client import")
        if rel != "src/harness_lm/config.py" and url.search(text):
            problems.append(f"{rel}: remote URL literal")
    assert problems == []


def test_OFL_004_cross_encoder_is_local_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple, dict]] = []

    class FakeCrossEncoder:
        def __init__(self, *args, **kwargs) -> None:
            calls.append((args, kwargs))

        def predict(self, pairs, **kwargs):
            return [float(len(p[1])) for p in pairs]

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    from harness_lm.config import Paths
    from harness_lm.rerank import CrossEncoderReranker

    paths = Paths(root=tmp_path)
    rr = CrossEncoderReranker(paths=paths)
    rr.score("q", ["a", "bbb"])
    args, kwargs = calls[-1]
    assert kwargs.get("local_files_only") is True
    assert config.RERANKER_MODEL in (list(args) + [kwargs.get("model_name"), kwargs.get("model_name_or_path")])
    paths.reranker_local_dir.mkdir(parents=True)
    for fname in ("config.json", "tokenizer.json", "model.safetensors"):
        (paths.reranker_local_dir / fname).write_bytes(b"{}")
    rr = CrossEncoderReranker(paths=paths)
    rr.score("q", ["a"])
    args, kwargs = calls[-1]
    assert kwargs.get("local_files_only") is True
    used = [str(a) for a in args] + [str(kwargs.get("model_name", "")), str(kwargs.get("model_name_or_path", ""))]
    assert str(paths.reranker_local_dir) in used


def test_OFL_004_reranker_dir_is_the_only_verifying_path() -> None:
    src = REPO_ROOT / "src" / "harness_lm"
    verifiers = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in src.rglob("*.py")
        if "reranker_local_dir" in p.read_text(encoding="utf-8") and ".verifier" in p.read_text(encoding="utf-8")
    ]
    assert verifiers in ([], ["src/harness_lm/offline_asset_manager/manager.py"])
    manager = (src / "offline_asset_manager" / "manager.py").read_text(encoding="utf-8")
    assert "def reranker_dir" in manager


# ------------------------------------------------------------------------------------------------ OFL-005 (integration)
def test_OFL_005_retrieval_surfaces_run_under_the_guard(tmp_root: Path, capsys, guard_off) -> None:
    from harness_lm import cli
    from harness_lm.config import Paths
    from harness_lm.contracts import RetrieveRequest
    from harness_lm.hybrid_retriever import HybridRetriever
    from harness_lm.offline_asset_manager import OfflineAssetManager
    from harness_lm.rag_orchestrator import RagOrchestrator

    paths = Paths(root=tmp_root)
    with offline.socket_guard():
        rc = cli.main(["ask", "chest pain radiating to the left arm", "--no-generate"])
        out = capsys.readouterr()
        assert rc == 0, out.err
        assert "medqa-memory-demo" in out.out + out.err
        assets = OfflineAssetManager.from_config(paths=paths)
        retriever = HybridRetriever(assets)
        resp = retriever.retrieve(RetrieveRequest(query="chest pain radiating to the left arm"))
        assert resp.corpus == config.CORPUS_MEDQA_MEMORY_DEMO and resp.passages
        retriever.close()
        orc = RagOrchestrator.from_config(load_llm=False, paths=paths)
        health = orc.health()
        assert health.mode == "retrieval_only"
        orc.close()
        assert offline.socket_guard_active()


# ------------------------------------------------------------------------------------------------ OFL-006 (integration)
def test_OFL_006_streamlit_config_is_loopback_and_private() -> None:
    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover
        import tomli as tomllib
    cfg = tomllib.loads((REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["address"] == "127.0.0.1"
    assert cfg["server"]["headless"] is True
    assert cfg["server"]["fileWatcherType"] == "none"
    assert cfg["browser"]["gatherUsageStats"] is False
    assert cfg["browser"]["serverAddress"] == "localhost"


def test_OFL_006_no_remote_urls_in_app_and_ui() -> None:
    url = re.compile(r"https?://(?!(?:127\.0\.0\.1|localhost)[:/\"'])", re.I)
    for rel in ("app.py", "src/harness_lm/ui.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert not url.search(text), rel
        assert "@import" not in text and "fonts.googleapis" not in text, rel
