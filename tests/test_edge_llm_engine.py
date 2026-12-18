"""Tests for harness_lm.edge_llm_engine (ENG-001..ENG-006) against the shared fake `llama_cpp` (tests/conftest.py).

Every test is CPU-only and fast: the fake streams scripted pieces and lets a test block/slow the worker
(`on_piece`, `piece_delay_s`) to exercise the lock / queue / cancel / timeout paths deterministically.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import SPECIAL_TOKENS, fake_count_tokens, write_fake_gguf

from harness_lm import generation
from harness_lm.config import LLAMA_CPP_WHEEL_INDEX, GenerationSettings, Paths
from harness_lm.edge_llm_engine import EdgeLLMEngine, GenerationStats, LlamaCppGenerator
from harness_lm.errors import (
    AssetError,
    ConfigError,
    ContextOverflowError,
    ErrorCode,
    GenerationError,
    GenerationTimeoutError,
    GeneratorUnavailableError,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STOP = ["\n\n", "Instruct:"]


@pytest.fixture
def gguf_path(tmp_path: Path) -> Path:
    return write_fake_gguf(tmp_path / "models" / "fake.Q4_K_M.gguf")


def make_engine(path: Path, **kwargs: Any) -> EdgeLLMEngine:
    defaults: dict[str, Any] = {"n_ctx": 512, "n_threads": 2, "timeout_s": 5.0, "lock_wait_timeout_s": 5.0}
    defaults.update(kwargs)
    return EdgeLLMEngine(path, **defaults)


def wait_until(cond: Callable[[], bool], timeout: float = 2.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


class Gate:
    """`on_piece` hook that blocks the FIRST completion at piece `at` until `release()` (later calls run freely)."""

    def __init__(self, at: int = 1) -> None:
        self.at = at
        self.reached = threading.Event()
        self.opened = threading.Event()
        self._armed = True

    def __call__(self, index: int, piece: str) -> None:
        if self._armed and index == self.at:
            self._armed = False
            self.reached.set()
            self.opened.wait(10.0)

    def release(self) -> None:
        self.opened.set()


def run_in_thread(fn: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    return t, box


def completions(fake: Any) -> list[tuple]:
    return [e for e in fake.events if e[0] == "completion"]


def resets(fake: Any) -> list[tuple]:
    return [e for e in fake.events if e[0] == "reset"]


# ------------------------------------------------------------------------------------------------ ENG-001
def test_ENG_001_llama_constructor_kwargs_and_no_temperature(gguf_path: Path, fake_llama_cpp) -> None:
    engine = EdgeLLMEngine(
        gguf_path, model_id="qwen_med", template="chatml", n_ctx=1024, n_threads=3, n_gpu_layers=4, n_batch=128,
        seed=9, use_mmap=False, mcq_style="rationale", mcq_max_tokens=256,
    )  # fmt: skip
    (llm,) = fake_llama_cpp.instances
    assert llm.init_kwargs == {
        "model_path": str(gguf_path),
        "n_ctx": 1024,
        "n_threads": 3,
        "n_gpu_layers": 4,
        "n_batch": 128,
        "seed": 9,
        "use_mmap": False,
        "verbose": False,
    }
    assert "temperature" not in llm.init_kwargs
    assert isinstance(llm.init_kwargs["model_path"], str)
    assert (engine.model_id, engine.template, engine.n_ctx, engine.seed) == ("qwen_med", "chatml", 1024, 9)
    assert (engine.mcq_style, engine.mcq_max_tokens) == ("rationale", 256)
    assert engine.load_ms >= 0.0
    assert isinstance(engine, generation.Generator)


def test_ENG_001_defaults_and_resolved_threads(gguf_path: Path, fake_llama_cpp, monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_LM_N_THREADS", "5")
    engine = EdgeLLMEngine(gguf_path)
    kwargs = fake_llama_cpp.instances[-1].init_kwargs
    assert (kwargs["n_ctx"], kwargs["n_threads"], kwargs["n_gpu_layers"], kwargs["n_batch"]) == (2048, 5, 0, 512)
    assert (kwargs["seed"], kwargs["use_mmap"]) == (42, True)
    assert (engine.model_id, engine.template, engine.mcq_style, engine.mcq_max_tokens) == ("phi2", "phi2", "letter", 16)
    assert engine.last_stats is None


@pytest.mark.parametrize(
    ("model_id", "command"),
    [
        ("phi2", "python scripts/download_model.py"),
        ("tinyllama", "python scripts/download_model.py --tinyllama"),
        ("qwen_med", "python scripts/export_qwen_gguf.py"),
    ],
)
def test_ENG_001_missing_model_raises_asset_error_naming_command(
    tmp_path: Path, fake_llama_cpp, model_id: str, command: str
) -> None:
    missing = tmp_path / "models" / "absent.gguf"
    with pytest.raises(AssetError) as info:
        EdgeLLMEngine(missing, model_id=model_id)
    err = info.value
    assert isinstance(err, FileNotFoundError)
    assert err.code is ErrorCode.ASSET_MISSING
    assert command in str(err) and str(missing) in str(err)
    assert fake_llama_cpp.instances == []


def test_ENG_001_dll_load_failure_is_generator_unavailable(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.init_error = OSError("[WinError 126] The specified module could not be found: llama.dll")
    with pytest.raises(GeneratorUnavailableError) as info:
        EdgeLLMEngine(gguf_path)
    assert isinstance(info.value, RuntimeError)
    assert info.value.code is ErrorCode.ENGINE_NOT_READY
    assert "llama-cpp-python" in str(info.value) and LLAMA_CPP_WHEEL_INDEX in str(info.value)


def test_ENG_001_import_failures_are_generator_unavailable(gguf_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", None)  # `import llama_cpp` -> ImportError
    with pytest.raises(GeneratorUnavailableError, match="llama-cpp-python"):
        EdgeLLMEngine(gguf_path)


def test_ENG_001_corrupt_gguf_is_generator_unavailable(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.init_error = ValueError("Failed to load model from file")
    with pytest.raises(GeneratorUnavailableError, match="Failed to load model"):
        EdgeLLMEngine(gguf_path)


def test_ENG_001_invalid_settings_rejected(gguf_path: Path, fake_llama_cpp) -> None:
    with pytest.raises(ConfigError):
        EdgeLLMEngine(gguf_path, template="llama3")
    with pytest.raises(ConfigError):
        EdgeLLMEngine(gguf_path, mcq_style="verbose")
    with pytest.raises(ConfigError):
        EdgeLLMEngine(gguf_path, timeout_s=0)
    assert fake_llama_cpp.instances == []


# ------------------------------------------------------------------------------------------------ ENG-002
def test_ENG_002_reset_before_every_completion_inside_lock(gguf_path: Path, fake_llama_cpp, monkeypatch) -> None:
    engine = make_engine(gguf_path)
    llm = fake_llama_cpp.instances[-1]
    lock_held_at_reset: list[bool] = []
    original_reset = llm.reset

    def spy_reset() -> None:
        lock_held_at_reset.append(engine._lock.locked())
        original_reset()

    monkeypatch.setattr(llm, "reset", spy_reset)
    for _ in range(3):
        engine.generate("Instruct: q\nOutput:", max_tokens=8, temperature=0.0, stop=STOP)
    kinds = [e[0] for e in fake_llama_cpp.events if e[0] in ("reset", "completion")]
    assert kinds == ["reset", "completion"] * 3
    assert lock_held_at_reset == [True, True, True]


def test_ENG_002_per_call_sampling_and_seed(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = " B. Aspirin"
    engine = make_engine(gguf_path, seed=1234)
    llm = fake_llama_cpp.instances[-1]
    engine.generate("p1", max_tokens=16, temperature=0.0, stop=("\n",))
    engine.generate("p2", max_tokens=64, temperature=0.7, stop=STOP)
    first, second = llm.completion_calls
    assert (first["prompt"], first["max_tokens"], first["temperature"], first["stop"]) == ("p1", 16, 0.0, ["\n"])
    assert (second["max_tokens"], second["temperature"], second["stop"]) == (64, 0.7, STOP)
    assert first["seed"] == second["seed"] == 1234
    assert first["stream"] is True and first["top_p"] == 1.0


def test_ENG_002_greedy_calls_are_identical(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = lambda prompt: f" The answer is C because {len(prompt)} reasons."
    engine = make_engine(gguf_path)
    a = engine.generate("same prompt", max_tokens=32, temperature=0.0, stop=STOP)
    b = engine.generate("same prompt", max_tokens=32, temperature=0.0, stop=STOP)
    assert a == b == " The answer is C because 11 reasons."


def test_ENG_002_last_stats_fields(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = " one two three four"
    fake_llama_cpp.piece_delay_s = 0.01
    engine = make_engine(gguf_path)
    prompt = "Instruct: a b c\nOutput:"
    engine.generate(prompt, max_tokens=32, temperature=0.0, stop=STOP)
    stats = engine.last_stats
    assert isinstance(stats, GenerationStats)
    assert stats.prompt_tokens == fake_count_tokens(prompt) + 1  # + BOS
    assert stats.completion_tokens == 4
    assert stats.finish_reason == "stop"
    assert stats.lock_wait_ms >= 0.0 and stats.prompt_eval_ms > 0.0
    assert stats.ttft_ms >= stats.lock_wait_ms + stats.prompt_eval_ms - 1e-6
    assert stats.generation_ms > 0.0
    assert stats.tokens_per_s == pytest.approx(4 / (stats.generation_ms / 1000.0), rel=1e-2)

    fake_llama_cpp.piece_delay_s = 0.0
    engine.generate(prompt, max_tokens=2, temperature=0.0, stop=STOP)
    assert engine.last_stats.finish_reason == "length"
    assert engine.last_stats.completion_tokens == 2

    fake_llama_cpp.reply = " A"
    engine.generate(prompt, max_tokens=2, temperature=0.0, stop=STOP)
    assert engine.last_stats.completion_tokens == 1 and engine.last_stats.tokens_per_s == 0.0


# ------------------------------------------------------------------------------------------------ ENG-003
@pytest.mark.parametrize(
    "text",
    [
        "plain words only",
        "<|im_start|>user\nWhat is the dose?<|im_end|>\n<|im_start|>assistant\n",
        "Instruct: x <|endoftext|> Output:",
        "Unicode: café – β-blocker ≤ 5 mg",
        "",
    ],
)
def test_ENG_003_count_tokens_matches_completion_tokenisation(gguf_path: Path, fake_llama_cpp, text: str) -> None:
    engine = make_engine(gguf_path)
    llm = fake_llama_cpp.instances[-1]
    n = engine.count_tokens(text)
    assert llm.tokenize_calls[-1] == {"text": text.encode("utf-8"), "add_bos": True, "special": True}
    usage = llm.create_completion(text, max_tokens=1, stream=False)["usage"]
    assert n == usage["prompt_tokens"] == fake_count_tokens(text) + 1


def test_ENG_003_special_tokens_count_as_one(gguf_path: Path, fake_llama_cpp) -> None:
    engine = make_engine(gguf_path)
    special = sorted(SPECIAL_TOKENS)[0]
    assert engine.count_tokens(f"a {special} b") == 4  # BOS + a + special + b


def test_ENG_003_context_overflow_before_llama(gguf_path: Path, fake_llama_cpp) -> None:
    engine = make_engine(gguf_path, n_ctx=64)
    llm = fake_llama_cpp.instances[-1]
    prompt = "word " * 50  # 51 tokens with BOS
    assert engine.count_tokens(prompt) == 51
    with pytest.raises(ContextOverflowError) as info:
        engine.generate(prompt, max_tokens=14, temperature=0.0, stop=STOP)
    assert info.value.details == {"prompt_tokens": 51, "max_tokens": 14, "n_ctx": 64}
    assert llm.completion_calls == [] and llm.reset_calls == 0
    with pytest.raises(ContextOverflowError):
        list(engine.stream(prompt, max_tokens=14, temperature=0.0, stop=STOP))
    assert llm.completion_calls == []
    # exactly n_ctx fits
    engine.generate(prompt, max_tokens=13, temperature=0.0, stop=STOP)
    assert len(llm.completion_calls) == 1
    assert not engine._lock.locked()


# ------------------------------------------------------------------------------------------------ ENG-004
def test_ENG_004_stream_order_and_join_equals_generate(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = " Ceftriaxone is first line [1].\nThen azithromycin [2]."
    engine = make_engine(gguf_path)
    pieces = list(engine.stream("q", max_tokens=64, temperature=0.0, stop=["\n\n"]))
    assert pieces == [" Ceftriaxone", " is", " first", " line", " [1].", "\nThen", " azithromycin", " [2]."]
    assert "".join(pieces) == engine.generate("q", max_tokens=64, temperature=0.0, stop=["\n\n"])
    assert engine.last_stats.completion_tokens == len(pieces)


def test_ENG_004_consumer_does_not_hold_lock_between_yields(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = " alpha beta gamma"
    engine = make_engine(gguf_path)
    it = engine.stream("first", max_tokens=16, temperature=0.0, stop=STOP)
    assert next(it) == " alpha"
    # the consumer is suspended; its worker finishes and releases the lock
    assert wait_until(lambda: not engine._lock.locked() and len(completions(fake_llama_cpp)) == 1)
    t, box = run_in_thread(lambda: engine.generate("second", max_tokens=16, temperature=0.0, stop=STOP))
    t.join(2.0)
    assert not t.is_alive() and box.get("result") == " alpha beta gamma"
    assert list(it) == [" beta", " gamma"]  # the suspended consumer resumes with its own queued pieces


def test_ENG_004_closing_early_cancels_worker_and_frees_lock(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = " w" * 400
    fake_llama_cpp.piece_delay_s = 0.01
    engine = make_engine(gguf_path, n_ctx=1024)
    it = engine.stream("q", max_tokens=500, temperature=0.0, stop=STOP)
    assert next(it) == " w"
    t0 = time.perf_counter()
    it.close()
    assert wait_until(lambda: not engine._lock.locked(), timeout=1.0)
    assert time.perf_counter() - t0 < 1.0
    assert engine.last_stats.finish_reason == "cancelled"
    assert list(it) == []
    assert engine.generate("again", max_tokens=4, temperature=0.0, stop=STOP) == " w w w w"


def test_ENG_004_abandoned_iterator_is_cancelled(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = " w" * 400
    fake_llama_cpp.piece_delay_s = 0.01
    engine = make_engine(gguf_path, n_ctx=1024)
    it = engine.stream("q", max_tokens=500, temperature=0.0, stop=STOP)
    next(it)
    del it  # CPython finalises immediately; __del__ sets the cancel event
    assert wait_until(lambda: not engine._lock.locked(), timeout=1.0)


# ------------------------------------------------------------------------------------------------ ENG-005
def test_ENG_005_generation_timeout_cancels_worker(gguf_path: Path, fake_llama_cpp) -> None:
    gate = Gate(at=1)
    fake_llama_cpp.reply = " a b c"
    fake_llama_cpp.on_piece = gate
    engine = make_engine(gguf_path, timeout_s=0.3)
    with pytest.raises(GenerationTimeoutError) as info:
        engine.generate("q", max_tokens=8, temperature=0.0, stop=STOP)
    assert info.value.details["phase"] == "generate"
    assert info.value.code is ErrorCode.GENERATION_TIMEOUT
    assert engine.last_stats.finish_reason == "timeout"
    gate.release()
    assert wait_until(lambda: not engine._lock.locked())
    assert engine.generate("q", max_tokens=8, temperature=0.0, stop=STOP) == " a b c"


def test_ENG_005_lock_wait_timeout_never_generates(gguf_path: Path, fake_llama_cpp) -> None:
    gate = Gate(at=1)
    fake_llama_cpp.reply = " long running answer"
    fake_llama_cpp.on_piece = gate
    engine = make_engine(gguf_path, lock_wait_timeout_s=0.3, timeout_s=10.0)
    t, box = run_in_thread(lambda: engine.generate("long", max_tokens=8, temperature=0.0, stop=STOP))
    assert gate.reached.wait(2.0)
    t0 = time.perf_counter()
    with pytest.raises(GenerationTimeoutError) as info:
        engine.generate("queued", max_tokens=8, temperature=0.0, stop=STOP)
    assert info.value.details["phase"] == "lock_wait"
    assert time.perf_counter() - t0 < 2.0
    gate.release()
    t.join(2.0)
    assert box.get("result") == " long running answer"
    time.sleep(0.2)  # even after the lock frees, the queued call never generates
    assert len(completions(fake_llama_cpp)) == 1 and len(resets(fake_llama_cpp)) == 1
    assert [c["prompt"] for c in fake_llama_cpp.instances[-1].completion_calls] == ["long"]
    assert not engine._lock.locked()


def test_ENG_005_closed_queued_call_never_generates(gguf_path: Path, fake_llama_cpp) -> None:
    gate = Gate(at=0)
    fake_llama_cpp.reply = " x y"
    fake_llama_cpp.on_piece = gate
    engine = make_engine(gguf_path)
    t, _ = run_in_thread(lambda: engine.generate("running", max_tokens=8, temperature=0.0, stop=STOP))
    assert gate.reached.wait(2.0)
    queued = engine.stream("queued-closed", max_tokens=8, temperature=0.0, stop=STOP)
    cancel = threading.Event()
    queued_evt = engine.stream("queued-event", max_tokens=8, temperature=0.0, stop=STOP, cancel=cancel)
    # a consumer waiting in __next__ notices the cancel event promptly
    t2, box2 = run_in_thread(lambda: list(queued_evt))
    queued.close()
    cancel.set()
    t2.join(1.0)
    assert not t2.is_alive() and box2.get("result") == []
    gate.release()
    t.join(2.0)
    assert wait_until(lambda: not engine._lock.locked())
    time.sleep(0.2)
    assert [c["prompt"] for c in fake_llama_cpp.instances[-1].completion_calls] == ["running"]
    assert len(resets(fake_llama_cpp)) == 1


def test_ENG_005_worker_exception_reraised_as_generation_error(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = " a b c"
    fake_llama_cpp.raise_after = 1
    engine = make_engine(gguf_path)
    it = engine.stream("q", max_tokens=8, temperature=0.0, stop=STOP)
    assert next(it) == " a"
    with pytest.raises(GenerationError) as info:
        next(it)
    err = info.value
    assert not isinstance(err, GenerationTimeoutError)
    assert err.code is ErrorCode.GENERATION_FAILED
    assert "fake llama failure" in str(err) and "Traceback" not in str(err)
    assert engine.last_stats.finish_reason == "error"
    assert wait_until(lambda: not engine._lock.locked())
    fake_llama_cpp.raise_after = None
    assert engine.generate("q", max_tokens=8, temperature=0.0, stop=STOP) == " a b c"


def test_ENG_005_count_tokens_lock_wait_timeout(gguf_path: Path, fake_llama_cpp) -> None:
    gate = Gate(at=0)
    fake_llama_cpp.on_piece = gate
    engine = make_engine(gguf_path, lock_wait_timeout_s=0.2)
    t, _ = run_in_thread(lambda: engine.generate("q", max_tokens=8, temperature=0.0, stop=STOP))
    assert gate.reached.wait(2.0)
    with pytest.raises(GenerationTimeoutError) as info:
        engine.count_tokens("x")
    assert info.value.details["phase"] == "lock_wait"
    gate.release()
    t.join(2.0)
    assert engine.count_tokens("x") == 2


# ------------------------------------------------------------------------------------------------ ENG-006
def test_ENG_006_close_idempotent_and_disables_engine(gguf_path: Path, fake_llama_cpp) -> None:
    engine = make_engine(gguf_path)
    llm = fake_llama_cpp.instances[-1]
    engine.close()
    engine.close()
    assert llm.closed and [e[0] for e in fake_llama_cpp.events].count("close") == 1
    assert engine.closed
    with pytest.raises(GeneratorUnavailableError):
        engine.generate("q", max_tokens=4, temperature=0.0, stop=STOP)
    with pytest.raises(GeneratorUnavailableError):
        engine.count_tokens("q")
    with pytest.raises(GeneratorUnavailableError):
        engine.stream("q", max_tokens=4, temperature=0.0, stop=STOP)


def test_ENG_006_close_without_llm_close_method(gguf_path: Path, fake_llama_cpp, monkeypatch) -> None:
    monkeypatch.delattr(fake_llama_cpp.Llama.__mro__[1], "close")
    engine = make_engine(gguf_path)
    engine.close()
    assert engine.closed


def test_ENG_006_context_manager_and_close_cancels_running_stream(gguf_path: Path, fake_llama_cpp) -> None:
    fake_llama_cpp.reply = " w" * 300
    fake_llama_cpp.piece_delay_s = 0.01
    with make_engine(gguf_path, n_ctx=1024) as engine:
        it = engine.stream("q", max_tokens=400, temperature=0.0, stop=STOP)
        assert next(it) == " w"
    llm = fake_llama_cpp.instances[-1]
    assert llm.closed and engine.closed
    assert list(it) == []  # cancelled by close()


def test_ENG_006_llama_cpp_generator_subclass(tmp_root: Path, fake_llama_cpp) -> None:
    assert issubclass(LlamaCppGenerator, EdgeLLMEngine)
    write_fake_gguf(Paths().phi2_gguf)
    gen = LlamaCppGenerator(GenerationSettings(n_ctx=768, seed=5, mcq_max_tokens=12, generation_timeout_s=9.0))
    assert (gen.model_id, gen.template, gen.n_ctx, gen.seed, gen.mcq_max_tokens) == ("phi2", "phi2", 768, 5, 12)
    assert gen.timeout_s == 9.0
    assert Path(fake_llama_cpp.instances[-1].init_kwargs["model_path"]) == Paths().phi2_gguf
    gen.close()


def test_ENG_006_llama_cpp_generator_missing_names_download(tmp_root: Path, fake_llama_cpp) -> None:
    with pytest.raises(FileNotFoundError, match="python scripts/download_model.py"):
        LlamaCppGenerator()


def test_ENG_006_generation_reexports_lazily(gguf_path: Path) -> None:
    import harness_lm.edge_llm_engine as pkg

    assert generation.LlamaCppGenerator is pkg.LlamaCppGenerator is LlamaCppGenerator
    assert generation.EdgeLLMEngine is pkg.EdgeLLMEngine is EdgeLLMEngine
    code = (
        "import sys, harness_lm.generation as g\n"
        "assert 'harness_lm.edge_llm_engine' not in sys.modules, 'eager engine import'\n"
        "assert 'llama_cpp' not in sys.modules\n"
        "cls = g.LlamaCppGenerator\n"
        "assert 'harness_lm.edge_llm_engine' in sys.modules and 'llama_cpp' not in sys.modules\n"
        "print(cls.__mro__[1].__name__)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=False
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "EdgeLLMEngine"
