"""Shared pytest configuration, fixtures and fakes for the HARNESS-LM test-suite (context/01 section 11).

Markers (registered in pyproject.toml, strict):
    network  needs Hugging Face downloads (cross-encoder, datasets, hub metadata)
    model    needs models/phi-2.Q4_K_M.gguf and llama-cpp-python
    gpu      needs a CUDA device
    data     needs downloaded data (data/medqa_raw/train.jsonl or the knowledge build)
    api      needs the api extra (fastapi, uvicorn) + httpx (dev)
    qlora    needs peft + accelerate

`--no-skips` turns every skip into a failure. Harness feature test_cmds use it so that a feature can never pass
because its tests were silently skipped (missing artifact, missing optional dependency, ...).

Shared fakes (import them with `from conftest import FakeEncoder, ...` or use the fixtures):
    FakeEncoder / ProgressFakeEncoder   OnnxEncoder surface (encode, signature, dim, max_length)
    FakeGenerator                       generation.Generator (+ template, mcq_style, mcq_max_tokens, model_id, stream)
    FakeReranker                        rerank.Reranker
    make_fake_llama_cpp / fake_llama_cpp   a `llama_cpp` module stand-in (Llama, tokenize, create_completion,
                                           reset, close, llama_supports_gpu_offload)
    fake_count_tokens / SPECIAL_TOKENS  the shared fake tokenisation (whitespace words + special tokens)
    write_fake_gguf                     a tiny file with the GGUF magic
Fixtures: repo_root, paths, tmp_root (= temp_root), empty_root, fake_encoder, fake_generator, fake_reranker,
fake_llama_cpp, tiny_bert_dir.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import sys
import threading
import time
import types
import zlib
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ --no-skips
def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--no-skips",
        action="store_true",
        default=False,
        help="Treat skipped tests as failures (used by harness feature test_cmds).",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):  # type: ignore[type-arg]
    outcome = yield
    report = outcome.get_result()
    if report.skipped and not hasattr(report, "wasxfail") and item.config.getoption("--no-skips"):
        report.outcome = "failed"
        report.longrepr = f"skipped under --no-skips (a feature must not pass vacuously): {report.longrepr}"


@pytest.fixture(autouse=True)
def _socket_guard_isolation() -> Iterator[None]:
    """A test that leaves the socket guard on must not break the following tests."""
    from harness_lm import offline

    was_active = offline.socket_guard_active()
    yield
    if offline.socket_guard_active() and not was_active:
        offline.disable_socket_guard()


# ------------------------------------------------------------------------------------------------ paths / roots
@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def paths():
    from harness_lm.config import Paths

    return Paths(root=REPO_ROOT)


# committed tokenizer/config files of a student hf dir (weights are never committed)
STUDENT_HF_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")


def _make_repo_shaped(root: Path) -> None:
    (root / "pyproject.toml").write_text("[project]\nname = 'tmp'\n", encoding="utf-8")
    for sub in ("outputs", "models", "data/medqa_raw", "results", "config"):
        (root / sub).mkdir(parents=True, exist_ok=True)


def populate_root_from_repo(root: Path) -> None:
    """Copy the committed MedQA val split and the committed INT8 students (+ tokenizers) into `root`.

    Files are COPIED, never linked: a test that tampers with / re-quantizes an encoder in the temp root must not be
    able to touch the shipped artifacts (a hard link or symlink would write through).
    """
    from harness_lm.config import Paths, student_variants

    src, dst = Paths(root=REPO_ROOT), Paths(root=root)
    val = src.medqa_split("val")
    if val.is_file():
        dst.medqa_split("val").parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(val, dst.medqa_split("val"))
    for s_var, d_var in zip(student_variants(src), student_variants(dst), strict=True):
        if not s_var.exists():
            continue
        d_var.onnx_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s_var.onnx_path, d_var.onnx_path)
        d_var.hf_dir.mkdir(parents=True, exist_ok=True)
        for name in STUDENT_HF_FILES:
            if (s_var.hf_dir / name).is_file():
                shutil.copyfile(s_var.hf_dir / name, d_var.hf_dir / name)


@pytest.fixture
def empty_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An EMPTY repo-shaped root (no data, no encoders); HARNESS_LM_ROOT points at it."""
    root = tmp_path / "empty_root"
    root.mkdir()
    _make_repo_shaped(root)
    monkeypatch.setenv("HARNESS_LM_ROOT", str(root))
    monkeypatch.delenv("HARNESS_LM_CONFIG", raising=False)
    return root


@pytest.fixture
def tmp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo-shaped temp root with data/medqa_raw/val.jsonl and the committed INT8 students (copied) but no
    train.jsonl, no GGUF, no manifest and no edge config (defaults apply). HARNESS_LM_ROOT points at it, so code
    that builds `Paths()` itself uses it; HARNESS_LM_CONFIG is cleared."""
    root = tmp_path
    _make_repo_shaped(root)
    populate_root_from_repo(root)
    monkeypatch.setenv("HARNESS_LM_ROOT", str(root))
    monkeypatch.delenv("HARNESS_LM_CONFIG", raising=False)
    return root


@pytest.fixture
def temp_root(tmp_root: Path) -> Path:
    """Alias of `tmp_root` (context/01 section 11 names it temp_root)."""
    return tmp_root


# ------------------------------------------------------------------------------------------------ fake tokenisation
_WORD_RE = re.compile(r"[a-z0-9]+")
# Special-token strings of the supported chat templates (phi2 has none besides <|endoftext|>).
SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<s>",
    "</s>",
)
_SPECIAL_RE = re.compile("|".join(re.escape(s) for s in sorted(SPECIAL_TOKENS, key=len, reverse=True)))


def fake_tokens(text: str, *, special: bool = True) -> list[str]:
    """Shared fake tokenisation: each special-token string is ONE token (when `special`), the rest is split on
    whitespace (one token per word). With `special=False` a special string is split into its punctuation and word
    pieces (several tokens), like a real tokenizer that does not parse specials."""
    out: list[str] = []
    pos = 0
    for m in _SPECIAL_RE.finditer(text):
        out += text[pos : m.start()].split()
        out += [m.group(0)] if special else re.findall(r"\w+|[^\w\s]", m.group(0))
        pos = m.end()
    out += text[pos:].split()
    return out


def fake_count_tokens(text: str) -> int:
    """Whitespace words + special tokens (what FakeGenerator.count_tokens and the fake Llama tokenizer count)."""
    return len(fake_tokens(text, special=True))


# ------------------------------------------------------------------------------------------------ fakes
class FakeEncoder:
    """Deterministic bag-of-words hashing encoder: texts sharing words get high cosine similarity.

    Exposes the `encode(texts) -> ndarray` / `signature` / `dim` / `max_length` surface of
    `harness_lm.onnx_utils.OnnxEncoder`; `encode` deliberately has NO `progress` parameter (PIP-009). Use
    `ProgressFakeEncoder` for progress-callback tests. `calls` records every batch.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.signature = f"fake-encoder-{dim}"
        self.max_length = 256
        self.workers = 1
        self.calls: list[list[str]] = []
        self._lock = threading.Lock()

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in _WORD_RE.findall(text.lower()):
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
        n = np.linalg.norm(v)
        if n == 0:
            v[0] = 1.0
            n = 1.0
        return v / n

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        with self._lock:
            self.calls.append(texts)
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    __call__ = encode


def progress_step(total: int) -> int:
    """The progress step of context/02 section 10: max(1, min(64, ceil(total / 100)))."""
    return max(1, min(64, math.ceil(total / 100))) if total > 0 else 1


class ProgressFakeEncoder(FakeEncoder):
    """FakeEncoder whose `encode(texts, *, progress=None)` reports progress exactly like `OnnxEncoder.encode`:
    `progress(done, total)` at every multiple of `progress_step(total)` and exactly once with `(total, total)`.
    `progress_calls` records `(done, total, thread_id)`; `on_row(i)` (optional) runs before row i is encoded."""

    def __init__(self, dim: int = 64, on_row: Callable[[int], None] | None = None) -> None:
        super().__init__(dim)
        self.on_row = on_row
        self.progress_calls: list[tuple[int, int, int]] = []

    def encode(self, texts: Sequence[str], *, progress: Callable[[int, int], None] | None = None) -> np.ndarray:
        texts = list(texts)
        total = len(texts)
        step = progress_step(total)
        rows = []
        for i, t in enumerate(texts):
            if self.on_row is not None:
                self.on_row(i)
            rows.append(self._vec(t))
            done = i + 1
            if progress is not None and done % step == 0 and done != total:
                self.progress_calls.append((done, total, threading.get_ident()))
                progress(done, total)
        if progress is not None:
            self.progress_calls.append((total, total, threading.get_ident()))
            progress(total, total)
        with self._lock:
            self.calls.append(texts)
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack(rows).astype(np.float32)

    __call__ = encode


def _split_pieces(text: str) -> list[str]:
    """Split generated text into stream pieces whose concatenation is exactly `text`."""
    return re.findall(r"\s*\S+|\s+", text)


class FakeGenerator:
    """Scripted `harness_lm.generation.Generator`.

    count_tokens = whitespace words + special tokens (`fake_count_tokens`). Exposes the optional Generator attributes
    (template, mcq_style, mcq_max_tokens, model_id, seed) and a `stream()` that yields the reply in pieces. `replies`
    is a sequence (the i-th call gets the i-th reply, the last one repeats) or a callable(prompt) -> str. A prompt
    that does not fit (`count_tokens(prompt) + max_tokens > n_ctx`) raises ContextOverflowError (a ValueError).
    """

    def __init__(
        self,
        replies: Sequence[str] | Callable[[str], str] = ("B",),
        n_ctx: int = 2048,
        *,
        template: str = "phi2",
        mcq_style: str = "letter",
        mcq_max_tokens: int = 16,
        model_id: str = "fake",
        seed: int = 42,
    ) -> None:
        self.n_ctx = n_ctx
        self.template = template
        self.mcq_style = mcq_style
        self.mcq_max_tokens = mcq_max_tokens
        self.model_id = model_id
        self.seed = seed
        self.last_stats = None
        self._replies = replies
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> int:
        return fake_count_tokens(text)

    def _reply(self, prompt: str, max_tokens: int, temperature: float, stop: Sequence[str], streamed: bool) -> str:
        with self._lock:
            self.calls.append(
                {
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stop": list(stop),
                    "stream": streamed,
                }
            )
            n_calls = len(self.calls)
        if self.count_tokens(prompt) + max_tokens > self.n_ctx:
            from harness_lm.errors import ContextOverflowError

            raise ContextOverflowError(f"Requested tokens exceed context window of {self.n_ctx}")
        if callable(self._replies):
            return self._replies(prompt)
        idx = min(n_calls - 1, len(self._replies) - 1)
        return self._replies[idx]

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str:
        return self._reply(prompt, max_tokens, temperature, stop, streamed=False)

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        stop: Sequence[str],
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        text = self._reply(prompt, max_tokens, temperature, stop, streamed=True)
        for piece in _split_pieces(text):
            if cancel is not None and cancel.is_set():
                return
            yield piece


class FakeReranker:
    """Scores passages by the number of query words they contain (deterministic)."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        q = set(_WORD_RE.findall(query.lower()))
        return [float(len(q & set(_WORD_RE.findall(p.lower())))) for p in passages]


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder()


@pytest.fixture
def fake_generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


# ------------------------------------------------------------------------------------------------ fake llama_cpp
GGUF_MAGIC = b"GGUF"


def write_fake_gguf(path: Path, size: int = 4096) -> Path:
    """Write a tiny file that starts with the GGUF magic (enough for path/magic/size/hash checks)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = GGUF_MAGIC + bytes((i * 7) % 251 for i in range(max(0, size - len(GGUF_MAGIC))))
    path.write_bytes(payload)
    return path


class FakeLlamaModule(types.ModuleType):
    """Stand-in for the `llama_cpp` package. Configure it before constructing engines:

    reply            str | callable(prompt) -> str | list[str] (consumed per completion, the last repeats)
    init_error       exception raised by `Llama(...)` (e.g. OSError to mimic a DLL load failure)
    piece_delay_s    sleep before each streamed piece
    on_piece         callable(index, piece) run before each piece is yielded (may block on an Event or raise)
    raise_after      raise RuntimeError("fake llama failure") after this many pieces were yielded
    gpu_offload      return value of llama_supports_gpu_offload()
    Records: instances (every Llama), events (ordered ("init"|"reset"|"completion"|"tokenize"|"close", ...)
    tuples across all instances).
    """

    def __init__(self) -> None:
        super().__init__("llama_cpp")
        self.__version__ = "0.0.0-fake"
        self.reply: str | Callable[[str], str] | list[str] = "B"
        self.init_error: BaseException | None = None
        self.piece_delay_s: float = 0.0
        self.on_piece: Callable[[int, str], None] | None = None
        self.raise_after: int | None = None
        self.gpu_offload: bool = False
        self.instances: list[FakeLlama] = []
        self.events: list[tuple] = []
        self._lock = threading.Lock()
        module = self

        class Llama(FakeLlama):
            _module = module

        self.Llama = Llama

    def llama_supports_gpu_offload(self) -> bool:
        return bool(self.gpu_offload)

    def _record(self, *event: Any) -> None:
        with self._lock:
            self.events.append(event)

    def _next_reply(self, prompt: str) -> str:
        reply = self.reply
        if callable(reply):
            return reply(prompt)
        if isinstance(reply, list):
            with self._lock:
                return reply.pop(0) if len(reply) > 1 else reply[0]
        return reply


class FakeLlama:
    """Fake `llama_cpp.Llama`: specials-aware whitespace tokenizer, scripted completions, streaming chunks."""

    _module: FakeLlamaModule
    BOS_ID = 1
    EOS_ID = 2

    def __init__(self, model_path: str, **kwargs: Any) -> None:
        mod = self._module
        if mod.init_error is not None:
            raise mod.init_error
        self.model_path = model_path
        self.init_kwargs: dict[str, Any] = {"model_path": model_path, **kwargs}
        self._n_ctx = int(kwargs.get("n_ctx", 512))
        self.reset_calls = 0
        self.completion_calls: list[dict[str, Any]] = []
        self.tokenize_calls: list[dict[str, Any]] = []
        self.closed = False
        self._vocab: dict[int, str] = {}
        with mod._lock:
            mod.instances.append(self)
        mod._record("init", self.init_kwargs)

    # -- llama_cpp.Llama surface
    def n_ctx(self) -> int:
        return self._n_ctx

    def token_bos(self) -> int:
        return self.BOS_ID

    def token_eos(self) -> int:
        return self.EOS_ID

    def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
        if not isinstance(text, (bytes, bytearray)):
            raise TypeError("tokenize() expects bytes (llama_cpp API)")
        self.tokenize_calls.append({"text": bytes(text), "add_bos": add_bos, "special": special})
        ids = [self.BOS_ID] if add_bos else []
        for tok in fake_tokens(bytes(text).decode("utf-8", errors="replace"), special=special):
            tid = 10 + zlib.crc32(tok.encode("utf-8")) % 50000
            self._vocab[tid] = tok
            ids.append(tid)
        return ids

    def detokenize(self, tokens: Sequence[int], *args: Any, **kwargs: Any) -> bytes:
        return " ".join(self._vocab.get(t, "") for t in tokens if t not in (self.BOS_ID, self.EOS_ID)).encode("utf-8")

    def reset(self) -> None:
        self.reset_calls += 1
        self._module._record("reset", id(self))

    def close(self) -> None:
        self.closed = True
        self._module._record("close", id(self))

    def create_completion(
        self,
        prompt: str,
        max_tokens: int | None = 16,
        temperature: float = 0.8,
        top_p: float = 0.95,
        stop: Sequence[str] | str | None = None,
        seed: int | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        mod = self._module
        call = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": [stop] if isinstance(stop, str) else list(stop or []),
            "seed": seed,
            "stream": stream,
            **kwargs,
        }
        self.completion_calls.append(call)
        mod._record("completion", id(self), call)
        prompt_tokens = len(self.tokenize(prompt.encode("utf-8"), add_bos=True, special=True))
        limit = max_tokens if max_tokens is not None and max_tokens > 0 else self._n_ctx - prompt_tokens
        if prompt_tokens + limit > self._n_ctx:
            raise ValueError(f"Requested tokens ({prompt_tokens + limit}) exceed context window of {self._n_ctx}")
        text = mod._next_reply(prompt)
        finish = "stop"
        cut = min((i for i in (text.find(s) for s in call["stop"] if s) if i >= 0), default=-1)
        if cut >= 0:
            text = text[:cut]
        pieces = _split_pieces(text)
        if len(pieces) > limit:
            pieces, finish = pieces[:limit], "length"
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(pieces),
            "total_tokens": prompt_tokens + len(pieces),
        }
        if stream:
            return self._stream(pieces, finish)
        return {
            "id": "cmpl-fake",
            "object": "text_completion",
            "created": 0,
            "model": self.model_path,
            "choices": [{"text": "".join(pieces), "index": 0, "logprobs": None, "finish_reason": finish}],
            "usage": usage,
        }

    def _stream(self, pieces: list[str], finish: str) -> Iterator[dict[str, Any]]:
        mod = self._module
        for i, piece in enumerate(pieces):
            if mod.raise_after is not None and i >= mod.raise_after:
                raise RuntimeError("fake llama failure")
            if mod.on_piece is not None:
                mod.on_piece(i, piece)
            if mod.piece_delay_s:
                time.sleep(mod.piece_delay_s)
            yield self._chunk(piece, None)
        if mod.raise_after is not None and len(pieces) >= mod.raise_after:
            raise RuntimeError("fake llama failure")
        yield self._chunk("", finish)

    def _chunk(self, text: str, finish: str | None) -> dict[str, Any]:
        return {
            "id": "cmpl-fake",
            "object": "text_completion",
            "created": 0,
            "model": self.model_path,
            "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish}],
        }


def make_fake_llama_cpp() -> FakeLlamaModule:
    return FakeLlamaModule()


@pytest.fixture
def fake_llama_cpp(monkeypatch: pytest.MonkeyPatch) -> FakeLlamaModule:
    """Install a fresh fake `llama_cpp` module in sys.modules for the duration of the test."""
    module = make_fake_llama_cpp()
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    return module


# ------------------------------------------------------------------------------------------------ tiny model
@pytest.fixture(scope="session")
def tiny_bert_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny randomly initialised BERT (2 layers, hidden 32) saved with the committed student tokenizer.

    Lets export / quantization / training code run end-to-end on CPU in seconds without any download.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from harness_lm.config import Paths

    src_tok = Paths(root=REPO_ROOT).distilled_hf
    out = tmp_path_factory.mktemp("tiny_bert")
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(src_tok), local_files_only=True)
    config = transformers.BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    model = transformers.BertModel(config)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    return out
