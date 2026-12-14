"""Shared pytest configuration and fixtures for the HARNESS-LM test-suite.

Markers (registered in pyproject.toml, strict):
    network  needs Hugging Face downloads (cross-encoder, datasets)
    model    needs models/phi-2.Q4_K_M.gguf and llama-cpp-python
    gpu      needs a CUDA device

`--no-skips` turns every skip into a failure. Harness feature test_cmds use it so that a feature can never
pass because its tests were silently skipped (missing artifact, missing optional dependency, ...).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from pathlib import Path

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


# ------------------------------------------------------------------------------------------------ paths
@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def paths():
    from harness_lm.config import Paths

    return Paths(root=REPO_ROOT)


@pytest.fixture
def tmp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty repo-shaped root; HARNESS_LM_ROOT points at it for code that builds `Paths()` itself."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='tmp'\n", encoding="utf-8")
    for sub in ("outputs", "models", "data/medqa_raw", "results"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HARNESS_LM_ROOT", str(tmp_path))
    return tmp_path


# ------------------------------------------------------------------------------------------------ fakes
_WORD_RE = re.compile(r"[a-z0-9]+")


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder: texts sharing words get high cosine similarity.

    Exposes the `encode(texts) -> ndarray` / `signature` / `dim` surface of `harness_lm.onnx_utils.OnnxEncoder`.
    `calls` records every batch so tests can assert the encoder was (not) used.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.signature = f"fake-encoder-{dim}"
        self.max_length = 256
        self.calls: list[list[str]] = []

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

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        self.calls.append(texts)
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    __call__ = encode


class FakeGenerator:
    """Scripted `harness_lm.generation.Generator`: whitespace tokenizer, records every call."""

    def __init__(self, replies: Sequence[str] | Callable[[str], str] = ("B",), n_ctx: int = 2048) -> None:
        self.n_ctx = n_ctx
        self._replies = replies
        self.calls: list[dict] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str:
        self.calls.append({"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature, "stop": list(stop)})
        if self.count_tokens(prompt) + max_tokens > self.n_ctx:
            raise ValueError(f"Requested tokens exceed context window of {self.n_ctx}")
        if callable(self._replies):
            return self._replies(prompt)
        idx = min(len(self.calls) - 1, len(self._replies) - 1)
        return self._replies[idx]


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
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(src_tok))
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
