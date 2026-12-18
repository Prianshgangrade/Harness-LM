"""Shared ONNX encoding, export, and INT8 quantization utilities for HARNESS-LM.

Inference side (numpy + onnxruntime + tokenizers only): `create_session`, `encode_onnx_texts`, `OnnxEncoder`,
`file_sha256`, `model_signature`. Encoding runs the session once per row (batch-invariant embeddings) and can spread
the rows over a per-call thread pool (`workers`); results are bit-identical to sequential encoding and progress is
reported from the calling thread (context/02 section 10). Export side (torch / transformers / onnx imported lazily inside the functions,
rule B1): `export_encoder_onnx`, `quantize_onnx_int8`, `verify_onnx_parity`, `export_and_quantize_encoder`.

There is exactly one exporter and one quantizer in the code base (context/01 D7): scripts call these functions.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import os
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from harness_lm.config import (
    ONNX_INPUT_NAMES,
    ONNX_OPSET,
    ONNX_OUTPUT_NAME,
    Paths,
    RetrievalSettings,
    StudentVariant,
    default_student_variant,
)

logger = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]
"""Progress callback `(done, total)`; always invoked from the thread that called `encode`."""

DEFAULT_PROVIDERS: tuple[str, ...] = ("CPUExecutionProvider",)
_SUPPORTED_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
_PAD_TOKEN = "[PAD]"
_PARITY_TEXTS: tuple[str, ...] = (
    "INT8",
    "How does dynamic quantization shrink transformer encoders?",
    "A 45-year-old man presents with fever, productive cough and pleuritic chest pain for three days; "
    "chest radiograph shows a right lower lobe consolidation.",
    "Vector search and dense retrieval use neural representations to locate relevant materials.",
    "Metformin",
)


# ------------------------------------------------------------------------------------------------ sessions
def create_session(
    onnx_path: str | Path,
    providers: Sequence[str] | None = None,
    intra_op_threads: int | None = None,
) -> ort.InferenceSession:
    """Open an ONNX Runtime session with explicit `SessionOptions` and execution providers.

    Options: `graph_optimization_level = ORT_ENABLE_ALL`, `inter_op_num_threads = 1`, and
    `intra_op_num_threads = intra_op_threads` when given (ORT default otherwise).

    Args:
        onnx_path: path of the `.onnx` file.
        providers: execution providers in priority order (default `["CPUExecutionProvider"]`).
        intra_op_threads: optional `SessionOptions.intra_op_num_threads` (must be >= 1).

    Raises:
        FileNotFoundError: if the model file does not exist.
        ValueError: if `intra_op_threads` < 1.
    """
    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.inter_op_num_threads = 1
    if intra_op_threads is not None:
        if int(intra_op_threads) < 1:
            raise ValueError(f"intra_op_threads must be >= 1, got {intra_op_threads}.")
        options.intra_op_num_threads = int(intra_op_threads)
    provider_list = list(providers) if providers else list(DEFAULT_PROVIDERS)
    return ort.InferenceSession(str(path), sess_options=options, providers=provider_list)


# ------------------------------------------------------------------------------------------------ tokenization
def _prepare_rust_tokenizer(tokenizer: Tokenizer, max_length: int) -> Tokenizer:
    """Return a configured *copy* of a `tokenizers.Tokenizer` (pad to longest, truncate to max_length)."""
    copy = Tokenizer.from_str(tokenizer.to_str())
    pad_id = copy.token_to_id(_PAD_TOKEN)
    if pad_id is None:
        pad_id = 0
        pad_token = copy.id_to_token(0) or _PAD_TOKEN
    else:
        pad_token = _PAD_TOKEN
    copy.enable_padding(pad_id=pad_id, pad_token=pad_token)
    copy.enable_truncation(max_length=max_length)
    return copy


def _session_input_names(session: Any) -> list[str]:
    names = [inp.name for inp in session.get_inputs()]
    unknown = [n for n in names if n not in _SUPPORTED_INPUTS]
    if unknown or "input_ids" not in names:
        raise ValueError(
            f"ONNX session inputs {names} are not supported; expected input_ids (+ {_SUPPORTED_INPUTS[1:]})."
        )
    return names


def _tokenize_batch(batch: list[str], tokenizer: Any, max_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize one batch into int64 `(input_ids, attention_mask)` padded to the longest member.

    `tokenizer` is either an already-configured `tokenizers.Tokenizer` copy or a callable HF tokenizer.
    """
    if isinstance(tokenizer, Tokenizer):
        encoded = tokenizer.encode_batch(batch)
        ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
    else:
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="np")
        ids = np.asarray(encoded["input_ids"], dtype=np.int64)
        mask = np.asarray(encoded["attention_mask"], dtype=np.int64)
    return ids, mask


def _feeds(ids: np.ndarray, mask: np.ndarray, input_names: Sequence[str]) -> dict[str, np.ndarray]:
    """Session feeds for exactly the declared inputs (`token_type_ids` = zeros: single-segment encoder)."""
    available = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    return {name: np.ascontiguousarray(available[name]) for name in input_names}


def _check_output(session: Any) -> None:
    outputs = [o.name for o in session.get_outputs()]
    if ONNX_OUTPUT_NAME not in outputs:
        raise ValueError(f"ONNX session has no output {ONNX_OUTPUT_NAME!r} (declared outputs: {outputs}).")


def progress_step(total: int) -> int:
    """Progress granularity of context/02 section 10: `max(1, min(64, ceil(total / 100)))`."""
    return max(1, min(64, math.ceil(total / 100))) if total > 0 else 1


class _ProgressReporter:
    """Calls `progress(done, total)` at every multiple of `progress_step(total)` below `total`, then exactly once
    with `(total, total)` from `finish()`. Only ever used from the calling thread."""

    def __init__(self, total: int, progress: ProgressFn | None) -> None:
        self.total = total
        self.progress = progress
        self.step = progress_step(total)
        self.done = 0

    def advance(self, n: int = 1) -> None:
        for _ in range(n):
            self.done += 1
            if self.progress is not None and self.done % self.step == 0 and self.done != self.total:
                self.progress(self.done, self.total)

    def finish(self) -> None:
        if self.progress is not None:
            self.progress(self.total, self.total)


def _row_feeds(ids: np.ndarray, mask: np.ndarray, i: int, input_names: Sequence[str]) -> dict[str, np.ndarray]:
    """Feeds for row `i` of a padded batch, restricted to that row's real tokens (padding stripped)."""
    keep = np.nonzero(mask[i])[0]
    if keep.size == 0:  # degenerate tokenizer output: run the padded row as-is
        keep = np.arange(ids.shape[1])
    return _feeds(ids[i : i + 1, keep], mask[i : i + 1, keep], input_names)


def _run_row(session: Any, feeds: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(session.run([ONNX_OUTPUT_NAME], feeds)[0], dtype=np.float32)


def _encode_prepared(
    texts: list[str],
    tokenizer: Any,
    session: Any,
    max_length: int,
    batch_size: int,
    *,
    workers: int = 1,
    progress: ProgressFn | None = None,
) -> np.ndarray:
    """Encode with a tokenizer that is already safe to use on this thread (configured copy or HF tokenizer).

    Texts are tokenized `batch_size` at a time on the calling thread (padded to the longest in the batch,
    truncated to `max_length`), then the session is run once per row on that row's real tokens (padding stripped
    via the attention mask). Reason: the shipped INT8 encoders use dynamic quantization, whose activation scale is
    computed over the whole input tensor, so running a padded multi-row batch makes each embedding depend on its
    batch-mates (measured: max abs diff 0.04, cosine down to 0.97 on the committed students). Per-row runs make an
    embedding a function of its own text only (query encoded alone == same text encoded in a corpus batch).

    With `workers > 1` (and more than one text) the row runs go to a thread pool created for this call
    (`InferenceSession.run` is thread-safe); every result is stored at its row index, so the output is
    bit-identical to `workers=1`. Progress is counted and reported on the calling thread only.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}.")
    input_names = _session_input_names(session)
    _check_output(session)
    total = len(texts)
    reporter = _ProgressReporter(total, progress)
    rows: list[np.ndarray | None] = [None] * total

    if workers == 1 or total <= 1:
        for start in range(0, total, batch_size):
            ids, mask = _tokenize_batch(texts[start : start + batch_size], tokenizer, max_length)
            for i in range(ids.shape[0]):
                rows[start + i] = _run_row(session, _row_feeds(ids, mask, i, input_names))
                reporter.advance()
    else:
        pending: deque[tuple[int, Future[np.ndarray]]] = deque()

        def collect(block: bool) -> None:
            # Drain finished rows in submission order (the done count still rises one row at a time).
            while pending and (block or pending[0][1].done()):
                index, future = pending.popleft()
                rows[index] = future.result()
                reporter.advance()

        executor = ThreadPoolExecutor(max_workers=min(workers, total), thread_name_prefix="harness_lm_encode")
        try:
            for start in range(0, total, batch_size):
                ids, mask = _tokenize_batch(texts[start : start + batch_size], tokenizer, max_length)
                for i in range(ids.shape[0]):
                    pending.append(
                        (start + i, executor.submit(_run_row, session, _row_feeds(ids, mask, i, input_names)))
                    )
                collect(block=False)
            collect(block=True)
        finally:
            # On an error (or KeyboardInterrupt) drop queued rows instead of finishing them.
            executor.shutdown(wait=True, cancel_futures=True)

    reporter.finish()
    return np.ascontiguousarray(np.concatenate(rows, axis=0), dtype=np.float32)  # type: ignore[arg-type]


def encode_onnx_texts(
    texts: Sequence[str],
    tokenizer: Any,
    session: Any,
    max_length: int = 256,
    batch_size: int = 64,
    *,
    workers: int = 1,
    progress: ProgressFn | None = None,
) -> np.ndarray:
    """Encode texts into `(n, dim)` float32 embeddings with an ONNX Runtime session.

    Each tokenization chunk of `batch_size` texts is padded to its longest member and truncated to `max_length`
    tokens; the session then runs one row at a time on unpadded tokens. Accepts a `tokenizers.Tokenizer` (a
    configured per-call copy is used, so the caller's padding/truncation stay untouched and the caller's object is
    never shared across calls) or a callable Hugging Face tokenizer. Exactly the session's declared inputs are fed
    (`input_ids`, `attention_mask`, and `token_type_ids` as zeros when declared). Empty input returns `(0, 0)`.

    Args:
        workers: row-level parallelism (>= 1); the result is `np.array_equal` to `workers=1`.
        progress: optional `(done, total)` callback, called from the calling thread whenever `done` reaches a
            multiple of `progress_step(total)` and exactly once with `(total, total)` at the end.
    """
    text_list = [str(t) for t in texts]
    if not text_list:
        if progress is not None:
            progress(0, 0)
        return np.empty((0, 0), dtype=np.float32)
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}.")
    tok = _prepare_rust_tokenizer(tokenizer, max_length) if isinstance(tokenizer, Tokenizer) else tokenizer
    return _encode_prepared(text_list, tok, session, max_length, batch_size, workers=workers, progress=progress)


# ------------------------------------------------------------------------------------------------ signatures
def file_sha256(path: str | Path, prefix: int | None = 16) -> str:
    """SHA-256 hex digest of a file's content (first `prefix` hex chars; `None` = full digest)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    hexdigest = digest.hexdigest()
    return hexdigest if prefix is None else hexdigest[:prefix]


def _tokenizer_json_path(tokenizer_path: str | Path) -> Path:
    path = Path(tokenizer_path)
    return path / "tokenizer.json" if path.is_dir() else path


def model_signature(onnx_path: str | Path, tokenizer_json: str | Path, max_length: int) -> str:
    """Content-based encoder signature `"{sha256(onnx)[:16]}:{sha256(tokenizer)[:16]}:L{max_length}"`.

    Independent of file paths and modification times; changes when either file's bytes or `max_length` change.
    `tokenizer_json` may be the json file or the directory containing `tokenizer.json`.
    """
    return f"{file_sha256(onnx_path, 16)}:{file_sha256(_tokenizer_json_path(tokenizer_json), 16)}:L{int(max_length)}"


# ------------------------------------------------------------------------------------------------ encoder
class OnnxEncoder:
    """ONNX Runtime sentence encoder: session + tokenizer + `encode(texts) -> unit-norm float32 rows`.

    Thread-safe without a whole-call lock: concurrent `encode()` calls run concurrently on the one session (a
    1-row query is never blocked by a large index build in another thread). Each calling thread tokenizes with its
    own configured tokenizer copy (made once per thread). `close()` waits for in-flight calls (a reader count),
    then drops the session; it is idempotent and the encoder is a context manager.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer_path: str | Path,
        max_length: int = 256,
        batch_size: int = 64,
        providers: Sequence[str] | None = None,
        workers: int | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.tokenizer_json = _tokenizer_json_path(tokenizer_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX encoder not found: {self.onnx_path}")
        if not self.tokenizer_json.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {self.tokenizer_json}")
        if max_length < 1 or batch_size < 1:
            raise ValueError("max_length and batch_size must be >= 1.")
        resolved = RetrievalSettings().encode_workers if workers is None else workers
        if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 1:
            raise ValueError(f"workers must be an integer >= 1, got {resolved!r}.")
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.workers = resolved
        self.providers = list(providers) if providers else list(DEFAULT_PROVIDERS)
        # Parallel rows each get one intra-op thread (workers x 1 instead of workers x cores oversubscription).
        self.session: ort.InferenceSession | None = create_session(
            self.onnx_path, providers=self.providers, intra_op_threads=1 if self.workers > 1 else None
        )
        prepared = _prepare_rust_tokenizer(Tokenizer.from_file(str(self.tokenizer_json)), self.max_length)
        self._tokenizer_config = prepared.to_str()
        self._local = threading.local()
        self._local.tokenizer = prepared
        self._state = threading.Condition()
        self._active = 0
        self._closed = False
        self._signature: str | None = None
        self._dim: int | None = None
        logger.info(
            "Loaded ONNX encoder %s (providers=%s, workers=%d)",
            self.onnx_path,
            self.session.get_providers(),
            self.workers,
        )

    @classmethod
    def from_variant(cls, variant: StudentVariant, **kw: Any) -> OnnxEncoder:
        """Build an encoder for a `config.StudentVariant` (its INT8 ONNX file and `hf_dir/tokenizer.json`)."""
        return cls(variant.onnx_path, variant.tokenizer_json, **kw)

    @property
    def tokenizer(self) -> Tokenizer:
        """The configured tokenizer of the calling thread (a private copy per thread, never shared)."""
        tok = getattr(self._local, "tokenizer", None)
        if tok is None:
            tok = Tokenizer.from_str(self._tokenizer_config)
            self._local.tokenizer = tok
        return tok

    @property
    def signature(self) -> str:
        """Content-hash model signature (see `model_signature`), computed once."""
        if self._signature is None:
            self._signature = model_signature(self.onnx_path, self.tokenizer_json, self.max_length)
        return self._signature

    @property
    def dim(self) -> int:
        """Embedding dimension, determined by a probe encode."""
        if self._dim is None:
            self._dim = int(self._encode_raw(["dimension probe"], None).shape[1])
        return self._dim

    @property
    def closed(self) -> bool:
        return self._closed

    def _encode_raw(self, texts: list[str], progress: ProgressFn | None) -> np.ndarray:
        with self._state:
            if self._closed or self.session is None:
                raise RuntimeError(f"OnnxEncoder for {self.onnx_path} is closed.")
            session = self.session
            self._active += 1
        try:
            return _encode_prepared(
                texts,
                self.tokenizer,
                session,
                self.max_length,
                self.batch_size,
                workers=self.workers,
                progress=progress,
            )
        finally:
            with self._state:
                self._active -= 1
                if self._active == 0:
                    self._state.notify_all()

    def encode(self, texts: Sequence[str], *, progress: ProgressFn | None = None) -> np.ndarray:
        """Encode texts into `(n, dim)` float32 unit-norm rows (`(0, dim)` for no texts).

        `progress(done, total)` (optional) is called from this thread at every multiple of
        `progress_step(total)` and exactly once with `(total, total)`.
        """
        if isinstance(texts, str):
            raise TypeError("encode expects a sequence of strings, not a single string.")
        text_list = [str(t) for t in texts]
        if not text_list:
            dim = self.dim
            if progress is not None:
                progress(0, 0)
            return np.empty((0, dim), dtype=np.float32)
        emb = self._encode_raw(text_list, progress)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.where(norms > 0, norms, 1.0)
        return np.ascontiguousarray(emb, dtype=np.float32)

    __call__ = encode

    def close(self) -> None:
        """Refuse new calls, wait for in-flight `encode` calls to finish, then drop the session (idempotent)."""
        with self._state:
            self._closed = True
            while self._active:
                self._state.wait()
            self.session = None

    def __enter__(self) -> OnnxEncoder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def resolve_default_student_paths(paths: Paths | None = None) -> tuple[str, str]:
    """Return `(onnx_path, hf_dir)` of the preferred existing student (kept for compatibility).

    Delegates to `config.default_student_variant`; raises FileNotFoundError naming every candidate when none
    exists.
    """
    variant = default_student_variant(paths)
    return str(variant.onnx_path), str(variant.hf_dir)


# ------------------------------------------------------------------------------------------------ export side
def _pooling_wrapper(encoder_model: Any) -> Any:
    """Wrap a HF encoder in a torch module: mean pooling over the attention mask, then L2 normalisation."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    class _MeanPoolL2(torch.nn.Module):
        def __init__(self, encoder: torch.nn.Module) -> None:
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return F.normalize(pooled.float(), p=2, dim=1)

    return _MeanPoolL2(encoder_model).eval()


def export_encoder_onnx(
    encoder_model: Any,
    onnx_path: str | Path,
    sequence_length: int = 128,
    opset: int = ONNX_OPSET,
) -> Path:
    """Export a HF encoder (mean-pool + L2 wrapper) to FP32 ONNX and validate it with `onnx.checker`.

    Inputs are `config.ONNX_INPUT_NAMES`, the output is `config.ONNX_OUTPUT_NAME`; batch and sequence axes are
    dynamic. The legacy TorchScript exporter is used (`dynamo=False` when the installed torch supports it).
    The model is moved to CPU and put in eval mode.
    """
    import onnx
    import torch

    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = encoder_model.to("cpu").eval()
    wrapper = _pooling_wrapper(model)
    seq = max(2, int(sequence_length))
    dummy_ids = torch.ones(2, seq, dtype=torch.long)
    dummy_mask = torch.ones(2, seq, dtype=torch.long)
    dummy_mask[1, seq // 2 :] = 0
    dyn = {0: "batch", 1: "sequence"}
    kwargs: dict[str, Any] = {
        "input_names": list(ONNX_INPUT_NAMES),
        "output_names": [ONNX_OUTPUT_NAME],
        "dynamic_axes": {ONNX_INPUT_NAMES[0]: dyn, ONNX_INPUT_NAMES[1]: dyn, ONNX_OUTPUT_NAME: {0: "batch"}},
        "opset_version": int(opset),
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(wrapper, (dummy_ids, dummy_mask), str(out), **kwargs)
    onnx.checker.check_model(str(out))
    logger.info("Exported ONNX encoder to %s (opset %d, %.2f MB)", out, opset, out.stat().st_size / 1e6)
    return out


def _preprocess_for_quantization(src: Path, pre: Path) -> Path:
    """Run `quant_pre_process`; returns the path to quantize (the pre-processed model, or `src` on failure).

    Symbolic shape inference runs with `auto_merge=True` (without it ORT cannot reconcile BERT's position-id
    slice `Min(512, sequence)` with `sequence`). A failed run is retried with `skip_symbolic_shape=True` (ORT graph
    optimisation + ONNX shape inference still run). If that also fails, a warning is logged and the original
    model is quantized. ORT writes debug files (`sym_shape_infer_temp.onnx` + `<uuid>.data`) into the current
    directory when symbolic inference fails, so the calls run with the CWD set to `pre`'s temporary folder.
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process

    attempts = ({"auto_merge": True}, {"skip_symbolic_shape": True})
    last_exc: Exception | None = None
    src_abs, pre_abs = str(src.resolve()), str(pre.resolve())
    previous_cwd = os.getcwd()
    os.chdir(Path(pre_abs).parent)
    try:
        for kwargs in attempts:
            try:
                quant_pre_process(src_abs, pre_abs, **kwargs)
                if last_exc is not None:
                    logger.info("quant_pre_process ran with %s after: %s", kwargs, last_exc)
                return pre
            except Exception as exc:  # pre-processing is an optimisation; quantizing the original is still valid
                last_exc = exc
    finally:
        os.chdir(previous_cwd)
    logger.warning("quant_pre_process failed (%s); quantizing the original model.", last_exc)
    return src


def quantize_onnx_int8(fp32_path: str | Path, int8_path: str | Path, per_channel: bool = True) -> Path:
    """Dynamic INT8 quantization: `quant_pre_process` then `quantize_dynamic(weight_type=QInt8)`.

    If pre-processing fails, a warning is logged and the original FP32 model is quantized instead.
    The output is written to a temporary file and moved into place atomically.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = Path(fp32_path)
    dst = Path(int8_path)
    if not src.is_file():
        raise FileNotFoundError(f"FP32 ONNX model not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="harness_lm_quant_") as tmp:
        pre = Path(tmp) / "preprocessed.onnx"
        model_input = _preprocess_for_quantization(src, pre)
        tmp_out = dst.with_name(dst.stem + ".tmp.onnx")
        try:
            quantize_dynamic(
                model_input=str(model_input),
                model_output=str(tmp_out),
                weight_type=QuantType.QInt8,
                per_channel=per_channel,
            )
            os.replace(tmp_out, dst)
        finally:
            tmp_out.unlink(missing_ok=True)
    logger.info("Quantized %s -> %s (%.2f MB)", src, dst, dst.stat().st_size / 1e6)
    return dst


def verify_onnx_parity(
    encoder_model: Any,
    tokenizer: Any,
    onnx_path: str | Path,
    texts: Sequence[str] | None = None,
    atol: float = 1e-4,
) -> float:
    """Max abs difference between the PyTorch mean-pool+L2 wrapper and ORT on the exported model.

    Compares several texts of different lengths at batch sizes 1, 2 and all-at-once (padding exercised).
    Raises AssertionError if the difference exceeds `atol`.
    """
    import torch

    sample = [str(t) for t in (texts if texts is not None else _PARITY_TEXTS)]
    if not sample:
        raise ValueError("verify_onnx_parity needs at least one text.")
    session = create_session(onnx_path)
    input_names = _session_input_names(session)
    tok = _prepare_rust_tokenizer(tokenizer, 256) if isinstance(tokenizer, Tokenizer) else tokenizer
    wrapper = _pooling_wrapper(encoder_model.to("cpu").eval())
    max_diff = 0.0
    for bs in sorted({1, 2, len(sample)}):
        for start in range(0, len(sample), bs):
            ids, mask = _tokenize_batch(sample[start : start + bs], tok, 256)
            ort_out = session.run([ONNX_OUTPUT_NAME], _feeds(ids, mask, input_names))[0]
            with torch.no_grad():
                ref = wrapper(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
            max_diff = max(max_diff, float(np.max(np.abs(ref - ort_out))))
    if max_diff > atol:
        raise AssertionError(f"ONNX parity check failed: max abs diff {max_diff:.3e} > atol {atol:.1e}")
    logger.info("ONNX parity OK: max abs diff %.3e", max_diff)
    return max_diff


def export_and_quantize_encoder(
    encoder_model: Any,
    tokenizer: Any,
    onnx_path: str | Path,
    quantized_onnx_path: str | Path | None = None,
    hf_save_dir: str | Path | None = None,
    sequence_length: int = 128,
) -> dict:
    """Optionally save HF weights + tokenizer, export FP32 ONNX, verify parity, optionally quantize to INT8.

    Returns `{"fp32_path", "int8_path", "fp32_mb", "int8_mb", "parity_max_abs_diff"}` (MB = 1e6 bytes;
    `int8_path`/`int8_mb` are None when no quantized path is given). Errors propagate.
    """
    if hf_save_dir is not None:
        hf_dir = Path(hf_save_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        encoder_model.save_pretrained(str(hf_dir))
        tokenizer.save_pretrained(str(hf_dir))
    fp32 = export_encoder_onnx(encoder_model, onnx_path, sequence_length=sequence_length)
    parity = verify_onnx_parity(encoder_model, tokenizer, fp32)
    int8: Path | None = None
    if quantized_onnx_path is not None:
        int8 = quantize_onnx_int8(fp32, quantized_onnx_path)
    return {
        "fp32_path": str(fp32),
        "int8_path": str(int8) if int8 is not None else None,
        "fp32_mb": round(fp32.stat().st_size / 1e6, 3),
        "int8_mb": round(int8.stat().st_size / 1e6, 3) if int8 is not None else None,
        "parity_max_abs_diff": parity,
    }
