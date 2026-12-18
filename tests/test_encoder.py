"""Tests for harness_lm.onnx_utils and scripts/quantize_onnx.py (features ENC-001 .. ENC-005)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

from harness_lm import onnx_utils as ou
from harness_lm.config import ONNX_OUTPUT_NAME, Paths, student_variants

REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANT_KEYS = ("medqa_ft", "distilled")
TEXTS = [
    "INT8",
    "How does INT8 quantization shrink models?",
    "A 45-year-old man presents with fever, productive cough and pleuritic chest pain for three days. " * 3,
    "Metformin is first-line therapy for type 2 diabetes.",
    "",
    "Organic farming avoids synthetic fertilizers.",
]


def _variant(key: str):
    return {v.key: v for v in student_variants(Paths(root=REPO_ROOT))}[key]


@pytest.fixture(scope="module", params=VARIANT_KEYS)
def committed(request):
    v = _variant(request.param)
    assert v.exists(), f"committed student {v.key} missing: {v.onnx_path}"
    return v


@pytest.fixture(scope="module")
def committed_encoders():
    return {k: ou.OnnxEncoder.from_variant(_variant(k)) for k in VARIANT_KEYS}


# ------------------------------------------------------------------------------------------------ ENC-001
def test_ENC_001_encode_shapes_unit_norm_and_batching(committed):
    session = ou.create_session(committed.onnx_path)
    tok = Tokenizer.from_file(str(committed.tokenizer_json))
    emb = ou.encode_onnx_texts(TEXTS, tok, session, max_length=256, batch_size=4)
    assert emb.dtype == np.float32
    assert emb.shape == (len(TEXTS), 384)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    one_by_one = np.vstack([ou.encode_onnx_texts([t], tok, session, max_length=256, batch_size=1) for t in TEXTS])
    np.testing.assert_allclose(emb, one_by_one, atol=1e-5)
    # different batch partition gives the same embeddings (padding must not leak into the pooled vector)
    np.testing.assert_allclose(emb, ou.encode_onnx_texts(TEXTS, tok, session, batch_size=64), atol=1e-5)


def test_ENC_001_empty_input_returns_0x0(committed):
    session = ou.create_session(committed.onnx_path)
    tok = Tokenizer.from_file(str(committed.tokenizer_json))
    out = ou.encode_onnx_texts([], tok, session)
    assert out.shape == (0, 0) and out.dtype == np.float32


def test_ENC_001_callers_tokenizer_untouched(committed):
    session = ou.create_session(committed.onnx_path)
    tok = Tokenizer.from_file(str(committed.tokenizer_json))
    tok.no_padding()
    tok.enable_truncation(max_length=500)
    before_trunc = tok.truncation
    ou.encode_onnx_texts(TEXTS, tok, session, max_length=16, batch_size=3)
    assert tok.padding is None
    assert tok.truncation == before_trunc and tok.truncation["max_length"] == 500
    # and the encoder did truncate: a long text equals its 16-token prefix
    long_text = "word " * 300
    a = ou.encode_onnx_texts([long_text], tok, session, max_length=16)
    b = ou.encode_onnx_texts(["word " * 14], tok, session, max_length=16)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_ENC_001_pad_id_from_pad_token(committed):
    tok = Tokenizer.from_file(str(committed.tokenizer_json))
    prepared = ou._prepare_rust_tokenizer(tok, 32)
    assert prepared.padding["pad_id"] == tok.token_to_id("[PAD]")
    assert prepared.padding["pad_token"] == "[PAD]"
    assert prepared.truncation["max_length"] == 32


def test_ENC_001_explicit_cpu_provider_and_threads(committed):
    session = ou.create_session(committed.onnx_path, intra_op_threads=1)
    assert session.get_providers() == ["CPUExecutionProvider"]
    enc = ou.OnnxEncoder.from_variant(committed)
    assert enc.session.get_providers() == ["CPUExecutionProvider"]
    with pytest.raises(FileNotFoundError):
        ou.create_session(committed.onnx_path.with_name("missing.onnx"))
    with pytest.raises(ValueError):
        ou.create_session(committed.onnx_path, intra_op_threads=0)


def test_ENC_001_hf_tokenizer_matches_rust_tokenizer(committed):
    transformers = pytest.importorskip("transformers")
    hf_tok = transformers.AutoTokenizer.from_pretrained(str(committed.hf_dir))
    session = ou.create_session(committed.onnx_path)
    rust = ou.encode_onnx_texts(TEXTS, Tokenizer.from_file(str(committed.tokenizer_json)), session, batch_size=4)
    hf = ou.encode_onnx_texts(TEXTS, hf_tok, session, batch_size=4)
    np.testing.assert_allclose(rust, hf, atol=1e-5)


class _RecordingSession:
    """Wraps a real session but declares token_type_ids too and records the feeds."""

    def __init__(self, inner, declare_token_types: bool):
        self.inner = inner
        self.declare = declare_token_types
        self.feeds: list[dict] = []

    def get_inputs(self):
        inputs = list(self.inner.get_inputs())
        if self.declare:

            class _Inp:
                name = "token_type_ids"

            inputs.append(_Inp())
        return inputs

    def get_outputs(self):
        return self.inner.get_outputs()

    def run(self, names, feeds):
        self.feeds.append(feeds)
        return self.inner.run(names, {k: v for k, v in feeds.items() if k != "token_type_ids"})


def test_ENC_001_feeds_exactly_declared_inputs(committed):
    tok = Tokenizer.from_file(str(committed.tokenizer_json))
    plain = _RecordingSession(ou.create_session(committed.onnx_path), declare_token_types=False)
    ou.encode_onnx_texts(TEXTS[:3], tok, plain)
    assert set(plain.feeds[0]) == {"input_ids", "attention_mask"}
    assert all(v.dtype == np.int64 for v in plain.feeds[0].values())
    typed = _RecordingSession(ou.create_session(committed.onnx_path), declare_token_types=True)
    ou.encode_onnx_texts(TEXTS[:3], tok, typed)
    feeds = typed.feeds[0]
    assert set(feeds) == {"input_ids", "attention_mask", "token_type_ids"}
    assert feeds["token_type_ids"].shape == feeds["input_ids"].shape and not feeds["token_type_ids"].any()


# ------------------------------------------------------------------------------------------------ ENC-002
def test_ENC_002_signature_content_and_max_length(tmp_path, committed):
    onnx_copy = tmp_path / "m.onnx"
    tok_copy = tmp_path / "tokenizer.json"
    shutil.copyfile(committed.onnx_path, onnx_copy)
    shutil.copyfile(committed.tokenizer_json, tok_copy)
    sig = ou.model_signature(onnx_copy, tok_copy, 256)
    onnx_hash, tok_hash, length = sig.split(":")
    assert onnx_hash == ou.file_sha256(onnx_copy) and len(onnx_hash) == 16
    assert tok_hash == ou.file_sha256(tok_copy)[:16]
    assert length == "L256"
    assert len(ou.file_sha256(onnx_copy, prefix=None)) == 64
    # directory form of tokenizer path gives the same signature
    assert ou.model_signature(onnx_copy, tmp_path, 256) == sig
    # max_length changes it
    assert ou.model_signature(onnx_copy, tok_copy, 128) != sig
    # mtime alone does not change it
    import os

    os.utime(onnx_copy, (1_000_000_000, 1_000_000_000))
    assert ou.model_signature(onnx_copy, tok_copy, 256) == sig
    # content changes it (same size, one byte flipped)
    data = bytearray(onnx_copy.read_bytes())
    data[-1] ^= 0xFF
    onnx_copy.write_bytes(bytes(data))
    assert ou.model_signature(onnx_copy, tok_copy, 256).split(":")[0] != onnx_hash
    tok_copy.write_text(tok_copy.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert ou.model_signature(onnx_copy, tok_copy, 256).split(":")[1] != tok_hash


def test_ENC_002_from_variant_dim_signature(committed_encoders):
    sigs = set()
    for key, enc in committed_encoders.items():
        v = _variant(key)
        assert enc.onnx_path == v.onnx_path
        assert enc.max_length == 256
        assert enc.dim == 384
        assert enc.signature == ou.model_signature(v.onnx_path, v.tokenizer_json, 256)
        out = enc.encode(["hello world", "dynamic quantization"])
        assert out.shape == (2, 384) and out.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
        assert enc.encode([]).shape == (0, 384)
        sigs.add(enc.signature)
    assert len(sigs) == 2  # the two committed students are different models
    short = ou.OnnxEncoder.from_variant(_variant("distilled"), max_length=64)
    assert short.signature.endswith(":L64") and short.signature != committed_encoders["distilled"].signature


def test_ENC_002_encoder_does_not_mutate_and_missing_files(tmp_path):
    v = _variant("distilled")
    with pytest.raises(FileNotFoundError):
        ou.OnnxEncoder(tmp_path / "nope.onnx", v.hf_dir)
    with pytest.raises(FileNotFoundError):
        ou.OnnxEncoder(v.onnx_path, tmp_path)


def test_ENC_002_resolve_default_student_paths(tmp_path):
    onnx_path, hf_dir = ou.resolve_default_student_paths(Paths(root=REPO_ROOT))
    assert Path(onnx_path) == Paths(root=REPO_ROOT).medqa_onnx_int8 and Path(hf_dir).is_dir()
    with pytest.raises(FileNotFoundError) as info:
        ou.resolve_default_student_paths(Paths(root=tmp_path))
    msg = str(info.value)
    assert "medqa_student_quantized.onnx" in msg and "student_encoder_quantized.onnx" in msg


# ------------------------------------------------------------------------------------------------ ENC-003
@pytest.fixture(scope="module")
def tiny_model(tiny_bert_dir):
    transformers = pytest.importorskip("transformers")
    model = transformers.AutoModel.from_pretrained(str(tiny_bert_dir)).eval()
    tok = transformers.AutoTokenizer.from_pretrained(str(tiny_bert_dir))
    return model, tok


@pytest.fixture(scope="module")
def tiny_exported(tiny_model, tmp_path_factory):
    model, _ = tiny_model
    out = tmp_path_factory.mktemp("tiny_onnx")
    fp32 = ou.export_encoder_onnx(model, out / "student_encoder.onnx", sequence_length=16)
    return fp32


def _random_batch(vocab: int, batch: int, seq: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ids = rng.integers(1000, vocab, size=(batch, seq), dtype=np.int64)
    mask = np.ones((batch, seq), dtype=np.int64)
    mask[1, 9:] = 0
    mask[2, 4:] = 0
    return {"input_ids": ids, "attention_mask": mask}


def test_ENC_003_export_checker_dynamic_axes_parity(tiny_model, tiny_exported):
    import onnx
    import torch

    model, tok = tiny_model
    onnx.checker.check_model(str(tiny_exported))
    proto = onnx.load(str(tiny_exported))
    assert [i.name for i in proto.graph.input] == ["input_ids", "attention_mask"]
    assert [o.name for o in proto.graph.output] == [ONNX_OUTPUT_NAME]
    assert any(op.version == 17 for op in proto.opset_import if op.domain in ("", "ai.onnx"))

    session = ou.create_session(tiny_exported)
    feeds = _random_batch(tok.vocab_size, 3, 17)  # exported with batch 2 x seq 16 -> axes must be dynamic
    out = session.run([ONNX_OUTPUT_NAME], feeds)[0]
    assert out.shape == (3, 32) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    wrapper = ou._pooling_wrapper(model)
    with torch.no_grad():
        ref = wrapper(torch.from_numpy(feeds["input_ids"]), torch.from_numpy(feeds["attention_mask"])).numpy()
    assert float(np.max(np.abs(ref - out))) <= 1e-4
    # padding positions are ignored by the pooled vector
    trimmed = session.run(
        [ONNX_OUTPUT_NAME],
        {"input_ids": feeds["input_ids"][2:3, :4], "attention_mask": feeds["attention_mask"][2:3, :4]},
    )[0]
    np.testing.assert_allclose(trimmed[0], out[2], atol=1e-5)

    diff = ou.verify_onnx_parity(model, tok, tiny_exported)
    assert 0.0 <= diff <= 1e-4
    with pytest.raises(AssertionError):
        ou.verify_onnx_parity(model, tok, tiny_exported, atol=-1.0)


def test_ENC_003_quantize_int8_runs_and_stays_close(tiny_model, tiny_exported, tmp_path):
    import onnx

    _, tok = tiny_model
    int8 = ou.quantize_onnx_int8(tiny_exported, tmp_path / "q" / "student_encoder_quantized.onnx")
    assert int8.is_file() and int8.stat().st_size < tiny_exported.stat().st_size
    assert not list(int8.parent.glob("*.tmp*"))
    proto = onnx.load(str(int8))
    ops = {n.op_type for n in proto.graph.node}
    assert "DynamicQuantizeLinear" in ops or "MatMulInteger" in ops
    # QInt8 (signed) weights for every MatMulInteger, not QUInt8 (ORT keeps Gather/embedding tables in uint8)
    inits = {t.name: t for t in proto.graph.initializer}
    matmul_weights = [
        inits[n.input[1]] for n in proto.graph.node if n.op_type == "MatMulInteger" and n.input[1] in inits
    ]
    assert matmul_weights, "no quantized MatMul weights found"
    assert all(t.data_type == onnx.TensorProto.INT8 for t in matmul_weights)
    # per-channel: some weight scale is a vector, not a scalar
    scales = [t for t in proto.graph.initializer if t.name.endswith("_scale") and len(t.dims) == 1 and t.dims[0] > 1]
    assert scales

    texts = [
        "Dynamic quantization converts weights to INT8.",
        "A 45-year-old man presents with fever and productive cough.",
        "Metformin",
        "Organic farming avoids synthetic fertilizers and pesticides to grow crops naturally, " * 4,
        "What is the mechanism of action of aspirin?",
    ]
    a = ou.encode_onnx_texts(texts, tok, ou.create_session(tiny_exported), batch_size=2)
    b = ou.encode_onnx_texts(texts, tok, ou.create_session(int8), batch_size=2)
    cos = np.sum(a * b, axis=1)
    assert cos.min() >= 0.95, f"INT8 cosine to FP32 too low: {cos}"


def test_ENC_003_export_and_quantize_encoder_dict(tiny_model, tmp_path):
    model, tok = tiny_model
    result = ou.export_and_quantize_encoder(
        model, tok, tmp_path / "fp32.onnx", tmp_path / "int8.onnx", hf_save_dir=tmp_path / "hf", sequence_length=12
    )
    assert set(result) == {"fp32_path", "int8_path", "fp32_mb", "int8_mb", "parity_max_abs_diff"}
    assert result["fp32_mb"] == pytest.approx(Path(result["fp32_path"]).stat().st_size / 1e6, abs=1e-3)
    assert result["int8_mb"] == pytest.approx(Path(result["int8_path"]).stat().st_size / 1e6, abs=1e-3)
    assert result["int8_mb"] < result["fp32_mb"]
    assert result["parity_max_abs_diff"] <= 1e-4
    assert (tmp_path / "hf" / "config.json").is_file() and (tmp_path / "hf" / "tokenizer.json").is_file()
    assert any((tmp_path / "hf").glob("model.safetensors")) or any((tmp_path / "hf").glob("*.bin"))
    no_q = ou.export_and_quantize_encoder(model, tok, tmp_path / "only.onnx")
    assert no_q["int8_path"] is None and no_q["int8_mb"] is None


def test_ENC_003_preprocess_succeeds_and_leaves_no_stray_files(tiny_exported, tmp_path, monkeypatch, caplog):
    import onnxruntime.quantization.shape_inference as si

    real = si.quant_pre_process
    calls: list[dict] = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(si, "quant_pre_process", spy)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    with caplog.at_level("WARNING", logger="harness_lm.onnx_utils"):
        out = ou.quantize_onnx_int8(tiny_exported, tmp_path / "out" / "q.onnx")
    assert out.is_file()
    assert calls and calls[0].get("auto_merge") is True  # symbolic shape inference runs (no fallback needed)
    assert len(calls) == 1
    assert not any("failed" in r.getMessage() for r in caplog.records)
    assert list(cwd.iterdir()) == []  # ORT debug dumps / external data never land in the caller's CWD
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["q.onnx"]


def test_ENC_003_quantize_falls_back_when_preprocess_fails(tiny_exported, tmp_path, monkeypatch, caplog):
    import onnxruntime.quantization.shape_inference as si

    def boom(*args, **kwargs):
        raise RuntimeError("simulated pre-process failure")

    monkeypatch.setattr(si, "quant_pre_process", boom)
    with caplog.at_level("WARNING", logger="harness_lm.onnx_utils"):
        out = ou.quantize_onnx_int8(tiny_exported, tmp_path / "fallback.onnx")
    assert out.is_file()
    assert any("quant_pre_process failed" in r.getMessage() for r in caplog.records)
    with pytest.raises(FileNotFoundError):
        ou.quantize_onnx_int8(tmp_path / "missing.onnx", tmp_path / "x.onnx")


# ------------------------------------------------------------------------------------------------ ENC-004
QUANT_QUERY = "how does INT8 quantization shrink models"


@pytest.mark.parametrize("key", VARIANT_KEYS)
def test_ENC_004_quantization_query_ranks_quantization_passage(committed_encoders, key):
    from harness_lm.data import DEMO_DOCUMENTS

    enc = committed_encoders[key]
    target = next(i for i, d in enumerate(DEMO_DOCUMENTS) if d.startswith("Dynamic quantization"))
    docs = enc.encode(list(DEMO_DOCUMENTS))
    q = enc.encode([QUANT_QUERY])[0]
    cos = docs @ q
    order = list(np.argsort(-cos, kind="stable"))
    assert order.index(target) < 2, f"{key}: rank {order.index(target) + 1}, cosines {np.round(cos, 3).tolist()}"
    # an off-domain document should not beat the target
    cooking = next(i for i, d in enumerate(DEMO_DOCUMENTS) if d.startswith("Cooking"))
    assert cos[target] > cos[cooking]


# ------------------------------------------------------------------------------------------------ ENC-005
def _load_script():
    spec = importlib.util.spec_from_file_location("quantize_onnx_script", REPO_ROOT / "scripts" / "quantize_onnx.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ENC_005_missing_input_exits_1(tmp_root, capsys):
    script = _load_script()
    assert script.main([]) == 1  # default input does not exist under the temp root
    assert "does not exist" in capsys.readouterr().err
    assert script.main(["--input-model", str(tmp_root / "nope.onnx"), "--output-model", str(tmp_root / "o.onnx")]) == 1
    assert not (tmp_root / "outputs" / "artifact_sizes.json").exists()


def test_ENC_005_quantize_default_paths_records_sizes(tmp_root, tiny_exported, capsys):
    paths = Paths()
    assert paths.root == tmp_root
    paths.distilled_onnx_fp32.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tiny_exported, paths.distilled_onnx_fp32)
    paths.artifact_sizes.write_text(json.dumps({"other": {"keep": True}}), encoding="utf-8")

    script = _load_script()
    assert script.main([]) == 0
    out = capsys.readouterr().out
    assert "MB" in out and "reduction" in out.lower()
    assert paths.distilled_onnx_int8.is_file()

    sizes = json.loads(paths.artifact_sizes.read_text(encoding="utf-8"))
    assert sizes["other"] == {"keep": True}
    rec = sizes["distilled"]
    assert rec["quantization"] == "dynamic QInt8 per-channel"
    assert rec["fp32_mb"] == pytest.approx(paths.distilled_onnx_fp32.stat().st_size / 1e6, abs=1e-3)
    assert rec["int8_mb"] == pytest.approx(paths.distilled_onnx_int8.stat().st_size / 1e6, abs=1e-3)
    assert rec["reduction_pct"] == pytest.approx((1 - rec["int8_mb"] / rec["fp32_mb"]) * 100, abs=0.1)
    assert 0 < rec["reduction_pct"] < 100

    import onnx

    proto = onnx.load(str(paths.distilled_onnx_int8))
    assert any(t.data_type == onnx.TensorProto.INT8 for t in proto.graph.initializer)
    assert any(t.name.endswith("_scale") and len(t.dims) == 1 and t.dims[0] > 1 for t in proto.graph.initializer)


def test_ENC_005_medqa_variant_and_explicit_paths(tmp_root, tiny_exported):
    paths = Paths()
    shutil.copyfile(tiny_exported, paths.medqa_onnx_fp32)
    script = _load_script()
    assert script.main(["--variant", "medqa"]) == 0
    assert paths.medqa_onnx_int8.is_file()
    custom_out = tmp_root / "custom" / "q.onnx"
    assert script.main(["--input-model", str(paths.medqa_onnx_fp32), "--output-model", str(custom_out)]) == 0
    assert custom_out.is_file()
    sizes = json.loads(paths.artifact_sizes.read_text(encoding="utf-8"))
    # a non-shipped output never touches the shipped record; its sizes go next to it
    assert set(sizes) == {"medqa"}
    side = json.loads((custom_out.parent / "artifact_sizes.json").read_text(encoding="utf-8"))
    assert set(side) == {"distilled"}
    # corrupt sizes file is reported, not silently replaced
    paths.artifact_sizes.write_text("[1, 2]", encoding="utf-8")
    assert script.main(["--variant", "medqa"]) == 1
    assert paths.artifact_sizes.read_text(encoding="utf-8") == "[1, 2]"


def test_ENC_005_rationale_variant_records_rationale_key(tmp_root, tiny_exported):
    paths = Paths()
    shutil.copyfile(tiny_exported, paths.rationale_onnx_fp32)
    script = _load_script()
    assert script.main(["--variant", "rationale"]) == 0
    assert paths.rationale_onnx_int8.is_file()
    sizes = json.loads(paths.artifact_sizes.read_text(encoding="utf-8"))
    assert set(sizes) == {"rationale"} and sizes["rationale"]["quantization"] == "dynamic QInt8 per-channel"


# ------------------------------------------------------------------------------------------------ ENC-006
def _varied_texts(n: int) -> list[str]:
    """Deterministic texts of very different lengths (1 to ~150 words) so rows finish out of order."""
    words = [
        "fever",
        "cough",
        "dyspnea",
        "metformin",
        "insulin",
        "aspirin",
        "heparin",
        "tachycardia",
        "pneumonia",
        "sepsis",
        "renal",
        "hepatic",
        "cardiac",
        "murmur",
        "rash",
        "edema",
        "anemia",
        "platelet",
        "biopsy",
        "carcinoma",
    ]
    out = []
    for i in range(n):
        length = 1 + (i * 37) % 150
        out.append(f"Case {i}: " + " ".join(words[(i + k) % len(words)] for k in range(length)))
    return out


@pytest.fixture(scope="module")
def medqa_variant():
    v = _variant("medqa_ft")
    assert v.exists(), f"committed student missing: {v.onnx_path}"
    return v


def test_ENC_006_parallel_equals_sequential_with_progress_contract(medqa_variant):
    import math
    import threading

    session = ou.create_session(medqa_variant.onnx_path)
    tok = Tokenizer.from_file(str(medqa_variant.tokenizer_json))
    tok.no_padding()
    tok.no_truncation()
    before = tok.to_str()
    texts = _varied_texts(200)

    calls: list[tuple[int, int, int]] = []

    def progress(done: int, total: int) -> None:
        calls.append((done, total, threading.get_ident()))

    seq = ou.encode_onnx_texts(texts, tok, session, workers=1)
    par = ou.encode_onnx_texts(texts, tok, session, workers=4, progress=progress)
    assert par.shape == (200, 384) and par.dtype == np.float32
    assert np.array_equal(seq, par)

    total = len(texts)
    step = max(1, min(64, math.ceil(total / 100)))
    assert step == ou.progress_step(total) == 2
    dones = [d for d, _, _ in calls]
    assert all(t == total for _, t, _ in calls)
    assert all(tid == threading.get_ident() for _, _, tid in calls)
    assert dones == sorted(dones)
    assert dones[-1] == total and dones.count(total) == 1
    assert all(d % step == 0 for d in dones[:-1])
    assert dones == list(range(step, total, step)) + [total]
    assert len(calls) <= math.ceil(total / step) + 1
    # the caller's tokenizer is not reconfigured
    assert tok.padding is None and tok.truncation is None and tok.to_str() == before


def test_ENC_006_progress_step_edges_and_sequential_progress(medqa_variant):
    assert [ou.progress_step(n) for n in (0, 1, 99, 100, 101, 250, 6400, 6401, 100_000)] == [
        1,
        1,
        1,
        1,
        2,
        3,
        64,
        64,
        64,
    ]
    session = ou.create_session(medqa_variant.onnx_path)
    tok = Tokenizer.from_file(str(medqa_variant.tokenizer_json))
    for workers in (1, 3):
        calls: list[tuple[int, int]] = []
        out = ou.encode_onnx_texts(
            ["one"], tok, session, workers=workers, progress=lambda d, t, sink=calls: sink.append((d, t))
        )
        assert out.shape == (1, 384) and calls == [(1, 1)]
        calls.clear()
        texts = _varied_texts(7)
        ou.encode_onnx_texts(
            texts, tok, session, batch_size=3, workers=workers, progress=lambda d, t, sink=calls: sink.append((d, t))
        )
        assert calls == [(i, 7) for i in range(1, 8)]
    empty_calls: list[tuple[int, int]] = []
    assert ou.encode_onnx_texts([], tok, session, progress=lambda d, t: empty_calls.append((d, t))).shape == (0, 0)
    assert empty_calls == [(0, 0)]
    with pytest.raises(ValueError):
        ou.encode_onnx_texts(["x"], tok, session, workers=0)


def test_ENC_006_worker_error_propagates_and_pool_stops(medqa_variant):
    inner = ou.create_session(medqa_variant.onnx_path)
    tok = Tokenizer.from_file(str(medqa_variant.tokenizer_json))

    class _Failing(_RecordingSession):
        def run(self, names, feeds):
            if len(self.feeds) >= 5:
                raise RuntimeError("simulated ORT failure")
            return super().run(names, feeds)

    failing = _Failing(inner, declare_token_types=False)
    with pytest.raises(RuntimeError, match="simulated ORT failure"):
        ou.encode_onnx_texts(_varied_texts(300), tok, failing, workers=4)


def test_ENC_006_encoder_parallel_progress_matches_serial(medqa_variant):
    texts = _varied_texts(130)
    with ou.OnnxEncoder.from_variant(medqa_variant, workers=1) as serial:
        a = serial.encode(texts)
    calls: list[tuple[int, int]] = []
    with ou.OnnxEncoder.from_variant(medqa_variant, workers=4) as parallel:
        assert parallel.workers == 4
        b = parallel.encode(texts, progress=lambda d, t: calls.append((d, t)))
    assert np.array_equal(a, b)
    assert calls == [(d, 130) for d in range(2, 130, 2)] + [(130, 130)]


# ------------------------------------------------------------------------------------------------ ENC-007
def test_ENC_007_session_options_and_workers_default(medqa_variant, monkeypatch):
    import onnxruntime as ort

    enc = ou.OnnxEncoder.from_variant(medqa_variant, workers=4)
    opts = enc.session.get_session_options()
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert enc.session.get_providers() == ["CPUExecutionProvider"]
    enc.close()
    single = ou.OnnxEncoder.from_variant(medqa_variant, workers=1)
    assert single.session.get_session_options().intra_op_num_threads == 0  # ORT default (all cores)
    assert single.session.get_session_options().inter_op_num_threads == 1
    single.close()
    monkeypatch.setenv("HARNESS_LM_ENCODE_WORKERS", "3")
    from_env = ou.OnnxEncoder.from_variant(medqa_variant)
    assert from_env.workers == 3
    from_env.close()
    with pytest.raises(ValueError):
        ou.OnnxEncoder.from_variant(medqa_variant, workers=0)


def test_ENC_007_concurrent_encodes_equal_serial(medqa_variant):
    from concurrent.futures import ThreadPoolExecutor

    enc = ou.OnnxEncoder.from_variant(medqa_variant, workers=4)
    batches = [_varied_texts(40 + 7 * i)[i:] for i in range(8)]
    serial = [enc.encode(b) for b in batches]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(enc.encode, batches))
    for s, c in zip(serial, concurrent, strict=True):
        assert np.array_equal(s, c)
    enc.close()


def test_ENC_007_no_whole_call_lock_and_close_waits(medqa_variant):
    import threading
    import time

    enc = ou.OnnxEncoder.from_variant(medqa_variant, workers=2)
    reference = enc.encode(["chest pain radiating to the left arm"])
    entered = threading.Event()
    release = threading.Event()
    big_result: dict[str, object] = {}

    def blocking_progress(done: int, total: int) -> None:
        if not entered.is_set():
            entered.set()
            release.wait(timeout=60)

    def big() -> None:
        try:
            texts = [f"note {i}: fever and cough" for i in range(2000)]
            big_result["out"] = enc.encode(texts, progress=blocking_progress)
        except BaseException as exc:  # surfaced by the assertions below
            big_result["error"] = exc

    worker = threading.Thread(target=big, daemon=True)
    worker.start()
    try:
        assert entered.wait(timeout=60), "the large encode never reported progress"
        start = time.perf_counter()
        small = enc.encode(["chest pain radiating to the left arm"])
        assert time.perf_counter() - start < 10.0
        assert np.array_equal(small, reference)

        # close() must wait for the in-flight (blocked) call
        closer = threading.Thread(target=enc.close, daemon=True)
        closer.start()
        closer.join(timeout=0.5)
        assert closer.is_alive(), "close() returned while an encode was still in flight"
        assert enc.session is not None
    finally:
        release.set()
    worker.join(timeout=120)
    closer.join(timeout=60)
    assert not worker.is_alive() and not closer.is_alive()
    assert "error" not in big_result
    assert big_result["out"].shape == (2000, 384)  # type: ignore[union-attr]
    assert enc.session is None and enc.closed
    enc.close()  # idempotent
    with pytest.raises(RuntimeError):
        enc.encode(["after close"])
