"""GPU tier: CUDA training step and validation of the artifacts written by the real training runs (GPU-002..GPU-004).

Every test is marked ``gpu``. They run on the human's CUDA training machine after
``python scripts/distill.py`` and ``download_medqa.py`` + ``preprocess_medqa.py`` + ``finetune_medqa.py``.
Missing CUDA or missing artifacts fail (never skip) with a message naming the command to run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from harness_lm.config import Paths

pytestmark = pytest.mark.gpu

DISTILL_SCHEMA = "harness-lm.distill.v2"
MEDQA_FT_SCHEMA = "harness-lm.medqa-ft.v2"
PARITY_TEXTS = (
    "What are the symptoms of iron deficiency anemia?",
    "Statins lower LDL cholesterol by inhibiting HMG-CoA reductase.",
    "A 45-year-old man presents with crushing chest pain radiating to the left arm.",
    "Vitamin D supplementation and bone mineral density in older adults.",
    "INT8 quantization shrinks models for edge devices.",
)


def _require_cuda():
    import torch

    if not torch.cuda.is_available():
        pytest.fail(
            f"CUDA is not available to torch {torch.__version__} (cuda build: {torch.version.cuda}). GPU tests run "
            "on the training machine: install the CUDA torch build from requirements-gpu.txt and check with "
            "`python scripts/check_gpu.py`."
        )
    return torch


def _read_json(path: Path, produced_by: str) -> dict:
    if not path.is_file():
        pytest.fail(f"{path} not found; produce it on the GPU machine with `{produced_by}`.")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict), f"{path} does not hold a JSON object"
    return doc


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ------------------------------------------------------------------------------------------------ GPU-002
def test_GPU_002_amp_training_step_relational_kd_and_mnrl(tiny_bert_dir: Path) -> None:
    torch = _require_cuda()
    from transformers import AutoModel, AutoTokenizer

    from harness_lm import training

    training.set_seed(0)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(str(tiny_bert_dir))
    student = AutoModel.from_pretrained(str(tiny_bert_dir)).to(device).train()
    teacher = AutoModel.from_pretrained(str(tiny_bert_dir)).to(device).eval()

    queries = ["fever and neck stiffness", "chest pain on exertion", "low hemoglobin and fatigue"]
    positives = ["Ceftriaxone", "Nitroglycerin", "Iron supplementation"]
    negatives = [["Aspirin", "Ceftriaxone"], ["Metformin", "Insulin"], ["Vitamin C", "Folate"]]  # row 0 has a dup
    neg_cols = [[row[k] for row in negatives] for k in range(2)]

    def enc(model, texts, grad):
        return training.encode_hf(model, tokenizer, texts, device=device, max_length=32, grad=grad, amp=True)

    for name in ("relational_kd", "mnrl"):
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda")
        before = {n: p.detach().clone() for n, p in student.named_parameters()}
        optimizer.zero_grad(set_to_none=True)
        q = enc(student, queries, grad=True)
        p = enc(student, positives, grad=True)
        assert q.device.type == "cuda" and q.requires_grad and q.dtype == torch.float32
        if name == "relational_kd":
            t_q, t_p = enc(teacher, queries, grad=False), enc(teacher, positives, grad=False)
            assert not t_q.requires_grad
            loss = training.relational_kd_loss(q, p, t_q, t_p)
        else:
            negs = [enc(student, col, grad=True) for col in neg_cols]
            loss = training.mnrl_loss(q, p, negs, positives, negatives)
        assert torch.isfinite(loss).item(), f"{name} loss is not finite: {loss}"
        assert loss.item() >= 0.0
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grads = [prm.grad for prm in student.parameters() if prm.requires_grad]
        assert grads and all(g is not None for g in grads[:4]), f"{name}: missing gradients"
        assert any(g is not None and g.abs().sum().item() > 0 for g in grads), f"{name}: all gradients are zero"
        assert all(torch.isfinite(g).all().item() for g in grads if g is not None), f"{name}: non-finite gradients"
        scaler.step(optimizer)
        scaler.update()
        changed = any(not torch.equal(before[n], prm.detach()) for n, prm in student.named_parameters())
        assert changed, f"{name}: the optimizer step did not update any parameter"


# ------------------------------------------------------------------------------------------------ GPU-003
def test_GPU_003_distill_metrics_schema_v2_real_run(paths: Paths) -> None:
    m = _read_json(paths.distill_metrics, "python scripts/distill.py")
    assert m.get("schema") == DISTILL_SCHEMA, (
        f"{paths.distill_metrics} is not schema {DISTILL_SCHEMA} (pre-fix file?); re-run `python scripts/distill.py`"
    )
    ds = m["dataset"]
    assert ds["synthetic"] is False
    assert ds["train"] == "beir/nfcorpus/train"
    assert ds["select"] == "beir/nfcorpus/dev"
    assert ds["report"] == "beir/nfcorpus/test"
    assert _finite_number(m["baseline_dev_mrr_at_10"])
    assert m["history"] and all("phase" in h and "epoch" in h and "dev_mrr_at_10" in h for h in m["history"])
    best = m["best"]
    assert {"phase", "epoch", "dev_mrr_at_10"} <= set(best)
    # the baseline (epoch 0) competes with every epoch; the exported student is the best of all of them
    best_seen = max([m["baseline_dev_mrr_at_10"], *(h["dev_mrr_at_10"] for h in m["history"])])
    assert best["dev_mrr_at_10"] == pytest.approx(best_seen)
    test = m["test"]
    for entry in ("teacher", "student_base", "student_best_fp32", "student_int8_onnx"):
        assert entry in test, f"test section lacks {entry}"
        assert _finite_number(test[entry]["mrr_at_10"]) and _finite_number(test[entry]["ndcg_at_10"])
        assert 0.0 <= test[entry]["mrr_at_10"] <= 1.0
    assert isinstance(test["n_queries"], int) and test["n_queries"] > 0
    arts = m["artifacts"]
    assert _finite_number(arts["parity_max_abs_diff"]) and arts["parity_max_abs_diff"] <= 1e-4
    assert 0 < arts["int8_mb"] < arts["fp32_mb"]

    best_file = _read_json(paths.distill_best_metrics, "python scripts/distill.py")
    assert best_file["best_phase"] == best["phase"] and best_file["best_epoch"] == best["epoch"]
    assert best_file["best_dev_mrr_at_10"] == pytest.approx(best["dev_mrr_at_10"])

    sizes = _read_json(paths.artifact_sizes, "python scripts/distill.py")
    assert "distilled" in sizes, f"{paths.artifact_sizes} has no 'distilled' entry"
    assert sizes["distilled"]["int8_mb"] == pytest.approx(arts["int8_mb"])
    assert sizes["distilled"]["fp32_mb"] == pytest.approx(arts["fp32_mb"])
    assert paths.distilled_onnx_int8.stat().st_size / 1e6 == pytest.approx(arts["int8_mb"], rel=1e-3)


def test_GPU_003_int8_onnx_matches_saved_best_student(paths: Paths) -> None:
    from transformers import AutoModel, AutoTokenizer

    from harness_lm.onnx_utils import OnnxEncoder
    from harness_lm.training import encode_hf

    int8, hf_dir = paths.distilled_onnx_int8, paths.distilled_hf
    assert int8.is_file(), f"{int8} missing; run `python scripts/distill.py`"
    weights = [hf_dir / n for n in ("model.safetensors", "pytorch_model.bin")]
    if not any(w.is_file() for w in weights):
        pytest.fail(f"no student weights in {hf_dir}; run `python scripts/distill.py` on this machine first.")
    max_length = int(_read_json(paths.distill_metrics, "python scripts/distill.py")["max_length"]["passage"])

    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir))
    model = AutoModel.from_pretrained(str(hf_dir)).eval()
    ref = encode_hf(model, tokenizer, list(PARITY_TEXTS), device="cpu", max_length=max_length).numpy()
    onnx = OnnxEncoder(int8, hf_dir, max_length=max_length).encode(list(PARITY_TEXTS))
    assert onnx.shape == ref.shape
    cos = np.sum(onnx * ref, axis=1) / (np.linalg.norm(onnx, axis=1) * np.linalg.norm(ref, axis=1))
    assert float(cos.min()) >= 0.98, f"INT8 ONNX does not come from the saved best student: cosines {cos}"


# ------------------------------------------------------------------------------------------------ GPU-004
def test_GPU_004_finetune_outputs_valid_and_refreshed(paths: Paths) -> None:
    manifest_path = paths.retriever_manifest
    manifest = _read_json(manifest_path, "python scripts/preprocess_medqa.py")
    assert manifest["source_split"] == "train"
    assert manifest["overlap_with_official_val"] == 0
    assert manifest["overlap_with_official_test"] == 0
    assert manifest["train"] > 0 and manifest["val"] > 0

    m = _read_json(paths.medqa_training_metrics, "python scripts/finetune_medqa.py")
    assert m.get("schema") == MEDQA_FT_SCHEMA, (
        f"{paths.medqa_training_metrics} is not schema {MEDQA_FT_SCHEMA}; re-run `python scripts/finetune_medqa.py`"
    )
    assert m["retriever_split"] == {"train": manifest["train"], "val": manifest["val"]}
    assert isinstance(m["candidate_pool"], int) and m["candidate_pool"] > 0
    assert {"val", "test"} <= set(m["pre_finetune"])
    assert {"step", "val"} <= set(m["best"])
    assert {"mrr_at_10", "recall_at_10", "option_accuracy"} <= set(m["best"]["val"])
    for section in ("test_fp32", "test_int8_onnx"):
        res = m[section]
        assert res is not None, f"{section} is null: finetune_medqa.py did not evaluate on official test"
        for key in ("mrr_at_10", "recall_at_10", "option_accuracy"):
            assert _finite_number(res[key]) and 0.0 <= res[key] <= 1.0, (section, key, res.get(key))
        assert res["n"] > 0
    assert m["test_fp32"]["n"] == m["test_int8_onnx"]["n"]
    arts = m["artifacts"]
    assert _finite_number(arts["parity_max_abs_diff"]) and arts["parity_max_abs_diff"] <= 1e-4

    int8 = paths.medqa_onnx_int8
    assert int8.is_file(), f"{int8} missing; run `python scripts/finetune_medqa.py`"
    assert int8.stat().st_mtime >= manifest_path.stat().st_mtime, (
        f"{int8} is older than {manifest_path}: the shipped MedQA student was not refreshed by finetune_medqa.py"
    )
    assert int8.stat().st_size / 1e6 == pytest.approx(arts["int8_mb"], rel=1e-3)
    sizes = _read_json(paths.artifact_sizes, "python scripts/finetune_medqa.py")
    assert sizes.get("medqa", {}).get("int8_mb") == pytest.approx(arts["int8_mb"])


# ------------------------------------------------------------------------------------------------ GPU-005
def _encoder_entries(doc: dict) -> list[dict]:
    enc = (doc.get("provenance") or {}).get("encoder")
    if isinstance(enc, dict):
        return [enc]
    return [e for e in (enc or []) if isinstance(e, dict)]


def test_GPU_005_results_regenerated_with_retrained_encoders_and_cited(paths: Paths, repo_root: Path) -> None:
    from harness_lm.onnx_utils import file_sha256

    # the encoders must come from the fixed training scripts (schema v2 metrics)
    distill = _read_json(paths.distill_metrics, "python scripts/distill.py")
    assert distill.get("schema") == DISTILL_SCHEMA, "distilled student not retrained; run `python scripts/distill.py`"
    ft = _read_json(paths.medqa_training_metrics, "python scripts/finetune_medqa.py")
    assert ft.get("schema") == MEDQA_FT_SCHEMA, "MedQA student not retrained; run `python scripts/finetune_medqa.py`"
    current = {
        "medqa_ft": file_sha256(paths.medqa_onnx_int8, prefix=16),
        "distilled": file_sha256(paths.distilled_onnx_int8, prefix=16),
    }

    rag = _read_json(paths.medqa_eval_results, "harness-lm eval-medqa --eval-split test --corpus-split train")
    assert rag.get("schema") == "harness-lm.results.v1"
    assert rag.get("eval_split") == "test" and rag.get("corpus_split") == "train", (
        "results/medqa_rag_eval.json must be the test-split run with the train case memory"
    )
    assert rag["leakage_check"]["overlap"] == 0
    rag_hashes = {e.get("onnx_sha256") for e in _encoder_entries(rag)}
    assert rag_hashes & set(current.values()), (
        f"{paths.medqa_eval_results} was produced with another encoder {rag_hashes}; current INT8 files are "
        f"{current}. Re-run `harness-lm eval-medqa` after retraining."
    )

    ret = _read_json(paths.retriever_eval_results, "python scripts/eval_retriever.py --split test")
    ret_hashes = {e.get("onnx_sha256") for e in _encoder_entries(ret)}
    assert set(current.values()) <= ret_hashes, (
        f"{paths.retriever_eval_results} does not cover the current encoders {current} (has {ret_hashes}); "
        "re-run `python scripts/eval_retriever.py --split test`."
    )

    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    for rel in ("results/medqa_rag_eval.json", "results/retriever_eval.json"):
        assert rel in readme, f"README.md does not cite {rel}"
