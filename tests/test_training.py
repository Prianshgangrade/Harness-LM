"""Tests for harness_lm.training (TRN-001..006: pure loss / pooling / step math) and training scripts (TRN-007+).

Sections are grouped by feature id; the training-scripts tests (TRN-007..010) are appended at the end.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
import transformers

from harness_lm import training
from harness_lm.config import BGE_QUERY_INSTRUCTION


# ------------------------------------------------------------------------------------------------ helpers
@pytest.fixture(scope="module")
def tiny_bert(tiny_bert_dir):
    """(model in eval mode, tokenizer) loaded from the conftest tiny random BERT."""
    tok = transformers.AutoTokenizer.from_pretrained(str(tiny_bert_dir))
    model = transformers.AutoModel.from_pretrained(str(tiny_bert_dir)).eval()
    return model, tok


class _TokenizerSpy:
    """Wraps a tokenizer and records every list of texts it is called with."""

    def __init__(self, tok):
        self.tok = tok
        self.calls: list[list[str]] = []

    def __call__(self, texts, **kwargs):
        self.calls.append(list(texts))
        return self.tok(texts, **kwargs)


TEXTS = [
    "aspirin",
    "Which antibiotic treats community acquired pneumonia in an outpatient adult?",
    "beta blockers reduce mortality after myocardial infarction",
    "x",
    "A 45-year-old man presents with crushing chest pain radiating to the left arm and diaphoresis.",
]


# ------------------------------------------------------------------------------------------------ TRN-001
def test_TRN_001_pool_mean_and_cls_with_padding_manual():
    torch.manual_seed(0)
    hidden = torch.randn(3, 5, 4)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    mean = training.pool(hidden, mask, "mean")
    expected = torch.stack(
        [hidden[0, :3].mean(0), hidden[1].mean(0), hidden[2, 0]],
    )
    assert torch.allclose(mean, expected, atol=1e-6)
    # padding values must not leak into the mean
    hidden2 = hidden.clone()
    hidden2[0, 3:] = 1e6
    assert torch.allclose(training.pool(hidden2, mask, "mean"), expected, atol=1e-6)
    cls = training.pool(hidden, mask, "cls")
    assert torch.equal(cls, hidden[:, 0])
    # all-zero mask: clamp count >= 1 -> zeros, never NaN
    zero = training.pool(hidden, torch.zeros(3, 5, dtype=torch.long), "mean")
    assert torch.isfinite(zero).all() and torch.count_nonzero(zero) == 0
    with pytest.raises(ValueError):
        training.pool(hidden, mask, "max")  # type: ignore[arg-type]


def test_TRN_001_encode_hf_matches_manual_pooling_on_padded_batch(tiny_bert):
    model, tok = tiny_bert
    texts = TEXTS[:3]
    enc = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    assert (enc["attention_mask"] == 0).any(), "batch must actually contain padding"
    with torch.no_grad():
        hs = model(**enc).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).float()
    manual_mean = (hs * m).sum(1) / m.sum(1)
    manual_cls = hs[:, 0]

    got_mean = training.encode_hf(model, tok, texts, device="cpu", max_length=64, pooling="mean", normalize=False)
    got_cls = training.encode_hf(model, tok, texts, device="cpu", max_length=64, pooling="cls", normalize=False)
    assert torch.allclose(got_mean, manual_mean, atol=1e-5)
    assert torch.allclose(got_cls, manual_cls, atol=1e-5)
    assert not torch.allclose(got_mean, got_cls, atol=1e-3)

    got_norm = training.encode_hf(model, tok, texts, device="cpu", max_length=64)
    assert torch.allclose(got_norm, F.normalize(manual_mean, dim=-1), atol=1e-5)
    assert torch.allclose(got_norm.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert got_norm.dtype == torch.float32 and not got_norm.requires_grad


def test_TRN_001_encode_hf_is_batch_invariant(tiny_bert):
    model, tok = tiny_bert
    full = training.encode_hf(model, tok, TEXTS, device="cpu", max_length=64, batch_size=len(TEXTS))
    one = training.encode_hf(model, tok, TEXTS, device="cpu", max_length=64, batch_size=1)
    two = training.encode_hf(model, tok, TEXTS, device="cpu", max_length=64, batch_size=2)
    assert full.shape == (len(TEXTS), model.config.hidden_size)
    assert torch.allclose(full, one, atol=1e-5)
    assert torch.allclose(full, two, atol=1e-5)


def test_TRN_001_encode_hf_grad_flag(tiny_bert):
    model, tok = tiny_bert
    out = training.encode_hf(model, tok, TEXTS[:2], device="cpu", max_length=32, grad=True)
    assert out.requires_grad
    out.sum().backward()
    assert any(p.grad is not None for p in model.parameters())
    model.zero_grad(set_to_none=True)


def test_TRN_001_teacher_encode_cls_and_instruction_for_queries_only(tiny_bert):
    model, tok = tiny_bert
    texts = TEXTS[:3]

    spy = _TokenizerSpy(tok)
    q = training.teacher_encode(model, spy, texts, is_query=True, device="cpu", max_length=64)
    assert spy.calls == [[BGE_QUERY_INSTRUCTION + t for t in texts]]
    expected_q = training.encode_hf(
        model, tok, [BGE_QUERY_INSTRUCTION + t for t in texts], device="cpu", max_length=64, pooling="cls"
    )
    assert torch.allclose(q, expected_q, atol=1e-6)

    spy = _TokenizerSpy(tok)
    p = training.teacher_encode(model, spy, texts, is_query=False, device="cpu", max_length=64)
    assert spy.calls == [list(texts)]
    expected_p = training.encode_hf(model, tok, texts, device="cpu", max_length=64, pooling="cls")
    assert torch.allclose(p, expected_p, atol=1e-6)
    # CLS, not mean
    mean_p = training.encode_hf(model, tok, texts, device="cpu", max_length=64, pooling="mean")
    assert not torch.allclose(p, mean_p, atol=1e-3)
    assert torch.allclose(p.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert not torch.allclose(q, p, atol=1e-4)


# ------------------------------------------------------------------------------------------------ TRN-002
def test_TRN_002_relational_kd_zero_when_scores_match_across_dims():
    torch.manual_seed(1)
    # teacher 1024-d, student 384-d with identical score matrices: embed student in a subspace of teacher.
    s_q = F.normalize(torch.randn(4, 384), dim=-1)
    s_p = F.normalize(torch.randn(6, 384), dim=-1)
    t_q = torch.cat([s_q, torch.zeros(4, 640)], dim=1)
    t_p = torch.cat([s_p, torch.zeros(6, 640)], dim=1)
    loss = training.relational_kd_loss(s_q, s_p, t_q, t_p)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_TRN_002_relational_kd_positive_matches_manual_and_backprops():
    torch.manual_seed(2)
    s_q = torch.randn(4, 384, requires_grad=True)
    s_p = torch.randn(4, 384, requires_grad=True)
    t_q = torch.randn(4, 1024, requires_grad=True)
    t_p = torch.randn(4, 1024)
    T = 0.1
    loss = training.relational_kd_loss(s_q, s_p, t_q, t_p, temperature=T)
    st = torch.softmax(t_q.detach() @ t_p.T / T, dim=-1)
    ls = torch.log_softmax(s_q.detach() @ s_p.detach().T / T, dim=-1)
    manual = (st * (st.clamp_min(1e-30).log() - ls)).sum() / 4
    assert loss.item() > 0
    assert loss.item() == pytest.approx(manual.item(), rel=1e-4, abs=1e-6)
    loss.backward()
    assert s_q.grad is not None and s_q.grad.abs().sum() > 0
    assert s_p.grad is not None and s_p.grad.abs().sum() > 0
    assert t_q.grad is None  # teacher detached


# ------------------------------------------------------------------------------------------------ TRN-003
def _manual_mnrl(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = logits.masked_fill(mask, -1e4)
    rows = []
    for i in range(masked.shape[0]):
        rows.append(-(masked[i, i] - torch.logsumexp(masked[i], dim=0)))
    return torch.stack(rows).mean()


def test_TRN_003_mnrl_masks_duplicate_positive_in_negatives_and_positives():
    torch.manual_seed(3)
    B, d, T = 3, 8, 0.05
    q = F.normalize(torch.randn(B, d), dim=-1)
    p = F.normalize(torch.randn(B, d), dim=-1)
    n0 = F.normalize(torch.randn(B, d), dim=-1)
    n1 = F.normalize(torch.randn(B, d), dim=-1)
    # row 0's positive text appears as hard negative of row 1 AND as the positive of row 2 (normalisation differs)
    positives_text = ["Ceftriaxone", "Metformin", "  ceftriaxone "]
    negatives_text = [["Insulin", "Aspirin"], ["Warfarin", "CEFTRIAXONE"], ["Heparin", "Digoxin"]]
    loss = training.mnrl_loss(q, p, [n0, n1], positives_text, negatives_text, temperature=T)

    C = torch.cat([p, n0, n1], dim=0)  # columns: p0 p1 p2 | n0[0..2] | n1[0..2]
    logits = q @ C.T / T
    mask = torch.zeros(B, 3 * B, dtype=torch.bool)
    # row 0 (ceftriaxone): mask p2 (col 2) and row1's 2nd negative n1[1] (col 3*... = 6 + 1 = 7)
    mask[0, 2] = True
    mask[0, 7] = True
    # row 2 (ceftriaxone): mask p0 (col 0) and n1[1] (col 7); own column 2 stays
    mask[2, 0] = True
    mask[2, 7] = True
    expected = _manual_mnrl(logits, mask)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)

    # without masking the loss is different (the test would catch the old positives-only masking)
    unmasked = F.cross_entropy(logits, torch.arange(B))
    old_mask = torch.zeros_like(mask)
    old_mask[0, 2] = old_mask[2, 0] = True
    old = _manual_mnrl(logits, old_mask)
    assert abs(loss.item() - unmasked.item()) > 1e-4
    assert abs(loss.item() - old.item()) > 1e-4


def test_TRN_003_mnrl_own_negative_equal_to_positive_is_masked_and_backprops():
    torch.manual_seed(4)
    B, d = 2, 6
    q = torch.randn(B, d, requires_grad=True)
    p = torch.randn(B, d)
    n0 = torch.randn(B, d)
    loss = training.mnrl_loss(q, p, [n0], ["a b", "c"], [["A  B"], ["d"]], temperature=1.0)
    logits = q.detach() @ torch.cat([p, n0]).T
    mask = torch.zeros(B, 2 * B, dtype=torch.bool)
    mask[0, 2] = True  # row 0's own hard negative has the same normalised text as its positive
    assert loss.item() == pytest.approx(_manual_mnrl(logits, mask).item(), rel=1e-5)
    loss.backward()
    assert q.grad is not None


def test_TRN_003_mnrl_no_duplicates_equals_plain_cross_entropy():
    torch.manual_seed(5)
    q, p, n = torch.randn(4, 5), torch.randn(4, 5), torch.randn(4, 5)
    loss = training.mnrl_loss(q, p, [n], list("abcd"), [["e"], ["f"], ["g"], ["h"]], temperature=0.5)
    ref = F.cross_entropy(q @ torch.cat([p, n]).T / 0.5, torch.arange(4))
    assert loss.item() == pytest.approx(ref.item(), rel=1e-6)


def test_TRN_003_mnrl_extra_mask_masks_judged_relevant_columns_but_never_own_positive():
    torch.manual_seed(6)
    B, d, T = 3, 6, 0.1
    q, p, n0 = torch.randn(B, d), torch.randn(B, d), torch.randn(B, d)
    texts_p, texts_n = ["a", "b", "c"], [["x"], ["y"], ["z"]]
    extra = torch.zeros(B, 2 * B, dtype=torch.bool)
    extra[0, 1] = True  # row 1's positive is judged relevant to row 0's query (qrels) -> not a negative for row 0
    extra[2, 2] = True  # own positive column must stay unmasked even if flagged
    loss = training.mnrl_loss(q, p, [n0], texts_p, texts_n, temperature=T, extra_mask=extra)
    logits = q @ torch.cat([p, n0]).T / T
    mask = torch.zeros(B, 2 * B, dtype=torch.bool)
    mask[0, 1] = True
    assert loss.item() == pytest.approx(_manual_mnrl(logits, mask).item(), rel=1e-5)
    with pytest.raises(ValueError, match="extra_mask"):
        training.mnrl_loss(q, p, [n0], texts_p, texts_n, extra_mask=torch.zeros(B, B, dtype=torch.bool))


def test_TRN_003_margin_losses_match_manual():
    torch.manual_seed(6)
    q, p = torch.randn(3, 4), torch.randn(3, 4)
    negs = [torch.randn(3, 4), torch.randn(3, 4)]
    s_pos = (q * p).sum(-1)
    s_negs = torch.stack([(q * n).sum(-1) for n in negs], 1)
    t_pos, t_negs = torch.randn(3), torch.randn(3, 2)
    mm = training.margin_mse_loss(q, p, negs, t_pos, t_negs)
    ref = ((s_pos[:, None] - s_negs) - (t_pos[:, None] - t_negs)).pow(2).mean()
    assert mm.item() == pytest.approx(ref.item(), rel=1e-5)
    sm = training.soft_margin_loss(q, p, negs, margin=0.15)
    ref_sm = torch.clamp(0.15 - (s_pos[:, None] - s_negs), min=0).mean()
    assert sm.item() == pytest.approx(ref_sm.item(), rel=1e-5)


# ------------------------------------------------------------------------------------------------ TRN-004
@pytest.mark.parametrize(
    ("num_batches", "grad_accum", "expected"),
    [(10, 4, 3), (8, 4, 2), (1, 4, 1), (0, 4, 0), (7, 1, 7), (9, 8, 2)],
)
def test_TRN_004_optimizer_steps_per_epoch_ceil(num_batches, grad_accum, expected):
    assert training.optimizer_steps_per_epoch(num_batches, grad_accum) == expected
    assert expected == math.ceil(num_batches / grad_accum)


def test_TRN_004_accumulation_divisor_last_partial_window():
    divs = [training.accumulation_divisor(i, 10, 4) for i in range(10)]
    assert divs == [4, 4, 4, 4, 4, 4, 4, 4, 2, 2]
    assert [training.accumulation_divisor(i, 8, 4) for i in range(8)] == [4] * 8
    assert [training.accumulation_divisor(i, 3, 4) for i in range(3)] == [3, 3, 3]
    assert [training.accumulation_divisor(i, 5, 1) for i in range(5)] == [1] * 5
    # each window's divisor sums to 1 per window -> equal weighting of the partial window
    n, g = 11, 4
    weights = [1 / training.accumulation_divisor(i, n, g) for i in range(n)]
    assert sum(weights) == pytest.approx(training.optimizer_steps_per_epoch(n, g))
    with pytest.raises(ValueError):
        training.accumulation_divisor(10, 10, 4)
    with pytest.raises(ValueError):
        training.optimizer_steps_per_epoch(10, 0)


# ------------------------------------------------------------------------------------------------ TRN-005
def test_TRN_005_best_checkpoint_restores_best_not_last():
    model = torch.nn.Linear(3, 2)
    tracker = training.BestCheckpoint(mode="max")
    with torch.no_grad():
        model.weight.fill_(1.0)
    assert tracker.update(0.5, model, step=1) is True
    with torch.no_grad():
        model.weight.fill_(2.0)  # in-place change must not alter the stored copy
    assert tracker.update(0.4, model, step=2) is False
    with torch.no_grad():
        model.weight.fill_(3.0)
    assert tracker.update(0.5, model, step=3) is False  # ties are not improvements
    assert tracker.best == 0.5 and tracker.best_step == 1
    tracker.restore(model)
    assert torch.all(model.weight == 1.0)


def test_TRN_005_best_checkpoint_min_mode_and_errors():
    model = torch.nn.Linear(2, 2)
    tracker = training.BestCheckpoint(mode="min")
    assert tracker.best is None and tracker.best_step is None
    with pytest.raises(RuntimeError):
        tracker.restore(model)
    with torch.no_grad():
        model.bias.fill_(5.0)
    assert tracker.update(1.0, model, "e1")
    with torch.no_grad():
        model.bias.fill_(7.0)
    assert tracker.update(0.3, model, "e2")
    with torch.no_grad():
        model.bias.fill_(9.0)
    assert not tracker.update(0.9, model, "e3")
    tracker.restore(model)
    assert torch.all(model.bias == 7.0) and tracker.best_step == "e2"
    with pytest.raises(ValueError):
        training.BestCheckpoint(mode="avg")


def test_TRN_005_best_checkpoint_on_tiny_bert(tiny_bert_dir):
    model = transformers.AutoModel.from_pretrained(str(tiny_bert_dir))
    tracker = training.BestCheckpoint()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    tracker.update(0.9, model, 0)
    with torch.no_grad():
        for prm in model.parameters():
            prm.add_(1.0)
    tracker.update(0.1, model, 1)
    tracker.restore(model)
    for k, v in model.state_dict().items():
        assert torch.equal(v, original[k]), k


# ------------------------------------------------------------------------------------------------ TRN-006
def test_TRN_006_digest_texts_sensitive_to_content_order_and_boundaries():
    base = training.digest_texts(["ab", "c"])
    assert len(base) == 64 and all(ch in "0123456789abcdef" for ch in base)
    assert training.digest_texts(iter(["ab", "c"])) == base
    assert training.digest_texts(["a", "bc"]) != base  # length-prefixed: boundaries matter
    assert training.digest_texts(["abc"]) != base
    assert training.digest_texts(["c", "ab"]) != base
    assert training.digest_texts(["ab", "c", ""]) != base
    assert training.digest_texts(["ab", "ç"]) != base
    assert training.digest_texts([]) != training.digest_texts([""])


def test_TRN_006_teacher_cache_key_changes_with_every_argument():
    d = training.digest_texts(["q1", "q2"])
    args = dict(texts_digest=d, model="BAAI/bge-large-en-v1.5", max_length=256, pooling="cls", instruction=None)
    base = training.teacher_cache_key(**args)
    assert base == training.teacher_cache_key(**args)
    variants = [
        {"texts_digest": training.digest_texts(["q1", "q3"])},
        {"model": "BAAI/bge-base-en-v1.5"},
        {"max_length": 512},
        {"pooling": "mean"},
        {"instruction": BGE_QUERY_INSTRUCTION},
        {"instruction": ""},
    ]
    keys = {base}
    for change in variants:
        key = training.teacher_cache_key(**{**args, **change})
        assert key != base, change
        keys.add(key)
    assert len(keys) == len(variants) + 1


def test_TRN_006_set_seed_is_reproducible():
    import random

    import numpy as np

    training.set_seed(123)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    training.set_seed(123)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b


# ================================================================================================ training scripts
# TRN-007..010: scripts/distill.py, scripts/finetune_medqa.py, scripts/search_compare.py run on CPU with the tiny
# random BERT from conftest (never BGE / MiniLM downloads). Each script is imported from its file.
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
PROBE_TEXTS = ["beta blockers after a heart attack", "Metformin lowers blood sugar in type two diabetes.", "x"]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_trn_script_{name}_{uuid.uuid4().hex}", SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _encode_dir(model_dir, texts, max_length=64):
    """Mean-pooled unit embeddings of `texts` with the HF model saved in `model_dir`."""
    tok = transformers.AutoTokenizer.from_pretrained(str(model_dir))
    model = transformers.AutoModel.from_pretrained(str(model_dir)).eval()
    return training.encode_hf(model, tok, texts, device="cpu", max_length=max_length).numpy()


def _probe(model, tok):
    return training.encode_hf(model, tok, PROBE_TEXTS, device="cpu", max_length=64).numpy().copy()


def _files_under(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


class _SequencedEval:
    """Deterministic selection metric: returns `values[i]` on the i-th call and snapshots the model each time."""

    def __init__(self, values, extra=None):
        self.values = list(values)
        self.extra = extra or {}
        self.snapshots: list[np.ndarray] = []

    def __call__(self, model, tokenizer, *args, **kwargs):
        was_training = model.training
        model.eval()  # like the real evaluators: no dropout while measuring
        self.snapshots.append(_probe(model, tokenizer))
        model.train(was_training)
        i = len(self.snapshots) - 1
        value = self.values[i] if i < len(self.values) else 0.0
        return {"mrr_at_10": value, **self.extra}


# ------------------------------------------------------------------------------------------------ TRN-007
def test_TRN_007_synthetic_splits_are_deterministic_and_query_disjoint():
    distill = _load_script("distill")
    train, dev, test = distill.build_synthetic_splits()
    again = distill.build_synthetic_splits()
    assert train.queries == again[0].queries and test.qrels == again[2].qrels
    assert train.corpus == dev.corpus == test.corpus
    q = [set(s.queries.values()) for s in (train, dev, test)]
    assert not (q[0] & q[1]) and not (q[0] & q[2]) and not (q[1] & q[2])
    for split in (train, dev, test):
        assert split.judged_queries() == list(split.queries)
        qid = next(iter(split.queries))
        assert split.qrels[qid][split.positives(qid)[0]] == 2  # own passage ranked first among positives


def test_TRN_007_ndcg_and_retrieval_metrics_match_manual():
    distill = _load_script("distill")
    grades = {"a": 2, "b": 1}
    assert distill.ndcg_at_k(["a", "b", "c"], grades) == pytest.approx(1.0)
    ideal = 2 / math.log2(2) + 1 / math.log2(3)
    assert distill.ndcg_at_k(["b", "a"], grades) == pytest.approx((1 / math.log2(2) + 2 / math.log2(3)) / ideal)
    assert distill.ndcg_at_k(["c", "d"], grades) == 0.0
    assert distill.ndcg_at_k(["c"] * 10 + ["a"], grades, k=10) == 0.0  # beyond the cut-off
    split = distill.RetrievalSplit(
        "t", {"q1": "x", "q2": "y"}, {"a": "A", "b": "B", "c": "C"}, {"q1": {"a": 1, "c": 0}, "q2": {"c": 2}}
    )
    m = distill.retrieval_metrics([["b", "a"], ["c"]], split, ["q1", "q2"])
    assert m["mrr_at_10"] == pytest.approx((0.5 + 1.0) / 2)
    # rank_corpus: inner-product ranking, stable on ties
    q = np.array([[1.0, 0.0]], dtype=np.float32)
    d = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    assert distill.rank_corpus(q, d, ["x", "y", "z"], k=2) == [["y", "z"]]


def test_TRN_007_real_evaluate_dev_on_tiny_student(tiny_bert, empty_root):
    distill = _load_script("distill")
    model, tok = tiny_bert
    _, dev, _ = distill.build_synthetic_splits()
    args = distill.build_parser().parse_args(["--synthetic", "--eval-batch-size", "16"])
    m = distill.evaluate_dev(model, tok, dev, device="cpu", args=args)
    assert 0.0 < m["mrr_at_10"] <= 1.0 and 0.0 < m["ndcg_at_10"] <= 1.0
    assert m["n_queries"] == len(dev.queries) and m["n_docs"] == len(dev.corpus)


def _distill_argv(tiny_bert_dir, *extra):
    return [
        "--synthetic",
        "--teacher-model",
        str(tiny_bert_dir),
        "--student-model",
        str(tiny_bert_dir),
        "--device",
        "cpu",
        "--batch-size",
        "8",
        "--lr",
        "1e-3",
        "--max-train-queries",
        "24",
        "--max-eval-queries",
        "12",
        "--query-max-length",
        "32",
        "--passage-max-length",
        "64",
        "--phase1-epochs",
        "1",
        "--phase2-epochs",
        "2",
        *extra,
    ]


def test_TRN_007_distill_synthetic_restores_best_epoch_and_exports_it(tiny_bert_dir, empty_root, monkeypatch, capsys):
    distill = _load_script("distill")
    # baseline, phase1 e1 (best), phase2 e1, phase2 e2: a later epoch is worse, so last != best
    fake = _SequencedEval([0.10, 0.90, 0.30, 0.50], extra={"ndcg_at_10": 0.0})
    monkeypatch.setattr(distill, "evaluate_dev", fake)
    assert distill.main(_distill_argv(tiny_bert_dir)) == 0
    assert len(fake.snapshots) == 4

    out = empty_root / "outputs" / "harness_lm_synthetic"
    files = _files_under(empty_root)
    assert all(f == "pyproject.toml" or f.startswith("outputs/harness_lm_synthetic/") for f in files), files
    assert (
        not (empty_root / "outputs" / "harness_lm").exists()
        and not (empty_root / "outputs" / "artifact_sizes.json").exists()
    )

    metrics = json.loads((out / "training_metrics.json").read_text(encoding="utf-8"))
    assert metrics["schema"] == "harness-lm.distill.v2"
    assert metrics["dataset"]["synthetic"] is True
    assert set(metrics["dataset"]) >= {"train", "select", "report", "synthetic"}
    assert metrics["teacher"] == str(tiny_bert_dir) and metrics["student"] == str(tiny_bert_dir)
    assert metrics["max_length"] == {"query": 32, "passage": 64}
    assert metrics["baseline_dev_mrr_at_10"] == pytest.approx(0.10)
    assert [(h["phase"], h["epoch"]) for h in metrics["history"]] == [
        ("phase1-kd", 1),
        ("phase2-contrastive", 1),
        ("phase2-contrastive", 2),
    ]
    assert [h["dev_mrr_at_10"] for h in metrics["history"]] == pytest.approx([0.9, 0.3, 0.5])
    assert all(math.isfinite(h["train_loss"]) and h["train_loss"] >= 0 for h in metrics["history"])
    assert metrics["best"] == {"phase": "phase1-kd", "epoch": 1, "dev_mrr_at_10": pytest.approx(0.9)}
    test = metrics["test"]
    for name in ("teacher", "student_base", "student_best_fp32", "student_int8_onnx"):
        assert set(test[name]) == {"mrr_at_10", "ndcg_at_10"}
        assert 0.0 <= test[name]["mrr_at_10"] <= 1.0 and 0.0 <= test[name]["ndcg_at_10"] <= 1.0
    assert test["n_queries"] == 12
    assert abs(test["student_int8_onnx"]["mrr_at_10"] - test["student_best_fp32"]["mrr_at_10"]) < 0.25
    art = metrics["artifacts"]
    assert art["fp32_mb"] > 0 and 0 < art["int8_mb"] < art["fp32_mb"] and art["parity_max_abs_diff"] <= 1e-4
    best = json.loads((out / "best_metrics.json").read_text(encoding="utf-8"))
    assert best == {"best_phase": "phase1-kd", "best_epoch": 1, "best_dev_mrr_at_10": pytest.approx(0.9)}
    sizes = json.loads((out / "artifact_sizes.json").read_text(encoding="utf-8"))
    assert sizes["distilled"]["int8_mb"] == art["int8_mb"]

    # exported weights are the restored BEST epoch (snapshot 1), not the last one (snapshot 3)
    saved = _encode_dir(out / "student_hf", PROBE_TEXTS)
    np.testing.assert_allclose(saved, fake.snapshots[1], atol=1e-5)
    assert np.abs(saved - fake.snapshots[3]).max() > 1e-4, "training did not change the weights; test is vacuous"
    from harness_lm.onnx_utils import OnnxEncoder

    onnx_fp32 = OnnxEncoder(out / "student_onnx" / "student_encoder.onnx", out / "student_hf", max_length=64)
    np.testing.assert_allclose(onnx_fp32.encode(PROBE_TEXTS), saved, atol=1e-4)
    int8 = OnnxEncoder(out / "student_onnx" / "student_encoder_quantized.onnx", out / "student_hf", max_length=64)
    assert int8.encode(PROBE_TEXTS).shape == saved.shape
    assert "Best: phase1-kd epoch 1" in capsys.readouterr().out


def test_TRN_007_distill_exports_base_weights_when_training_never_beats_baseline(
    tiny_bert_dir, empty_root, monkeypatch, capsys
):
    distill = _load_script("distill")
    fake = _SequencedEval([0.80, 0.10, 0.20], extra={"ndcg_at_10": 0.0})
    monkeypatch.setattr(distill, "evaluate_dev", fake)
    argv = _distill_argv(tiny_bert_dir, "--phase2-epochs", "1", "--max-eval-queries", "4")
    assert distill.main(argv) == 0
    out = empty_root / "outputs" / "harness_lm_synthetic"
    best = json.loads((out / "best_metrics.json").read_text(encoding="utf-8"))
    assert best["best_phase"] == "baseline" and best["best_epoch"] == 0
    np.testing.assert_allclose(
        _encode_dir(out / "student_hf", PROBE_TEXTS), _encode_dir(tiny_bert_dir, PROBE_TEXTS), atol=1e-5
    )
    assert "BASE weights" in capsys.readouterr().out


def test_TRN_007_synthetic_refuses_shipped_output_dir(empty_root, capsys):
    from harness_lm.config import Paths

    distill = _load_script("distill")
    assert distill.main(["--synthetic", "--output-dir", str(Paths().distill_dir)]) == 2
    assert "shipped" in capsys.readouterr().err
    assert _files_under(empty_root) == ["pyproject.toml"]


# ------------------------------------------------------------------------------------------------ TRN-008
def test_TRN_008_distill_dataset_failure_exits_nonzero_without_fallback(empty_root, monkeypatch, capsys):
    distill = _load_script("distill")
    calls = []

    def failing_loader(name):
        calls.append(name)
        raise distill.DatasetLoadError("ConnectionError: simulated network failure")

    monkeypatch.setattr(distill, "load_ir_dataset", failing_loader)
    monkeypatch.setattr(distill, "build_synthetic_splits", lambda: pytest.fail("silent synthetic fallback"))
    rc = distill.main([])
    err = capsys.readouterr().err
    assert rc == 1
    assert calls == ["beir/nfcorpus/train"]
    assert "could not load" in err and "beir/nfcorpus/train" in err and "simulated network failure" in err
    assert "--synthetic" in err
    assert _files_under(empty_root) == ["pyproject.toml"]  # nothing trained or written


def test_TRN_008_load_ir_dataset_wraps_any_error(monkeypatch):
    distill = _load_script("distill")
    import types

    fake = types.ModuleType("ir_datasets")

    def boom(name):
        raise KeyError(name)

    fake.load = boom
    monkeypatch.setitem(sys.modules, "ir_datasets", fake)
    with pytest.raises(distill.DatasetLoadError, match="KeyError"):
        distill.load_ir_dataset("beir/nfcorpus/train")
    monkeypatch.setitem(sys.modules, "ir_datasets", None)  # not installed -> clear message
    with pytest.raises(distill.DatasetLoadError, match="ir_datasets"):
        distill.load_ir_dataset("beir/nfcorpus/train")


def test_TRN_008_help_has_no_unused_epochs_flag_and_correct_defaults(capsys):
    distill = _load_script("distill")
    with pytest.raises(SystemExit) as exc:
        distill.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert not re.search(r"(?<![\w-])--epochs\b", help_text)
    assert "--phase1-epochs" in help_text and "--phase2-epochs" in help_text and "--synthetic" in help_text
    args = distill.build_parser().parse_args([])
    assert (args.train_dataset, args.dev_dataset, args.test_dataset) == (
        "beir/nfcorpus/train",
        "beir/nfcorpus/dev",
        "beir/nfcorpus/test",
    )
    assert (args.phase1_epochs, args.phase2_epochs, args.kd_weight) == (1, 2, 0.5)
    assert (args.query_max_length, args.passage_max_length) == (64, 256)
    with pytest.raises(SystemExit):
        distill.build_parser().parse_args(["--epochs", "3"])


# ------------------------------------------------------------------------------------------------ TRN-009
_DRUGS = [
    "Ceftriaxone",
    "Gentamicin",
    "Ciprofloxacin",
    "Metformin",
    "Insulin",
    "Lisinopril",
    "Atorvastatin",
    "Warfarin",
    "Heparin",
    "Aspirin",
    "Amoxicillin",
    "Doxycycline",
    "Furosemide",
    "Spironolactone",
    "Prednisone",
    "Albuterol",
]


def _medqa_row(i: int, split: str) -> dict:
    opts = [_DRUGS[(i + j) % len(_DRUGS)] for j in range(5)]
    gold = i % 5
    return {
        "meta_info": "step1",
        "question": f"{split} case {i}: a patient with condition number {i} needs which drug {opts[gold].lower()}?",
        "answer_idx": "ABCDE"[gold],
        "answer": opts[gold],
        "options": [{"key": "ABCDE"[j], "value": v} for j, v in enumerate(opts)],
    }


@pytest.fixture
def medqa_root(empty_root):
    """Synthetic MedQA raw splits + retriever splits (built from train only) under the temp root."""
    from harness_lm import data
    from harness_lm.config import Paths

    p = Paths()
    raw = {
        "train": [_medqa_row(i, "train") for i in range(30)],
        "val": [_medqa_row(i, "val") for i in range(6)],
        "test": [_medqa_row(i, "test") for i in range(10)],
    }
    for split, rows in raw.items():
        data.write_jsonl(p.medqa_split(split), rows)
    examples = data.load_medqa_split("train", paths=p)
    records = data.make_retriever_examples(examples, num_negatives=3, seed=42)
    data.write_jsonl(p.retriever_split("train"), records[:24])
    data.write_jsonl(p.retriever_split("val"), records[24:])
    return empty_root


def _ft_argv(tiny_bert_dir, *extra):
    return [
        "--base-model",
        str(tiny_bert_dir),
        "--epochs",
        "2",
        "--batch-size",
        "8",
        "--max-length",
        "64",
        "--lr",
        "1e-3",
        "--device",
        "cpu",
        "--eval-batch-size",
        "32",
        *extra,
    ]


def test_TRN_009_finetune_restores_best_tests_once_and_exports(tiny_bert_dir, medqa_root, monkeypatch, capsys):
    from harness_lm import evaluation
    from harness_lm.config import Paths
    from harness_lm.onnx_utils import OnnxEncoder

    ft = _load_script("finetune_medqa")
    p = Paths()
    test_questions = {
        r["question"] for r in (json.loads(x) for x in p.medqa_split("test").read_text("utf-8").splitlines())
    }
    events: list[str] = []
    real_rank = evaluation.evaluate_answer_ranking

    def spy_rank(encode, examples, pool, k=10):
        examples = list(examples)
        is_test = {ex.question for ex in examples} == test_questions
        events.append("test" if is_test else "other")
        if is_test:  # the fixed pool holds every distinct answer of train+val+test on disk
            assert {ex.answer for ex in examples} <= set(pool)
        return real_rank(encode, examples, pool, k=k)

    # 24 train rows / batch 8 = 3 optimizer steps per epoch; checks at steps 2, 3(epoch end), 4, 6(epoch end)
    fake = _SequencedEval([0.10, 0.20, 0.90, 0.30, 0.40], extra={"recall_at_10": 0.5, "option_accuracy": 0.25, "n": 6})

    def fake_val(*a, **kw):
        events.append("val")
        return fake(*a, **kw)

    monkeypatch.setattr(evaluation, "evaluate_answer_ranking", spy_rank)
    monkeypatch.setattr(ft, "evaluate_val", fake_val)
    assert ft.main(_ft_argv(tiny_bert_dir, "--val-check-steps", "2")) == 0

    # test is scored once before training (pre-finetune) and once per exported model after the last selection
    assert events.count("val") == 5
    assert events.count("test") == 3
    last_val = max(i for i, e in enumerate(events) if e == "val")
    assert events[1] == "test" and events[0] == "val"
    assert [i for i, e in enumerate(events) if e == "test"][1:] == [last_val + 1, last_val + 2]

    m = json.loads(p.medqa_training_metrics.read_text(encoding="utf-8"))
    assert m["schema"] == "harness-lm.medqa-ft.v2"
    for key in (
        "base_model",
        "loss",
        "max_length",
        "epochs",
        "effective_batch_size",
        "retriever_split",
        "candidate_pool",
        "pre_finetune",
        "best",
        "test_fp32",
        "test_int8_onnx",
        "artifacts",
    ):
        assert key in m, key
    assert m["base_model"] == str(tiny_bert_dir) and m["max_length"] == 64 and m["epochs"] == 2
    assert m["effective_batch_size"] == 8 and m["retriever_split"] == {"train": 24, "val": 6}
    assert m["candidate_pool"] == len(set(_DRUGS))
    assert m["pre_finetune"]["val"]["mrr_at_10"] == pytest.approx(0.10)
    assert m["pre_finetune"]["test"]["n"] == 10
    assert [h["step"] for h in m["history"]] == [2, 3, 4, 6]
    assert m["best"]["step"] == 3 and m["best"]["val"]["mrr_at_10"] == pytest.approx(0.9)
    assert set(m["best"]["val"]) == {"mrr_at_10", "recall_at_10", "option_accuracy"}
    for key in ("test_fp32", "test_int8_onnx"):
        assert m[key]["n"] == 10 and 0.0 <= m[key]["mrr_at_10"] <= 1.0
    assert m["artifacts"]["int8_mb"] < m["artifacts"]["fp32_mb"] and m["artifacts"]["parity_max_abs_diff"] <= 1e-4
    for path in (p.medqa_onnx_fp32, p.medqa_onnx_int8, p.medqa_training_plot, p.medqa_hf / "model.safetensors"):
        assert path.is_file(), path
    assert json.loads(p.artifact_sizes.read_text(encoding="utf-8"))["medqa"]["int8_mb"] == m["artifacts"]["int8_mb"]

    # restored best = snapshot taken at the best check (call index 2), not the last one
    saved = _encode_dir(p.medqa_hf, PROBE_TEXTS)
    np.testing.assert_allclose(saved, fake.snapshots[2], atol=1e-5)
    assert np.abs(saved - fake.snapshots[-1]).max() > 1e-4
    onnx_fp32 = OnnxEncoder(p.medqa_onnx_fp32, p.medqa_hf, max_length=64)
    np.testing.assert_allclose(onnx_fp32.encode(PROBE_TEXTS), saved, atol=1e-4)
    assert not (medqa_root / "outputs" / "harness_lm").exists()


def test_TRN_009_finetune_teacher_margins_cached_by_content_key(tiny_bert_dir, medqa_root, capsys):
    from harness_lm.config import Paths

    ft = _load_script("finetune_medqa")
    p = Paths()
    rows = ft.load_rows(p.retriever_split("train"), None, 42)[:6]
    args = ft.build_parser().parse_args(["--teacher-model", str(tiny_bert_dir), "--max-length", "32"])
    kw = {"cache_path": p.teacher_margins_cache, "args": args, "device": "cpu"}
    t_pos, t_negs = ft.compute_teacher_margins(rows, p.retriever_split("train"), range(6), 3, **kw)
    assert t_pos.shape == (6,) and t_negs.shape == (6, 3) and p.teacher_margins_cache.is_file()
    # manual: CLS + instruction for the query, CLS for the passage
    tok = transformers.AutoTokenizer.from_pretrained(str(tiny_bert_dir))
    model = transformers.AutoModel.from_pretrained(str(tiny_bert_dir)).eval()
    q = training.teacher_encode(model, tok, [rows[0]["query"]], is_query=True, device="cpu", max_length=32)
    pos = training.teacher_encode(model, tok, [rows[0]["positive"]], is_query=False, device="cpu", max_length=32)
    assert t_pos[0].item() == pytest.approx((q * pos).sum().item(), abs=1e-5)
    capsys.readouterr()
    again = ft.compute_teacher_margins(rows, p.retriever_split("train"), range(6), 3, **kw)
    assert "cache hit" in capsys.readouterr().out and torch.equal(again[0], t_pos)
    args.max_length = 48  # any setting change invalidates the cache
    ft.compute_teacher_margins(rows, p.retriever_split("train"), range(6), 3, **kw)
    assert "mismatch" in capsys.readouterr().out


def test_TRN_009_finetune_teacher_margin_loss_end_to_end(tiny_bert_dir, medqa_root):
    from harness_lm.config import Paths

    ft = _load_script("finetune_medqa")
    argv = _ft_argv(
        tiny_bert_dir,
        "--use-teacher-margins",
        "--teacher-model",
        str(tiny_bert_dir),
        "--epochs",
        "1",
        "--grad-accum",
        "2",
    )
    assert ft.main(argv) == 0
    m = json.loads(Paths().medqa_training_metrics.read_text(encoding="utf-8"))
    assert m["loss"].startswith("margin_mse") and m["effective_batch_size"] == 16
    assert m["config"]["total_optimizer_steps"] == 2  # ceil(3 batches / 2)
    assert Paths().teacher_margins_cache.is_file()


def test_TRN_009_base_model_without_weights_names_distill(tiny_bert_dir, medqa_root, tmp_path, capsys):
    ft = _load_script("finetune_medqa")
    no_weights = tmp_path / "student_hf_no_weights"
    no_weights.mkdir()
    for f in tiny_bert_dir.iterdir():
        if f.is_file() and f.name not in ft.WEIGHT_FILES:
            shutil.copy(f, no_weights / f.name)
    assert (no_weights / "config.json").is_file()
    assert ft.main(["--base-model", str(no_weights), "--device", "cpu"]) == 1
    err = capsys.readouterr().err
    assert "scripts/distill.py" in err and "sentence-transformers/all-MiniLM-L6-v2" in err
    # the default (Paths().distilled_hf, absent under the temp root) fails the same way
    assert ft.main(["--device", "cpu"]) == 1
    assert "scripts/distill.py" in capsys.readouterr().err


def test_TRN_009_missing_retriever_split_names_preprocess(tiny_bert_dir, empty_root, capsys):
    ft = _load_script("finetune_medqa")
    assert ft.main(["--base-model", str(tiny_bert_dir)]) == 1
    assert "scripts/preprocess_medqa.py" in capsys.readouterr().err


def test_TRN_009_helpers_pool_negatives_and_examples(medqa_root):
    from harness_lm.config import Paths

    ft = _load_script("finetune_medqa")
    p = Paths()
    raw = ft.load_raw_splits(p)
    assert sorted(raw) == ["test", "train", "val"]
    rows = ft.load_rows(p.retriever_split("val"), None, 42)
    pool = ft.build_candidate_pool(raw, rows + [{"positive": "Unique positive", "negatives": []}])
    assert len(pool) == len(set(pool)) and "Unique positive" in pool
    assert {ex.answer for ex in raw["test"]} <= set(pool)
    assert ft.fixed_negatives({"negatives": ["a"]}, 3) == ["a", "a", "a"]
    assert ft.fixed_negatives({"negatives": []}, 3) == []
    by_key = {ex.key: ex for ex in raw["train"]}
    assert ft.row_example(rows[0], by_key) in raw["train"]  # full raw question with all 5 options
    pseudo = ft.row_example({"query": "new q", "positive": "P", "negatives": ["N1", "N2"]}, by_key)
    assert pseudo.answer_idx == "A" and pseudo.options == (("A", "P"), ("B", "N1"), ("C", "N2"))


# ------------------------------------------------------------------------------------------------ TRN-010
def test_TRN_010_benchmark_counts_warmup_and_repeats_with_percentiles(monkeypatch):
    sc = _load_script("search_compare")
    calls = []

    def fn():
        calls.append(1)

    # deterministic clock: timed call i (1-based, after warm-up) lasts exactly i ms
    stamps = []
    for i in range(1, 11):
        stamps += [100.0 * i, 100.0 * i + i / 1000.0]
    it = iter(stamps)
    real_clock = sc.time.perf_counter
    monkeypatch.setattr(sc.time, "perf_counter", lambda: next(it, None) or real_clock())
    out = sc.benchmark(fn, warmup=3, repeats=10)
    assert len(calls) == 13
    assert set(out) == {"p50_ms", "p95_ms", "mean_ms"}
    assert out["p50_ms"] == pytest.approx(5.5) and out["mean_ms"] == pytest.approx(5.5)
    assert out["p95_ms"] == pytest.approx(float(np.percentile(np.arange(1, 11), 95)))
    assert next(it, None) is None  # exactly two clock reads per timed run
    with pytest.raises(ValueError):
        sc.benchmark(fn, warmup=0, repeats=0)
    import inspect

    sig = inspect.signature(sc.benchmark)
    assert sig.parameters["warmup"].default == 5 and sig.parameters["repeats"].default == 50


def test_TRN_010_corpus_from_data_module(empty_root):
    from harness_lm import data
    from harness_lm.config import Paths

    sc = _load_script("search_compare")
    assert sc.load_corpus("demo") == list(data.DEMO_DOCUMENTS)
    data.write_jsonl(Paths().medqa_split("val"), [_medqa_row(i, "val") for i in range(5)])
    sample = sc.load_corpus("medqa-val-sample", sample_size=3, seed=1, paths=Paths())
    assert len(sample) == 3 and all(s.startswith("val case") for s in sample)
    assert not any("answer" in s.lower() for s in sample)
    with pytest.raises(ValueError):
        sc.load_corpus("nope")


def test_TRN_010_teacher_uses_training_teacher_encode_cls_and_instruction(tiny_bert, monkeypatch):
    sc = _load_script("search_compare")
    model, tok = tiny_bert
    seen = []
    real = training.teacher_encode

    def spy(*a, **kw):
        seen.append((kw["is_query"], kw["max_length"]))
        return real(*a, **kw)

    monkeypatch.setattr(training, "teacher_encode", spy)
    encode = sc.teacher_encoder(model, tok, max_length=48)
    docs = encode(["Dynamic quantization converts weights to INT8."], False)
    query = encode(["int8 quantization"], True)
    assert seen == [(False, 48), (True, 48)]
    with torch.no_grad():
        enc = tok([BGE_QUERY_INSTRUCTION + "int8 quantization"], return_tensors="pt")
        cls = F.normalize(model(**enc).last_hidden_state[:, 0], dim=-1).numpy()
    np.testing.assert_allclose(query, cls, atol=1e-5)
    assert docs.shape == query.shape
    ranking = sc.rank(query[0], np.vstack([docs, -docs]), top_k=2)
    assert [i for i, _ in ranking] == [0, 1] and ranking[0][1] > ranking[1][1]


def test_TRN_010_search_compare_main_end_to_end(tiny_bert_dir, empty_root, tmp_path, capsys):
    from harness_lm.onnx_utils import export_and_quantize_encoder

    sc = _load_script("search_compare")
    tok = transformers.AutoTokenizer.from_pretrained(str(tiny_bert_dir))
    model = transformers.AutoModel.from_pretrained(str(tiny_bert_dir)).eval()
    exported = export_and_quantize_encoder(model, tok, tmp_path / "s.onnx", tmp_path / "s_int8.onnx")
    out = tmp_path / "latency.json"
    argv = [
        "--teacher-model",
        str(tiny_bert_dir),
        "--student-onnx",
        exported["int8_path"],
        "--student-tokenizer",
        str(tiny_bert_dir),
        "--warmup",
        "1",
        "--repeats",
        "3",
        "--max-length",
        "64",
        "--output",
        str(out),
    ]
    assert sc.main(argv) == 0
    printed = capsys.readouterr().out
    assert "Threads:" in printed and "torch_num_threads" in printed and "p95" in printed
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema"] == "harness-lm.results.v1" and "provenance" in doc
    assert doc["corpus"] == "demo" and doc["num_docs"] == 8 and doc["warmup"] == 1 and doc["repeats"] == 3
    assert "torch_num_threads" in doc["threads"]
    assert set(doc["models"]) == {"teacher_fp32", "student_int8_onnx"}
    for lat in doc["models"].values():
        assert set(lat) == {"p50_ms", "p95_ms", "mean_ms"} and 0 < lat["p50_ms"] <= lat["p95_ms"]


# ------------------------------------------------------------------------------------------------ TRN-011
_RATIONALE_TOPICS = [
    "insulin",
    "warfarin",
    "digoxin",
    "lithium",
    "heparin",
    "amiodarone",
    "phenytoin",
    "vancomycin",
    "isoniazid",
    "methotrexate",
]


def _rationale_pairs(split: str, n: int) -> list[dict]:
    """Synthetic rationale pairs (03 section 2 shape); negatives are other rows' explanations of the SAME split."""
    expl = [
        f"Explanation {split} {i}: {_RATIONALE_TOPICS[i % len(_RATIONALE_TOPICS)]} acts on pathway {i} "
        f"and is monitored by test {i % 3}."
        for i in range(n)
    ]
    return [
        {
            "query": f"Rationale question {split} {i}: which mechanism explains {_RATIONALE_TOPICS[i % 10]} use {i}?",
            "positive": expl[i],
            "negatives": [expl[(i + d) % n] for d in (1, 2, 3)],
            "qkey": f"{split}-{i}",
        }
        for i in range(n)
    ]


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def rationale_root(empty_root):
    """Temp root with synthetic rationale pairs and pre-existing (fake) medqa_* artifacts."""
    from harness_lm import data
    from harness_lm.config import Paths

    p = Paths()
    data.write_jsonl(p.rationale_retriever_split("train"), _rationale_pairs("train", 16))
    data.write_jsonl(p.rationale_retriever_split("val"), _rationale_pairs("val", 6))
    for path in (p.medqa_onnx_fp32, p.medqa_onnx_int8, p.medqa_training_metrics, p.medqa_training_plot):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"pre-existing {path.name}".encode())
    (p.medqa_hf).mkdir(parents=True, exist_ok=True)
    (p.medqa_hf / "config.json").write_text("{}", encoding="utf-8")
    return empty_root


def _rationale_argv(tiny_bert_dir, *extra):
    return [
        "--variant",
        "rationale",
        "--base-model",
        str(tiny_bert_dir),
        "--epochs",
        "3",
        "--batch-size",
        "4",
        "--max-length",
        "48",
        "--lr",
        "1e-3",
        "--device",
        "cpu",
        "--eval-batch-size",
        "32",
        *extra,
    ]


def test_TRN_011_rationale_variant_writes_only_rationale_artifacts(tiny_bert_dir, rationale_root, monkeypatch):
    from harness_lm import evaluation
    from harness_lm.config import Paths

    ft = _load_script("finetune_medqa")
    p = Paths()
    before_files = set(_files_under(rationale_root))
    medqa_files = [f for f in before_files if "medqa" in f]
    assert len(medqa_files) == 5
    hashes = {f: _sha(rationale_root / f) for f in medqa_files}

    ranked_sets: list[int] = []
    real_rank = evaluation.evaluate_answer_ranking

    def spy_rank(encode, examples, pool, k=10):
        examples = list(examples)
        ranked_sets.append(len(examples))
        # the pool is the rationale positives only (no MedQA answers)
        assert all(c.startswith("Explanation ") for c in pool) and len(pool) == 22
        return real_rank(encode, examples, pool, k=k)

    monkeypatch.setattr(evaluation, "evaluate_answer_ranking", spy_rank)
    # 16 rows / batch 4 = 4 steps per epoch, 3 epochs = 12 planned; --max-steps 2 caps it
    assert ft.main(_rationale_argv(tiny_bert_dir, "--max-steps", "2")) == 0
    assert ranked_sets and set(ranked_sets) == {6}  # only val is ever scored: no test split

    m = json.loads(p.rationale_training_metrics.read_text(encoding="utf-8"))
    assert m["schema"] == "harness-lm.medqa-ft.v2" and m["variant"] == "rationale"
    assert m["test_fp32"] is None and m["test_int8_onnx"] is None
    assert m["test_note"] == ft.RATIONALE_TEST_NOTE and "--encoder rationale_ft" in m["test_note"]
    assert m["max_steps"] == 2 and m["optimizer_steps"] == 2 and m["config"]["total_optimizer_steps"] == 2
    assert [h["step"] for h in m["history"]] == [2]
    assert m["retriever_split"] == {"train": 16, "val": 6} and m["candidate_pool"] == 22
    assert m["train_file"] == "data/rationale_retriever_train.jsonl"
    assert m["val_file"] == "data/rationale_retriever_val.jsonl"
    assert m["plot_path"] == "outputs/rationale_training_plot.png"
    for path in (p.rationale_onnx_fp32, p.rationale_onnx_int8, p.rationale_training_plot):
        assert path.is_file(), path
    assert (p.rationale_hf / "model.safetensors").is_file()
    sizes = json.loads(p.artifact_sizes.read_text(encoding="utf-8"))
    assert set(sizes) == {"rationale"} and sizes["rationale"]["int8_mb"] == m["artifacts"]["int8_mb"]

    # medqa_* artifacts untouched; every new file is a rationale_* artifact (or the sizes record)
    assert {f: _sha(rationale_root / f) for f in medqa_files} == hashes
    new_files = set(_files_under(rationale_root)) - before_files
    assert new_files and all("rationale" in f or f == "outputs/artifact_sizes.json" for f in new_files), new_files
    assert not any("medqa" in f for f in new_files)
    assert not (rationale_root / "outputs" / "harness_lm").exists()


def test_TRN_011_explicit_flags_override_variant_defaults(tiny_bert_dir, rationale_root, tmp_path):
    from harness_lm.config import Paths

    ft = _load_script("finetune_medqa")
    p = Paths()
    custom = tmp_path / "custom"
    custom.mkdir()
    train_file, val_file = custom / "my_train.jsonl", custom / "my_val.jsonl"
    shutil.copy(p.rationale_retriever_split("train"), train_file)
    shutil.copy(p.rationale_retriever_split("val"), val_file)
    p.rationale_retriever_split("train").unlink()  # the defaults must not be needed
    p.rationale_retriever_split("val").unlink()
    before = set(_files_under(rationale_root))
    argv = _rationale_argv(
        tiny_bert_dir,
        "--max-steps",
        "1",
        "--train-file",
        str(train_file),
        "--val-file",
        str(val_file),
        "--output-dir",
        str(custom / "stud"),
        "--metrics-path",
        str(custom / "m.json"),
        "--plot-path",
        str(custom / "plot.png"),
        "--checkpoint-dir",
        str(custom / "ckpt"),
    )
    assert ft.main(argv) == 0
    for name in ("stud.onnx", "stud_quantized.onnx", "stud_hf/model.safetensors", "m.json", "plot.png"):
        assert (custom / name).is_file(), name
    m = json.loads((custom / "m.json").read_text(encoding="utf-8"))
    assert m["variant"] == "rationale" and m["optimizer_steps"] == 1 and m["max_steps"] == 1
    assert m["train_file"] == str(train_file) and m["plot_path"] == str(custom / "plot.png")
    if m["best"]["step"] > 0:  # a new best is persisted to the explicit checkpoint folder
        assert (custom / "ckpt" / "best_step.json").is_file()
    # nothing was written under the temp root (custom outputs -> no artifact_sizes record either)
    assert set(_files_under(rationale_root)) == before


def test_TRN_011_resolve_run_paths_defaults_and_relative_overrides(empty_root):
    from harness_lm.config import Paths

    ft = _load_script("finetune_medqa")
    p = Paths()
    parse = ft.build_parser().parse_args
    medqa = ft.resolve_run_paths(parse([]), p)
    assert (medqa.variant, medqa.train_file, medqa.val_file) == (
        "medqa",
        p.retriever_split("train"),
        p.retriever_split("val"),
    )
    assert (medqa.hf_dir, medqa.onnx_fp32, medqa.onnx_int8) == (p.medqa_hf, p.medqa_onnx_fp32, p.medqa_onnx_int8)
    assert (medqa.metrics, medqa.plot, medqa.checkpoint_dir) == (
        p.medqa_training_metrics,
        p.medqa_training_plot,
        p.finetune_checkpoint_dir,
    )
    assert medqa.teacher_cache == p.teacher_margins_cache and medqa.is_default_output
    rat = ft.resolve_run_paths(parse(["--variant", "rationale"]), p)
    assert (rat.train_file, rat.val_file) == (p.rationale_retriever_split("train"), p.rationale_retriever_split("val"))
    assert (rat.hf_dir, rat.onnx_fp32, rat.onnx_int8) == (p.rationale_hf, p.rationale_onnx_fp32, p.rationale_onnx_int8)
    assert (rat.metrics, rat.plot, rat.checkpoint_dir) == (
        p.rationale_training_metrics,
        p.rationale_training_plot,
        p.rationale_checkpoint_dir,
    )
    assert "medqa" not in rat.teacher_cache.name and rat.is_default_output
    # the documented command: --output-dir outputs/rationale_student == the rationale defaults
    same = ft.resolve_run_paths(parse(["--variant", "rationale", "--output-dir", "outputs/rationale_student"]), p)
    assert (same.hf_dir, same.onnx_int8, same.is_default_output) == (p.rationale_hf, p.rationale_onnx_int8, True)
    rel = ft.resolve_run_paths(parse(["--metrics-path", "outputs/x.json", "--train-file", "data/t.jsonl"]), p)
    assert rel.metrics == p.root / "outputs" / "x.json" and rel.train_file == p.root / "data" / "t.jsonl"
    assert ft.main(["--max-steps", "0"]) == 2
    with pytest.raises(SystemExit):
        parse(["--variant", "other"])


def test_TRN_011_rationale_missing_pairs_names_build_script(tiny_bert_dir, empty_root, capsys):
    ft = _load_script("finetune_medqa")
    assert ft.main(["--variant", "rationale", "--base-model", str(tiny_bert_dir)]) == 1
    err = capsys.readouterr().err
    assert "rationale_retriever_train.jsonl" in err and "scripts/build_medical_datasets.py" in err
