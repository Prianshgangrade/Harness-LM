"""Fine-tune the distilled student on MedQA question -> answer pairs, select on the retriever val split, test once.

Data (context/04 section 1): `Paths().retriever_split("train")` / `("val")` from `scripts/preprocess_medqa.py`
(90% / 10% hash split of the official TRAIN split). The official MedQA val/test never enter training or
selection; the official test split is scored ONCE, after selection, for the exported FP32 and INT8 ONNX
encoders (if `test.jsonl` is on disk; otherwise the test numbers are null and a warning is printed).

Base model: `--base-model` (default `Paths().distilled_hf`, written by `scripts/distill.py`). A local folder
without weights (the committed folder holds only config + tokenizer) is rejected with a clear message.

Loss: MNRL with in-batch + hard negatives and full false-negative masking + `--soft-margin-weight` (0.5) *
soft margin loss (default), or Margin-MSE against BGE teacher margins with `--use-teacher-margins` (teacher via
`training.teacher_encode`, cached at `Paths().teacher_margins_cache`, keyed by `training.teacher_cache_key` over
the train-file digest, the selected rows, max length, pooling and instruction).
AdamW + linear warm-up (total steps = `optimizer_steps_per_epoch * epochs`), gradient accumulation with the
last window scaled by its real size, gradient clipping, AMP + GradScaler on CUDA only.

Selection: MedQA answer-string ranking MRR@10 (`evaluation.evaluate_answer_ranking`) on the retriever val split
against a FIXED candidate pool = every distinct answer of the MedQA splits on disk + the retriever positives.
The untouched base model is the first candidate (pre-finetune metrics on val and, if present, test). The best
checkpoint is restored, saved to `Paths().medqa_hf`, exported to `Paths().medqa_onnx_fp32` and quantized to
`Paths().medqa_onnx_int8`; metrics go to `Paths().medqa_training_metrics` (schema harness-lm.medqa-ft.v2), the
curve to `Paths().medqa_training_plot`, sizes into `Paths().artifact_sizes`. `HARNESS_LM_ROOT` redirects all.

Variants (`--variant`, default `medqa`): `rationale` switches every default to the optional rationale student
(context/02 section 22): train/val = `Paths().rationale_retriever_split("train"/"val")` (MedMCQA rationale
pairs from `scripts/build_medical_datasets.py`), outputs = `Paths().rationale_*`, candidate pool = the pair
positives only, and NO test split (selection only; quality is measured by `eval_clinical_rag.py --encoder
rationale_ft`). Explicit `--train-file/--val-file/--output-dir/--plot-path/--metrics-path/--checkpoint-dir`
override the variant defaults (relative paths resolve under the repo root / `HARNESS_LM_ROOT`).
`--output-dir PREFIX` names the artifacts `PREFIX_hf/`, `PREFIX.onnx` and `PREFIX_quantized.onnx` (the
defaults are `outputs/medqa_student` and `outputs/rationale_student`). `--max-steps N` caps optimizer steps.

    python scripts/finetune_medqa.py [--epochs 3] [--batch-size 32] [--use-teacher-margins] [--device cuda]
    python scripts/finetune_medqa.py --variant rationale [--max-steps N]
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

SCHEMA = "harness-lm.medqa-ft.v2"
QUANTIZATION_LABEL = "dynamic QInt8 per-channel"
WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
FALLBACK_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_LETTERS = "ABCDEFGHIJ"
VARIANTS = ("medqa", "rationale")
RATIONALE_TEST_NOTE = "selection-only; quality is measured by eval_clinical_rag.py with --encoder rationale_ft"


@dataclass(frozen=True)
class RunPaths:
    """Every input/output location of one fine-tuning run (variant defaults, then explicit CLI overrides)."""

    variant: str
    train_file: Path
    val_file: Path
    hf_dir: Path
    onnx_fp32: Path
    onnx_int8: Path
    metrics: Path
    plot: Path
    checkpoint_dir: Path
    teacher_cache: Path
    is_default_output: bool


def _artifact_prefix_paths(prefix: Path) -> tuple[Path, Path, Path]:
    """`PREFIX_hf/`, `PREFIX.onnx`, `PREFIX_quantized.onnx` (the naming of the shipped students)."""
    return (
        prefix.with_name(prefix.name + "_hf"),
        prefix.with_name(prefix.name + ".onnx"),
        prefix.with_name(prefix.name + "_quantized.onnx"),
    )


def resolve_run_paths(args: Any, paths: Any) -> RunPaths:
    """Variant defaults from `Paths`, overridden by any explicit flag; relative flags resolve under `paths.root`."""

    def given(value: str | None, default: Path) -> Path:
        if value is None:
            return default
        p = Path(value).expanduser()
        return p if p.is_absolute() else paths.root / p

    if args.variant == "rationale":
        defaults = {
            "train": paths.rationale_retriever_split("train"),
            "val": paths.rationale_retriever_split("val"),
            "out": (paths.rationale_hf, paths.rationale_onnx_fp32, paths.rationale_onnx_int8),
            "metrics": paths.rationale_training_metrics,
            "plot": paths.rationale_training_plot,
            "ckpt": paths.rationale_checkpoint_dir,
            # sibling of the MedQA cache so a rationale run never touches medqa_* files
            "teacher": paths.teacher_margins_cache.with_name("rationale_teacher_margins.pt"),
        }
    else:
        defaults = {
            "train": paths.retriever_split("train"),
            "val": paths.retriever_split("val"),
            "out": (paths.medqa_hf, paths.medqa_onnx_fp32, paths.medqa_onnx_int8),
            "metrics": paths.medqa_training_metrics,
            "plot": paths.medqa_training_plot,
            "ckpt": paths.finetune_checkpoint_dir,
            "teacher": paths.teacher_margins_cache,
        }
    out = defaults["out"] if args.output_dir is None else _artifact_prefix_paths(given(args.output_dir, Path()))
    return RunPaths(
        variant=args.variant,
        train_file=given(args.train_file, defaults["train"]),
        val_file=given(args.val_file, defaults["val"]),
        hf_dir=out[0],
        onnx_fp32=out[1],
        onnx_int8=out[2],
        metrics=given(args.metrics_path, defaults["metrics"]),
        plot=given(args.plot_path, defaults["plot"]),
        checkpoint_dir=given(args.checkpoint_dir, defaults["ckpt"]),
        teacher_cache=defaults["teacher"],
        is_default_output=tuple(out) == tuple(defaults["out"]),
    )


# ------------------------------------------------------------------------------------------------ inputs
def has_weights(model_dir: Path) -> bool:
    """True if a local HF model folder contains weight files (safetensors / bin, single or sharded)."""
    return any((model_dir / name).is_file() for name in WEIGHT_FILES)


def check_base_model(base_model: str, default_dir: Path) -> str | None:
    """Error message if `base_model` is a local folder (or the default distilled folder) without weights."""
    path = Path(base_model)
    is_local = path.exists() or path.resolve() == default_dir.resolve()
    if is_local and (not path.is_dir() or not has_weights(path)):
        return (
            f"base model {path} has no weights (expected one of {', '.join(WEIGHT_FILES)}; the committed folder "
            "holds only config + tokenizer). Run `python scripts/distill.py` first, or start from the public "
            f"student with `--base-model {FALLBACK_BASE_MODEL}`."
        )
    return None


def load_rows(path: Path, limit: int | None, seed: int) -> list[dict]:
    """Retriever rows (`query`, `positive`, `negatives`); a seeded subset of `limit` rows if given."""
    from harness_lm.data import read_jsonl
    from harness_lm.evaluation import sample_examples

    rows = read_jsonl(path, required_keys=("query", "positive", "negatives"))
    for i, row in enumerate(rows, 1):
        if not isinstance(row["negatives"], list):
            raise ValueError(f"{path}:{i}: 'negatives' must be a list")
    return sample_examples(rows, limit, seed)


def row_example(row: dict, raw_by_key: dict) -> Any:
    """MedQAExample for a retriever row: the raw train question when available (all options), else a pseudo
    example whose options are the positive (A) followed by the row's negatives."""
    from harness_lm.data import MedQAExample, question_key

    raw = raw_by_key.get(question_key(row["query"]))
    if raw is not None and raw.answer == row["positive"]:
        return raw
    options = [str(row["positive"])] + [str(n) for n in row["negatives"]]
    return MedQAExample(
        question=str(row["query"]),
        answer=str(row["positive"]),
        answer_idx="A",
        options=tuple((_LETTERS[i], v) for i, v in enumerate(options[: len(_LETTERS)])),
    )


def load_raw_splits(paths: Any) -> dict[str, list]:
    """Every official MedQA split present on disk (validated)."""
    from harness_lm.config import SPLITS
    from harness_lm.data import load_medqa_split

    return {s: load_medqa_split(s, paths=paths) for s in SPLITS if paths.medqa_split(s).is_file()}


def build_candidate_pool(raw: dict[str, list], rows: Sequence[dict]) -> list[str]:
    """Fixed pool: distinct gold answers of all MedQA splits on disk + the retriever split positives."""
    pool: dict[str, None] = {}
    for split in sorted(raw):
        for ex in raw[split]:
            pool.setdefault(ex.answer, None)
    for row in rows:
        pool.setdefault(str(row["positive"]), None)
    return list(pool)


def fixed_negatives(row: dict, k: int) -> list[str]:
    """Exactly `k` negatives for a row (cycled when the row has fewer); [] if the row has none."""
    negs = [str(n) for n in row["negatives"]]
    if not negs:
        return []
    return [negs[i % len(negs)] for i in range(k)]


# ------------------------------------------------------------------------------------------------ teacher margins
def compute_teacher_margins(
    rows: Sequence[dict],
    train_path: Path,
    selection: Sequence[int],
    k: int,
    *,
    cache_path: Path,
    args: Any,
    device: Any,
) -> tuple[Any, Any]:
    """Teacher cosine scores `(t_pos (N,), t_negs (N, k))` for the training rows, cached on disk by content key."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from harness_lm import training
    from harness_lm.config import BGE_QUERY_INSTRUCTION

    file_digest = hashlib.sha256(train_path.read_bytes()).hexdigest()
    texts_digest = training.digest_texts([file_digest, json.dumps(list(selection)), f"negatives={k}"])
    key = training.teacher_cache_key(
        texts_digest, str(args.teacher_model), args.max_length, "cls", BGE_QUERY_INSTRUCTION
    )
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if payload.get("key") == key:
            print(f"Teacher margins: cache hit {cache_path}")
            return payload["t_pos"].float(), payload["t_negs"].float()
        print("Teacher margins: cache key mismatch (data, model or settings changed); recomputing.")
    print(f"Teacher margins: encoding {len(rows)} rows with {args.teacher_model} ...")
    tok = AutoTokenizer.from_pretrained(str(args.teacher_model))
    teacher = AutoModel.from_pretrained(str(args.teacher_model)).to(device).eval()
    common = {"device": device, "max_length": args.max_length, "batch_size": args.eval_batch_size}
    q = training.teacher_encode(teacher, tok, [r["query"] for r in rows], is_query=True, **common).cpu()
    p = training.teacher_encode(teacher, tok, [r["positive"] for r in rows], is_query=False, **common).cpu()
    neg_texts = [n for r in rows for n in fixed_negatives(r, k)]
    n = training.teacher_encode(teacher, tok, neg_texts, is_query=False, **common).cpu().view(len(rows), k, -1)
    t_pos = (q * p).sum(-1)
    t_negs = torch.einsum("bd,bkd->bk", q, n)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".tmp")
    torch.save({"key": key, "t_pos": t_pos, "t_negs": t_negs}, tmp)
    os.replace(tmp, cache_path)
    del teacher
    return t_pos, t_negs


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate_val(
    model: Any, tokenizer: Any, examples: Sequence, pool: Sequence[str], *, device: Any, args: Any
) -> dict:
    """Selection metric: answer-string ranking of the current PyTorch model on the retriever val split."""
    return _rank_with_torch(model, tokenizer, examples, pool, device=device, args=args)


def _rank_with_torch(
    model: Any, tokenizer: Any, examples: Sequence, pool: Sequence[str], *, device: Any, args: Any
) -> dict:
    from harness_lm import evaluation, training

    model.eval()

    def encode(texts: Sequence[str]) -> np.ndarray:
        emb = training.encode_hf(
            model,
            tokenizer,
            list(texts),
            device=device,
            max_length=args.max_length,
            batch_size=args.eval_batch_size,
            pooling="mean",
            normalize=True,
        )
        return emb.float().cpu().numpy()

    return _ranking_summary(evaluation.evaluate_answer_ranking(encode, examples, pool, k=10))


def _ranking_summary(result: dict) -> dict:
    return {
        "mrr_at_10": float(result["mrr_at_10"]),
        "recall_at_10": float(result["recall_at_10"]),
        "option_accuracy": float(result["option_accuracy"]),
        "n": int(result["n"]),
    }


def evaluate_onnx(onnx_path: Path, tokenizer_dir: Path, examples: Sequence, pool: Sequence[str], args: Any) -> dict:
    """Answer-string ranking with an exported ONNX encoder (same max length as training/selection)."""
    from harness_lm import evaluation
    from harness_lm.onnx_utils import OnnxEncoder

    encoder = OnnxEncoder(onnx_path, tokenizer_dir, max_length=args.max_length, batch_size=args.eval_batch_size)
    return _ranking_summary(evaluation.evaluate_answer_ranking(encoder.encode, examples, pool, k=10))


# ------------------------------------------------------------------------------------------------ outputs
def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _merge_sizes(sizes_path: Path, key: str, record: dict) -> None:
    data: dict = {}
    if sizes_path.is_file():
        data = json.loads(sizes_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{sizes_path} does not hold a JSON object")
    data[key] = record
    _write_json(sizes_path, dict(sorted(data.items())))


def save_plot(history: Sequence[dict], baseline_mrr: float, path: Path) -> bool:
    """Training-loss and val MRR@10 curves (matplotlib, Agg backend); False (with a warning) if unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib is not installed; skipping the training plot.")
        return False
    steps = [0] + [h["step"] for h in history]
    mrr = [baseline_mrr] + [h["val_mrr_at_10"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot([h["step"] for h in history], [h["train_loss"] for h in history], marker="o")
    ax1.set_title("Training loss (mean since last check)")
    ax1.set_xlabel("optimizer step")
    ax2.plot(steps, mrr, marker="o", color="tab:green")
    ax2.set_title("Retriever-val MRR@10 (answer-string ranking)")
    ax2.set_xlabel("optimizer step")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def _display_path(path: Path, root: Path) -> str:
    """Repo-relative POSIX path when `path` is under `root`, else the absolute path."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def save_checkpoint(model: Any, tokenizer: Any, ckpt_dir: Path, step: int, metrics: dict) -> None:
    """Persist a new best (step > 0) as an HF folder + `best_step.json`, so an interrupted run keeps its best."""
    if step <= 0:  # the untouched base model is already on disk
        return
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    _write_json(ckpt_dir / "best_step.json", {"step": step, "val": metrics})


# ------------------------------------------------------------------------------------------------ cli
def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    from harness_lm.config import TEACHER_MODEL, Paths

    p = argparse.ArgumentParser(
        description=(
            "Fine-tune the student on MedQA retriever pairs, select on the retriever val split, restore the best, "
            "export FP32 + INT8 ONNX and score the official test split once."
        )
    )
    p.add_argument("--base-model", default=None, help=f"base HF model (default {Paths().distilled_hf})")
    p.add_argument("--teacher-model", default=TEACHER_MODEL, help="teacher for --use-teacher-margins")
    p.add_argument("--use-teacher-margins", action="store_true", help="Margin-MSE against cached teacher margins")
    p.add_argument("--epochs", type=int, default=3, help="training epochs (default 3)")
    p.add_argument("--batch-size", type=int, default=32, help="rows per micro-batch (default 32)")
    p.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step (default 1)")
    p.add_argument("--lr", type=float, default=2e-5, help="AdamW peak learning rate (default 2e-5)")
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default 0.01)")
    p.add_argument("--warmup-ratio", type=float, default=0.1, help="linear warm-up share of all steps")
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="gradient clipping norm (default 1.0)")
    p.add_argument("--max-length", type=int, default=256, help="tokens for questions and answers (default 256)")
    p.add_argument("--temperature", type=float, default=0.05, help="MNRL softmax temperature (default 0.05)")
    p.add_argument("--soft-margin-weight", type=float, default=0.5, help="weight of the soft margin term (0.5)")
    p.add_argument("--margin", type=float, default=0.15, help="soft margin (default 0.15)")
    p.add_argument("--num-negatives", type=int, default=3, help="hard negatives per row (cycled if fewer)")
    p.add_argument(
        "--val-check-steps", type=int, default=0, help="also validate every N optimizer steps (0: per epoch)"
    )
    p.add_argument("--eval-batch-size", type=int, default=64, help="batch size for evaluation encoding")
    p.add_argument("--max-train-examples", type=int, default=None, help="seeded subset of train rows (smoke)")
    p.add_argument("--max-val-examples", type=int, default=None, help="seeded subset of val rows (smoke)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="training device")
    p.add_argument("--no-amp", action="store_true", help="disable fp16 autocast on CUDA")
    p.add_argument(
        "--variant",
        choices=VARIANTS,
        default="medqa",
        help="medqa (default): MedQA retriever splits + medqa_* artifacts; rationale: MedMCQA rationale pairs + "
        "rationale_* artifacts, no test split (selection only)",
    )
    p.add_argument("--train-file", default=None, help="retriever train JSONL (default: the variant's train split)")
    p.add_argument("--val-file", default=None, help="retriever val JSONL (default: the variant's val split)")
    p.add_argument(
        "--output-dir",
        default=None,
        help="artifact prefix P -> P_hf/, P.onnx, P_quantized.onnx (default outputs/<variant>_student)",
    )
    p.add_argument("--plot-path", default=None, help="training plot PNG (default: the variant's plot path)")
    p.add_argument("--metrics-path", default=None, help="metrics JSON (default: the variant's metrics path)")
    p.add_argument(
        "--checkpoint-dir", default=None, help="best-checkpoint folder (default: the variant's checkpoint dir)"
    )
    p.add_argument("--max-steps", type=int, default=None, help="cap on optimizer steps over all epochs")
    return p


def _validate(args: argparse.Namespace) -> str | None:
    for name in ("epochs", "batch_size", "grad_accum", "max_length", "num_negatives", "eval_batch_size"):
        if getattr(args, name) < 1:
            return f"--{name.replace('_', '-')} must be >= 1"
    if args.val_check_steps < 0:
        return "--val-check-steps must be >= 0"
    for name in ("max_train_examples", "max_val_examples", "max_steps"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            return f"--{name.replace('_', '-')} must be >= 1"
    if args.lr <= 0 or args.temperature <= 0 or args.max_grad_norm <= 0 or args.soft_margin_weight < 0:
        return "--lr, --temperature and --max-grad-norm must be > 0 and --soft-margin-weight >= 0"
    if not 0.0 <= args.warmup_ratio < 1.0:
        return "--warmup-ratio must be in [0, 1)"
    return None


def main(argv: list[str] | None = None) -> int:
    """Run fine-tuning end to end; returns the process exit code (0 ok, 1 runtime failure, 2 usage error)."""
    args = build_parser().parse_args(argv)
    problem = _validate(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2

    from harness_lm.config import Paths
    from harness_lm.data import DataError, LeakageError, assert_disjoint

    paths = Paths()
    run = resolve_run_paths(args, paths)
    rationale = run.variant == "rationale"
    train_path, val_path = run.train_file, run.val_file
    missing = [str(p) for p in (train_path, val_path) if not p.is_file()]
    if missing:
        hint = (
            "Run `python scripts/build_medical_datasets.py` first (it writes the MedMCQA rationale pairs)."
            if rationale
            else "Run `python scripts/preprocess_medqa.py` first (it needs the MedQA train split from "
            "`python scripts/download_medqa.py`)."
        )
        print(f"error: retriever split(s) missing: {', '.join(missing)}. {hint}", file=sys.stderr)
        return 1
    base_model = args.base_model or str(paths.distilled_hf)
    problem = check_base_model(base_model, paths.distilled_hf)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1

    # ---- data
    try:
        all_train_rows = load_rows(train_path, None, args.seed)
        train_selection = list(range(len(all_train_rows)))
        if args.max_train_examples is not None and args.max_train_examples < len(all_train_rows):
            train_selection = sorted(random.Random(args.seed).sample(train_selection, args.max_train_examples))
        train_rows = [all_train_rows[i] for i in train_selection]
        val_rows = load_rows(val_path, args.max_val_examples, args.seed)
        # the rationale variant ranks explanations, not MedQA answers: no MedQA splits, no test split
        raw = {} if rationale else load_raw_splits(paths)
    except (DataError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    dropped = [i for i, r in zip(train_selection, train_rows, strict=True) if not r["negatives"]]
    if dropped:
        print(f"Dropping {len(dropped)} train row(s) without negatives.")
        keep = [(i, r) for i, r in zip(train_selection, train_rows, strict=True) if r["negatives"]]
        train_selection, train_rows = [i for i, _ in keep], [r for _, r in keep]
    if not train_rows or not val_rows:
        print("error: empty retriever train or val split", file=sys.stderr)
        return 1
    raw_by_key = {ex.key: ex for ex in raw.get("train", [])}
    train_examples = [row_example(r, raw_by_key) for r in train_rows]
    val_examples = [row_example(r, raw_by_key) for r in val_rows]
    test_examples = raw.get("test")
    pool = build_candidate_pool(raw, all_train_rows + val_rows)
    try:
        assert_disjoint(train_examples, val_examples, "retriever train", "retriever val")
        if test_examples is not None:
            assert_disjoint(train_examples + val_examples, test_examples, "retriever train+val", "official test")
    except LeakageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if test_examples is None and not rationale:
        print(
            f"WARNING: {paths.medqa_split('test')} not found; test metrics will be null "
            "(download it with `python scripts/download_medqa.py`)."
        )
    print(
        f"Data: {len(train_rows)} train rows, {len(val_rows)} val rows, "
        f"test {len(test_examples) if test_examples is not None else 'absent'}, candidate pool {len(pool)}"
    )

    import torch
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    from harness_lm import training
    from harness_lm.onnx_utils import export_and_quantize_encoder

    training.set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda requested but CUDA is not available", file=sys.stderr)
        return 2
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"Device: {device} (AMP {'on' if use_amp else 'off'})")
    started = time.perf_counter()

    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        model = AutoModel.from_pretrained(base_model).to(device)
    except Exception as exc:
        print(f"error: could not load base model {base_model!r}: {exc}", file=sys.stderr)
        return 1

    k = args.num_negatives
    t_pos = t_negs = None
    if args.use_teacher_margins:
        try:
            t_pos, t_negs = compute_teacher_margins(
                train_rows,
                train_path,
                train_selection,
                k,
                cache_path=run.teacher_cache,
                args=args,
                device=device,
            )
        except Exception as exc:
            print(f"error: teacher margins failed: {exc}", file=sys.stderr)
            return 1
        loss_name = f"margin_mse(teacher={args.teacher_model}, cls+instruction)"
    else:
        loss_name = f"mnrl(T={args.temperature}, masked)+{args.soft_margin_weight}*soft_margin({args.margin})"

    # ---- pre-finetune metrics (base model); the base is also the first selection candidate
    pre_val = evaluate_val(model, tokenizer, val_examples, pool, device=device, args=args)
    pre_test = (
        _rank_with_torch(model, tokenizer, test_examples, pool, device=device, args=args)
        if test_examples is not None
        else None
    )
    print(
        f"Pre-finetune val MRR@10 {pre_val['mrr_at_10']:.4f}"
        + (f"  test MRR@10 {pre_test['mrr_at_10']:.4f}" if pre_test else "")
    )
    best = training.BestCheckpoint(mode="max")
    best.update(pre_val["mrr_at_10"], model, 0)
    best_val = dict(pre_val)

    num_batches = math.ceil(len(train_rows) / args.batch_size)
    steps_per_epoch = training.optimizer_steps_per_epoch(num_batches, args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(round(args.warmup_ratio * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history: list[dict] = []
    global_step = 0
    window_losses: list[float] = []

    def validate(epoch: int) -> None:
        nonlocal best_val
        metrics = evaluate_val(model, tokenizer, val_examples, pool, device=device, args=args)
        improved = best.update(metrics["mrr_at_10"], model, global_step)
        if improved:
            best_val = dict(metrics)
            save_checkpoint(model, tokenizer, run.checkpoint_dir, global_step, metrics)
        history.append(
            {
                "step": global_step,
                "epoch": epoch,
                "train_loss": float(np.mean(window_losses)) if window_losses else None,
                "val_mrr_at_10": metrics["mrr_at_10"],
                "val_recall_at_10": metrics["recall_at_10"],
                "val_option_accuracy": metrics["option_accuracy"],
                "lr": scheduler.get_last_lr()[0],
            }
        )
        window_losses.clear()
        print(
            f"[epoch {epoch} step {global_step}/{total_steps}] loss {history[-1]['train_loss'] or 0:.4f}  "
            f"val MRR@10 {metrics['mrr_at_10']:.4f}{'  (best)' if improved else ''}"
        )
        model.train()

    for epoch in range(1, args.epochs + 1):
        if global_step >= total_steps:
            break
        model.train()
        order = list(range(len(train_rows)))
        random.Random(args.seed * 1000 + epoch).shuffle(order)
        batches = [order[i : i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        last_checked = -1
        for b, idx in enumerate(batches):
            if global_step >= total_steps:  # --max-steps reached mid-epoch
                break
            rows = [train_rows[i] for i in idx]
            q_texts = [r["query"] for r in rows]
            pos_texts = [r["positive"] for r in rows]
            neg_rows = [fixed_negatives(r, k) for r in rows]
            flat = [neg_rows[j][kk] for kk in range(k) for j in range(len(rows))]
            enc = {"device": device, "max_length": args.max_length, "pooling": "mean", "grad": True, "amp": use_amp}
            q = training.encode_hf(model, tokenizer, q_texts, batch_size=len(rows), **enc)
            p = training.encode_hf(model, tokenizer, pos_texts, batch_size=len(rows), **enc)
            n_all = training.encode_hf(model, tokenizer, flat, batch_size=len(flat), **enc)
            negs = [n_all[kk * len(rows) : (kk + 1) * len(rows)] for kk in range(k)]
            if args.use_teacher_margins:
                loss = training.margin_mse_loss(q, p, negs, t_pos[idx].to(device), t_negs[idx].to(device))
            else:
                loss = training.mnrl_loss(q, p, negs, pos_texts, neg_rows, temperature=args.temperature)
                loss = loss + args.soft_margin_weight * training.soft_margin_loss(q, p, negs, margin=args.margin)
            if not torch.isfinite(loss):
                print(f"error: non-finite loss at epoch {epoch} batch {b}", file=sys.stderr)
                return 1
            window_losses.append(float(loss.detach().item()))
            scaler.scale(loss / training.accumulation_divisor(b, len(batches), args.grad_accum)).backward()
            if (b + 1) % args.grad_accum == 0 or b == len(batches) - 1:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if not use_amp or scaler.get_scale() >= scale_before:
                    scheduler.step()
                global_step += 1
                if args.val_check_steps and global_step % args.val_check_steps == 0:
                    validate(epoch)
                    last_checked = global_step
        if last_checked != global_step:
            validate(epoch)
    if global_step < total_steps:  # cannot happen (total_steps <= steps the loop can take); guards the math
        print(f"WARNING: stopped after {global_step} of {total_steps} planned optimizer steps.")

    # ---- restore best, save, export, then test once
    best.restore(model)
    model.eval()
    if best.best_step == 0:
        print("NOTE: fine-tuning never beat the base model on retriever val; exporting the BASE weights.")
    print(f"Best: step {best.best_step} val MRR@10 {best.best:.4f}")
    try:
        export = export_and_quantize_encoder(model, tokenizer, run.onnx_fp32, run.onnx_int8, hf_save_dir=run.hf_dir)
    except Exception as exc:
        print(f"error: ONNX export/quantization failed: {exc}", file=sys.stderr)
        return 1
    test_fp32 = test_int8 = None
    if test_examples is not None:
        test_fp32 = evaluate_onnx(run.onnx_fp32, run.hf_dir, test_examples, pool, args)
        test_int8 = evaluate_onnx(run.onnx_int8, run.hf_dir, test_examples, pool, args)
        print(
            f"Official test (n={test_fp32['n']}): FP32 MRR@10 {test_fp32['mrr_at_10']:.4f}  "
            f"INT8 MRR@10 {test_int8['mrr_at_10']:.4f}"
        )

    metrics = {
        "schema": SCHEMA,
        "variant": run.variant,
        "base_model": base_model,
        "loss": loss_name,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "train_file": _display_path(run.train_file, paths.root),
        "val_file": _display_path(run.val_file, paths.root),
        "retriever_split": {"train": len(train_rows), "val": len(val_rows)},
        "candidate_pool": len(pool),
        "candidate_pool_sources": sorted(raw) + ["retriever_positives"],
        "optimizer_steps": global_step,
        "test_split": "test" if test_examples is not None else None,
        "pre_finetune": {"val": pre_val, "test": pre_test},
        "best": {
            "step": best.best_step,
            "val": {k_: best_val[k_] for k_ in ("mrr_at_10", "recall_at_10", "option_accuracy")},
        },
        "history": history,
        "test_fp32": test_fp32,
        "test_int8_onnx": test_int8,
        **({"test_note": RATIONALE_TEST_NOTE} if rationale else {}),
        "artifacts": {
            "fp32_mb": export["fp32_mb"],
            "int8_mb": export["int8_mb"],
            "parity_max_abs_diff": export["parity_max_abs_diff"],
        },
        "config": {
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "grad_accum": args.grad_accum,
            "batch_size": args.batch_size,
            "num_negatives": k,
            "val_check_steps": args.val_check_steps,
            "seed": args.seed,
            "device": str(device),
            "amp": use_amp,
            "total_optimizer_steps": total_steps,
            "pooling": "mean",
        },
        "train_seconds": round(time.perf_counter() - started, 1),
        "plot_path": _display_path(run.plot, paths.root),
    }
    _write_json(run.metrics, metrics)
    save_plot(history, pre_val["mrr_at_10"], run.plot)
    fp32_mb, int8_mb = float(export["fp32_mb"]), float(export["int8_mb"])
    record = {
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "reduction_pct": round((1.0 - int8_mb / fp32_mb) * 100.0, 2) if fp32_mb > 0 else 0.0,
        "quantization": QUANTIZATION_LABEL,
    }
    if run.is_default_output:  # sizes are recorded only for the variant's shipped artifact names
        try:
            _merge_sizes(paths.artifact_sizes, run.variant, record)
        except (OSError, ValueError) as exc:
            print(f"error: could not update {paths.artifact_sizes}: {exc}", file=sys.stderr)
            return 1
    else:
        print(f"NOTE: custom --output-dir; {paths.artifact_sizes} not updated.")
    print(f"Wrote {run.metrics}, {run.onnx_int8}, {run.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
