"""QLoRA SFT of Qwen2.5-1.5B-Instruct on the MedMCQA rationale rows (context/02 section 22, 03 sections 4 and 7).

The training prompt IS the inference prompt: every SFT row is re-rendered from its parts with
``prompts.build_mcq_prompt_parts(..., template="chatml", style="rationale")`` and featurised by
``harness_lm.sft.build_sft_features`` (only the target + ``<|im_end|>`` is labelled). ``val`` selects the
checkpoint (lowest val loss); ``test`` is evaluated ONCE after restoring the best adapter and is reported as
"SFT test (MedMCQA train hold-out)".

Precision: bf16 when the GPU supports it, else fp16 autocast + ``torch.amp.GradScaler``; fp32 on CPU.
4-bit (bitsandbytes NF4) only on CUDA and never with ``--no-4bit``.

``--smoke`` builds a tiny random Qwen2 model + tokenizer locally (no download), trains LoRA on CPU without 4-bit
on synthetic rows and writes only under ``outputs/qwen_med_qlora_synthetic``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harness_lm.config import QWEN_BASE_MODEL, SFT_TARGET_MAX_TOKENS, Paths
from harness_lm.data import MedQAExample, read_jsonl, write_jsonl
from harness_lm.evaluation import wilson_interval
from harness_lm.generation import parse_option_letter
from harness_lm.offline import apply_offline_env
from harness_lm.offline_asset_manager import sha256_file
from harness_lm.prompts import PromptParts, build_mcq_prompt_parts, render_context_block
from harness_lm.sft import SFTFeatures, SFTStats, build_sft_dataset

logger = logging.getLogger("finetune_qwen_qlora")

METRICS_SCHEMA = "harness-lm.qlora.v1"
TEMPLATE = "chatml"
STYLE = "rationale"
END_TOKEN = "<|im_end|>"
LETTERS = "ABCD"
MCQ_MAX_NEW_TOKENS = 256  # = qwen_med mcq_max_tokens at inference (03 section 7)
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
IGNORE_INDEX = -100
SYNTHETIC_SUFFIX = "_synthetic"
TINY_SPECIAL_TOKENS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
# Qwen2's pre-tokenizer split pattern (tokenizer.json of Qwen2.5): the tiny test tokenizer uses the same rule so
# that the prompt segment boundaries behave like the real tokenizer's.
QWEN2_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


# ------------------------------------------------------------------------------------------------ args
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-model", default=None, help="local HF dir (default Paths.qwen_base_dir)")
    p.add_argument("--download-base", action="store_true", help=f"download {QWEN_BASE_MODEL} into --base-model")
    p.add_argument("--train-file", default=None)
    p.add_argument("--val-file", default=None)
    p.add_argument("--test-file", default=None)
    p.add_argument("--output-dir", default=None, help="default Paths.qlora_dir (smoke: ..._synthetic)")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    for name in ("max_length", "batch_size", "grad_accum", "epochs", "eval_every", "lora_r"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be >= 1")
    if args.max_steps is not None and args.max_steps < 1:
        p.error("--max-steps must be >= 1")
    return args


# ------------------------------------------------------------------------------------------------ precision policy
@dataclass(frozen=True)
class PrecisionPolicy:
    """``name`` is what qlora_metrics.json reports; ``autocast_dtype`` None = no autocast (fp32)."""

    name: str  # "bf16" | "fp16+gradscaler" | "fp32"
    device: str  # "cuda" | "cpu"
    autocast_dtype: Any
    use_grad_scaler: bool


def resolve_precision(torch_mod: Any, *, force_cpu: bool = False) -> PrecisionPolicy:
    """bf16 when ``torch.cuda.is_bf16_supported()``, else fp16 autocast + GradScaler; fp32 on CPU."""
    if not force_cpu and torch_mod.cuda.is_available():
        if torch_mod.cuda.is_bf16_supported():
            return PrecisionPolicy("bf16", "cuda", torch_mod.bfloat16, False)
        return PrecisionPolicy("fp16+gradscaler", "cuda", torch_mod.float16, True)
    return PrecisionPolicy("fp32", "cpu", None, False)


def resolve_load_in_4bit(*, no_4bit: bool, device: str) -> bool:
    """bitsandbytes 4-bit loading only on CUDA and only without ``--no-4bit``."""
    return device == "cuda" and not no_4bit


def autocast_context(torch_mod: Any, policy: PrecisionPolicy) -> contextlib.AbstractContextManager:
    """``torch.autocast`` for bf16/fp16 policies; a no-op context for fp32 (never an unconditional fp16 autocast)."""
    if policy.autocast_dtype is None:
        return contextlib.nullcontext()
    return torch_mod.autocast(device_type=policy.device, dtype=policy.autocast_dtype)


def make_grad_scaler(torch_mod: Any, policy: PrecisionPolicy) -> Any:
    """``torch.amp.GradScaler("cuda")`` for the fp16 policy, else None."""
    return torch_mod.amp.GradScaler("cuda") if policy.use_grad_scaler else None


def load_dtype(torch_mod: Any, policy: PrecisionPolicy) -> Any:
    """Weights dtype for a non-4-bit load: bf16 under the bf16 policy, fp32 otherwise (GradScaler needs fp32
    master weights)."""
    return torch_mod.bfloat16 if policy.name == "bf16" else torch_mod.float32


# ------------------------------------------------------------------------------------------------ prompts / rows
def render_training_parts(record: Mapping) -> PromptParts:
    """The inference prompt parts for an SFT row (chatml, rationale) with the row's stored context passages."""
    return build_mcq_prompt_parts(
        record["question"], record["options"], record.get("context_passages") or (), template=TEMPLATE, style=STYLE
    )


def training_record(record: Mapping) -> dict:
    """Copy of ``record`` whose prompt fields are re-rendered from its parts (what the trainer featurises)."""
    parts = render_training_parts(record)
    out = dict(record)
    out["prompt_prefix"], out["prompt_suffix"] = parts.prefix, parts.suffix
    out["prompt"] = parts.prefix + render_context_block(record.get("context_passages") or ()) + parts.suffix
    return out


def make_tokenize(tokenizer: Any) -> Callable[[str], list[int]]:
    """``tokenize(text)``: special tokens parsed as specials, no BOS/EOS added (02 section 6)."""

    def tokenize(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    return tokenize


def prepare_split(
    rows: Sequence[Mapping], tokenizer: Any, *, max_length: int, target_max_tokens: int = SFT_TARGET_MAX_TOKENS
) -> tuple[list[tuple[Mapping, SFTFeatures]], SFTStats, int]:
    """Re-render and featurise rows; returns (kept (record, features) pairs, stats, prompts that differed from the
    stored ``prompt``)."""
    rendered = [training_record(r) for r in rows]
    stale = sum(1 for r, n in zip(rows, rendered, strict=True) if r.get("prompt") != n["prompt"])
    kept, stats = build_sft_dataset(
        rendered,
        tokenize=make_tokenize(tokenizer),
        max_length=max_length,
        end_token=END_TOKEN,
        target_max_tokens=target_max_tokens,
        ignore_index=IGNORE_INDEX,
    )
    return kept, stats, stale


# ------------------------------------------------------------------------------------------------ smoke assets
_SYNTH_TOPICS = (
    ("beta blocker", "propranolol", "reduces heart rate by blocking beta adrenergic receptors"),
    ("loop diuretic", "furosemide", "inhibits the sodium potassium chloride cotransporter"),
    ("statin", "atorvastatin", "inhibits HMG CoA reductase in the liver"),
    ("proton pump inhibitor", "omeprazole", "blocks the gastric hydrogen potassium ATPase"),
    ("anticoagulant", "warfarin", "antagonises vitamin K dependent clotting factor synthesis"),
    ("antiplatelet", "aspirin", "irreversibly inhibits cyclooxygenase in platelets"),
    ("biguanide", "metformin", "decreases hepatic gluconeogenesis"),
    ("macrolide", "azithromycin", "binds the 50S ribosomal subunit"),
)
_DISTRACTORS = ("insulin", "digoxin", "heparin", "lithium", "prednisone", "amoxicillin")


def synthetic_sft_rows(seed: int = 42) -> dict[str, list[dict]]:
    """Deterministic synthetic SFT rows for ``--smoke`` (built with ``knowledge.make_sft_record``)."""
    from harness_lm.knowledge import make_sft_record

    rng = random.Random(seed)
    rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    n = 0
    for split, count in (("train", 16), ("val", 4), ("test", 4)):
        for i in range(count):
            cls, drug, mech = _SYNTH_TOPICS[(n + i) % len(_SYNTH_TOPICS)]
            letters = list(LETTERS)
            gold = letters[(n + i) % 4]
            wrong = rng.sample(_DISTRACTORS, 3)
            values = iter(wrong)
            options = tuple((k, drug if k == gold else next(values)) for k in letters)
            question = f"Synthetic {split} case {i}: which {cls} {mech} in patient number {n + i}?"
            explanation = f"The {cls} {drug} {mech}. " + ("It is a classic exam drug. " * (12 if i == 0 else 1))
            context = [
                f"{drug.capitalize()} is a {cls} that {mech}.",
                " ".join(f"background sentence {j} about pharmacology of {cls}." for j in range(40)),
            ]
            ex = MedQAExample(question=question, answer=drug, answer_idx=gold, options=options)
            rows[split].append(make_sft_record(ex, explanation, context, row_id=f"synth-{split}-{i}", split=split))
        n += count
    rows["train"].append(dict(rows["train"][0]))  # an exact duplicate: counted in duplicates_removed
    return rows


def build_tiny_qwen2_tokenizer(out_dir: Path) -> Any:
    """A tiny byte-level BPE tokenizer with Qwen2's split rule and chat specials; saved to ``out_dir``."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN2_SPLIT_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    corpus = [
        "Answer the multiple-choice question using the context provided below. Explain your reasoning briefly, then "
        'finish with a final line "Final Answer: <letter>" where <letter> is one of (A, B, C, D).',
        "Context:\n[Document 1]\ntext\n\n[END OF DOCUMENTS]\n\nQuestion: which drug?\nOptions:\nA. one\nB. two",
    ] + [f"{c} {d} {m} {x}" for c, d, m in _SYNTH_TOPICS for x in _DISTRACTORS]
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=list(TINY_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token=END_TOKEN, pad_token="<|endoftext|>", unk_token=None, model_max_length=4096
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(out_dir))
    return fast


def build_tiny_qwen2(out_dir: Path, seed: int = 0) -> Path:
    """Tiny random Qwen2ForCausalLM + tokenizer saved to ``out_dir`` (no download)."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    tokenizer = build_tiny_qwen2_tokenizer(out_dir)
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        bos_token_id=tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        eos_token_id=tokenizer.convert_tokens_to_ids(END_TOKEN),
        pad_token_id=tokenizer.pad_token_id,
    )
    Qwen2ForCausalLM(config).save_pretrained(str(out_dir), safe_serialization=True)
    return out_dir


# ------------------------------------------------------------------------------------------------ helpers
def dir_fingerprint(path: Path) -> str:
    """SHA-256 over (relative path, file SHA-256) of every file in ``path`` (sorted; caches skipped)."""
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and ".cache" not in p.relative_to(path).parts):
        h.update(f.relative_to(path).as_posix().encode("utf-8") + b"\0" + sha256_file(f).encode("ascii") + b"\n")
    return h.hexdigest()


def base_model_sha(base_dir: Path) -> str:
    """HF revision recorded by ``--download-base`` (``.revision``) when present, else the directory hash."""
    rev = base_dir / ".revision"
    if rev.is_file():
        return rev.read_text(encoding="utf-8").strip()
    return dir_fingerprint(base_dir)


def rel_or_str(paths: Paths, p: Path) -> str:
    try:
        return paths.relative(p)
    except ValueError:
        return Path(p).as_posix()


def seed_everything(torch_mod: Any, seed: int) -> None:
    random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def collate(batch: Sequence[SFTFeatures], pad_id: int, torch_mod: Any) -> dict[str, Any]:
    """Right-padded tensors; padded label positions are IGNORE_INDEX."""
    width = max(len(f.input_ids) for f in batch)
    ids, mask, labels = [], [], []
    for f in batch:
        pad = width - len(f.input_ids)
        ids.append(f.input_ids + [pad_id] * pad)
        mask.append([1] * len(f.input_ids) + [0] * pad)
        labels.append(f.labels + [IGNORE_INDEX] * pad)
    return {
        "input_ids": torch_mod.tensor(ids, dtype=torch_mod.long),
        "attention_mask": torch_mod.tensor(mask, dtype=torch_mod.long),
        "labels": torch_mod.tensor(labels, dtype=torch_mod.long),
    }


def mean_loss(
    model: Any, feats: Sequence[SFTFeatures], *, batch_size: int, pad_id: int, policy: PrecisionPolicy, torch_mod: Any
) -> float:
    """Token-weighted mean causal-LM loss over the labelled positions of ``feats``."""
    model.eval()
    total, tokens = 0.0, 0
    with torch_mod.no_grad():
        for start in range(0, len(feats), batch_size):
            batch = collate(feats[start : start + batch_size], pad_id, torch_mod)
            batch = {k: v.to(policy.device) for k, v in batch.items()}
            with autocast_context(torch_mod, policy):
                out = model(**batch)
            n = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum().item())
            total += float(out.loss.float().item()) * n
            tokens += n
    model.train()
    return total / tokens if tokens else float("nan")


def evaluate_test_mcq(
    model: Any,
    tokenizer: Any,
    kept: Sequence[tuple[Mapping, SFTFeatures]],
    *,
    policy: PrecisionPolicy,
    torch_mod: Any,
    max_new_tokens: int = MCQ_MAX_NEW_TOKENS,
) -> dict:
    """Greedy generation from each row's prompt, stopped at ``<|im_end|>``; strict rationale-style parsing."""
    end_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end_id
    model.eval()
    correct = failures = 0
    for record, feats in kept:
        n_prompt = next(i for i, lab in enumerate(feats.labels) if lab != IGNORE_INDEX)
        ids = torch_mod.tensor([feats.input_ids[:n_prompt]], dtype=torch_mod.long, device=policy.device)
        with torch_mod.no_grad(), autocast_context(torch_mod, policy):
            out = model.generate(
                input_ids=ids,
                attention_mask=torch_mod.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=end_id,
                pad_token_id=pad_id,
            )
        text = tokenizer.decode(out[0, n_prompt:].tolist(), skip_special_tokens=False)
        text = text.split(END_TOKEN, 1)[0]
        pred = parse_option_letter(text, record["options"], letters=LETTERS, style=STYLE)
        failures += pred is None
        correct += pred is not None and pred == record["answer_idx"]
    model.train()
    n = len(kept)
    lo, hi = wilson_interval(correct, n)
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "ci95": [lo, hi],
        "parse_failures": failures,
        "parse_failure_rate": failures / n if n else 0.0,
        "letters": LETTERS,
    }


def merge_adapter(base_dir: Path, adapter_dir: Path, merged_dir: Path, tokenizer: Any) -> None:
    """Reload the base in fp16 on CPU, apply the adapter, merge and save (input of export_qwen_gguf.py)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.float16, local_files_only=True)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))


# ------------------------------------------------------------------------------------------------ main
@dataclass
class RunPlan:
    base_dir: Path
    output_dir: Path
    files: dict[str, Path]
    synthetic: bool
    max_length: int
    batch_size: int
    grad_accum: int
    max_steps: int | None
    eval_every: int
    target_max_tokens: int


def plan_run(args: argparse.Namespace, paths: Paths) -> RunPlan:
    """Resolve paths/settings; ``--smoke`` builds the tiny model and synthetic rows under the synthetic dir."""
    if args.smoke:
        out = (
            Path(args.output_dir)
            if args.output_dir
            else paths.qlora_dir.with_name(paths.qlora_dir.name + SYNTHETIC_SUFFIX)
        )
        if out.resolve() == paths.qlora_dir.resolve():
            raise SystemExit("--smoke must not write to the real QLoRA output dir.")
        base_dir = build_tiny_qwen2(out / "tiny_base", seed=args.seed)
        rows = synthetic_sft_rows(args.seed)
        files = {}
        for split, split_rows in rows.items():
            files[split] = out / "data" / f"medmcqa_rationale_{split}.jsonl"
            write_jsonl(files[split], split_rows)
        return RunPlan(
            base_dir=base_dir,
            output_dir=out,
            files=files,
            synthetic=True,
            max_length=min(args.max_length, 256),
            batch_size=min(args.batch_size, 4),
            grad_accum=1,
            max_steps=args.max_steps or 6,
            eval_every=min(args.eval_every, 2),
            target_max_tokens=48,
        )
    files = {
        "train": Path(args.train_file) if args.train_file else paths.sft_split("train"),
        "val": Path(args.val_file) if args.val_file else paths.sft_split("val"),
        "test": Path(args.test_file) if args.test_file else paths.sft_split("test"),
    }
    return RunPlan(
        base_dir=Path(args.base_model) if args.base_model else paths.qwen_base_dir,
        output_dir=Path(args.output_dir) if args.output_dir else paths.qlora_dir,
        files=files,
        synthetic=False,
        max_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        target_max_tokens=SFT_TARGET_MAX_TOKENS,
    )


def download_base(base_dir: Path) -> None:
    """The only network action: snapshot of the base model into ``base_dir`` (+ ``.revision``)."""
    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi().model_info(QWEN_BASE_MODEL).sha
    snapshot_download(QWEN_BASE_MODEL, revision=revision, local_dir=str(base_dir))
    (base_dir / ".revision").write_text(f"{revision}\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    paths = Paths()
    if args.download_base and not args.smoke:
        download_base(Path(args.base_model) if args.base_model else paths.qwen_base_dir)
    apply_offline_env()

    import torch

    seed_everything(torch, args.seed)
    plan = plan_run(args, paths)
    for split, f in plan.files.items():
        if not f.is_file():
            print(f"Missing SFT {split} file {f}: run scripts/build_medical_datasets.py --only sft.", file=sys.stderr)
            return 1
    if not (plan.base_dir / "config.json").is_file():
        print(f"Base model not found in {plan.base_dir}: pass --download-base or --base-model DIR.", file=sys.stderr)
        return 1

    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    policy = resolve_precision(torch, force_cpu=plan.synthetic)
    load_in_4bit = resolve_load_in_4bit(no_4bit=args.no_4bit or plan.synthetic, device=policy.device)
    grad_ckpt = not args.no_grad_ckpt and policy.device == "cuda"
    logger.info("precision=%s device=%s 4bit=%s grad_ckpt=%s", policy.name, policy.device, load_in_4bit, grad_ckpt)

    tokenizer = AutoTokenizer.from_pretrained(str(plan.base_dir), local_files_only=True)
    end_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end_id

    splits: dict[str, list[tuple[Mapping, SFTFeatures]]] = {}
    stats: dict[str, SFTStats] = {}
    for split, f in plan.files.items():
        rows = read_jsonl(f)
        if split == "val" and args.max_val is not None:
            rows = rows[: args.max_val]
        splits[split], stats[split], stale = prepare_split(
            rows, tokenizer, max_length=plan.max_length, target_max_tokens=plan.target_max_tokens
        )
        if stale:
            logger.warning("%d %s row(s) carried a stale stored prompt; re-rendered from their parts.", stale, split)
        logger.info("%s: %s", split, asdict(stats[split]))
    if not splits["train"] or not splits["val"]:
        print("No usable train/val rows after featurisation.", file=sys.stderr)
        return 1
    train_feats = [f for _, f in splits["train"]]
    val_feats = [f for _, f in splits["val"]]
    test_feats = [f for _, f in splits["test"]]

    if load_in_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            print('bitsandbytes is not installed: pip install -e ".[qlora]" or pass --no-4bit.', file=sys.stderr)
            return 1
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=policy.autocast_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(plan.base_dir), quantization_config=quant, device_map={"": 0}, local_files_only=True
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(plan.base_dir), dtype=load_dtype(torch, policy), local_files_only=True
        ).to(policy.device)
        if grad_ckpt:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=list(LORA_TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.config.use_cache = False

    batches_per_epoch = math.ceil(len(train_feats) / plan.batch_size)
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / plan.grad_accum))
    total_steps = plan.max_steps if plan.max_steps is not None else steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.03 * total_steps)), total_steps)
    scaler = make_grad_scaler(torch, policy)

    out_dir = plan.output_dir
    adapter_dir, merged_dir = out_dir / "adapter", out_dir / "merged"
    history: list[dict] = []
    best: dict[str, Any] = {"step": None, "val_loss": math.inf}
    best_state: dict[str, Any] | None = None
    rng = random.Random(args.seed)
    step, micro, running, running_n = 0, 0, 0.0, 0
    t0 = time.perf_counter()

    def evaluate_and_select(model: Any) -> None:
        nonlocal best_state
        val_loss = mean_loss(
            model, val_feats, batch_size=plan.batch_size, pad_id=pad_id, policy=policy, torch_mod=torch
        )
        train_loss = running / running_n if running_n else float("nan")
        history.append({"step": step, "train_loss": train_loss, "val_loss": val_loss})
        logger.info("step %d/%d train_loss=%.4f val_loss=%.4f", step, total_steps, train_loss, val_loss)
        if val_loss < best["val_loss"]:
            best.update(step=step, val_loss=val_loss)
            best_state = {k: v.detach().to("cpu").clone() for k, v in get_peft_model_state_dict(model).items()}
            model.save_pretrained(str(adapter_dir))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    done = False
    for _epoch in range(args.epochs if plan.max_steps is None else 10**9):
        order = list(range(len(train_feats)))
        rng.shuffle(order)
        for start in range(0, len(order), plan.batch_size):
            batch = collate([train_feats[i] for i in order[start : start + plan.batch_size]], pad_id, torch)
            batch = {k: v.to(policy.device) for k, v in batch.items()}
            with autocast_context(torch, policy):
                loss = model(**batch).loss / plan.grad_accum
            (scaler.scale(loss) if scaler is not None else loss).backward()
            running += float(loss.item()) * plan.grad_accum
            running_n += 1
            micro += 1
            if micro % plan.grad_accum:
                continue
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % plan.eval_every == 0:
                evaluate_and_select(model)
                running, running_n = 0.0, 0
            if step >= total_steps:
                done = True
                break
        if done or plan.max_steps is None and _epoch + 1 >= args.epochs:
            break
    if not history or history[-1]["step"] != step:
        evaluate_and_select(model)
    train_seconds = time.perf_counter() - t0

    # restore the best (lowest val loss) adapter, then evaluate test ONCE
    assert best_state is not None
    set_peft_model_state_dict(model, {k: v.to(policy.device) for k, v in best_state.items()})
    model.config.use_cache = True
    test_loss = (
        mean_loss(model, test_feats, batch_size=plan.batch_size, pad_id=pad_id, policy=policy, torch_mod=torch)
        if test_feats
        else None
    )
    test_mcq = evaluate_test_mcq(model, tokenizer, splits["test"], policy=policy, torch_mod=torch)
    tokenizer.save_pretrained(str(adapter_dir))
    model = None  # free the training model before the fp16 merge reload
    merge_adapter(plan.base_dir, adapter_dir, merged_dir, tokenizer)

    manifest = paths.med_knowledge_manifest
    metrics = {
        "schema": METRICS_SCHEMA,
        "synthetic": plan.synthetic,
        "base_model": "tiny-random-qwen2 (built locally)" if plan.synthetic else QWEN_BASE_MODEL,
        "base_model_sha": base_model_sha(plan.base_dir),
        "template": TEMPLATE,
        "style": STYLE,
        "data": {
            "train_file": rel_or_str(paths, plan.files["train"]),
            "val_file": rel_or_str(paths, plan.files["val"]),
            "test_file": rel_or_str(paths, plan.files["test"]),
            "build_manifest_sha256": None if plan.synthetic or not manifest.is_file() else sha256_file(manifest),
            "rows": {split: stats[split].rows_out for split in ("train", "val", "test")},
            "stats": {split: asdict(stats[split]) for split in ("train", "val", "test")},
        },
        "config": {
            "max_length": plan.max_length,
            "batch_size": plan.batch_size,
            "grad_accum": plan.grad_accum,
            "epochs": args.epochs,
            "max_steps": plan.max_steps,
            "lr": args.lr,
            "lora": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "target_modules": list(LORA_TARGET_MODULES),
            },
            "load_in_4bit": load_in_4bit,
            "precision": policy.name,
            "grad_ckpt": grad_ckpt,
            "seed": args.seed,
        },
        "history": history,
        "best": {"step": best["step"], "val_loss": best["val_loss"]},
        "test": {"loss": test_loss, "mcq": test_mcq},
        "artifacts": {"adapter_dir": rel_or_str(paths, adapter_dir), "merged_dir": rel_or_str(paths, merged_dir)},
        "train_seconds": train_seconds,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "qlora_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Best step {best['step']} (val_loss {best['val_loss']:.4f}); SFT test (MedMCQA train hold-out): "
        f"accuracy {test_mcq['accuracy']:.3f} n={test_mcq['n']} -> {metrics_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
