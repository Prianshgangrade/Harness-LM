"""Shared ONNX encoding, export, and INT8 quantization utilities for HARNESS-LM."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

# Guard fast Rust tokenizers against concurrent Streamlit ScriptRunner thread panics.
_TOKENIZER_LOCK = threading.Lock()


def resolve_default_student_paths() -> Tuple[str, str]:
    """Return `(onnx_path, tokenizer_dir)` preferring the MedQA fine-tuned ONNX student when present."""
    candidates = [
        ("outputs/medqa_student_quantized.onnx", "outputs/medqa_student_hf"),
        ("outputs/harness_lm/student_onnx/student_encoder_quantized.onnx", "outputs/harness_lm/student_hf"),
    ]
    for onnx_path, hf_dir in candidates:
        if Path(onnx_path).exists() and Path(hf_dir).exists():
            return onnx_path, hf_dir
    return candidates[-1]


def encode_onnx_texts(
    texts: Sequence[str],
    tokenizer: Any,
    session: Any,
    max_length: int = 256,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode texts into float32 embeddings using an ONNX Runtime session.

    Supports both HuggingFace `PreTrainedTokenizerBase` and fast `tokenizers.Tokenizer`.
    """
    text_list = list(texts)
    if not text_list:
        return np.empty((0, 0), dtype=np.float32)

    is_rust_tokenizer = hasattr(tokenizer, "encode_batch") and not callable(tokenizer)
    embeddings_list: List[np.ndarray] = []

    for start in range(0, len(text_list), batch_size):
        batch = text_list[start : start + batch_size]
        with _TOKENIZER_LOCK:
            if is_rust_tokenizer:
                tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
                tokenizer.enable_truncation(max_length=max_length)
                encoded = tokenizer.encode_batch(batch)
                inputs = {
                    "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
                    "attention_mask": np.array([item.attention_mask for item in encoded], dtype=np.int64),
                }
            else:
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="np",
                )
                inputs = {
                    "input_ids": encoded["input_ids"].astype(np.int64, copy=False),
                    "attention_mask": encoded["attention_mask"].astype(np.int64, copy=False),
                }

        outputs = session.run(["embeddings"], inputs)
        embeddings_list.append(outputs[0])

    return np.concatenate(embeddings_list, axis=0).astype(np.float32, copy=False)


def export_and_quantize_encoder(
    encoder_model: Any,
    tokenizer: Any,
    onnx_path: Union[str, Path],
    quantized_onnx_path: Optional[Union[str, Path]] = None,
    hf_save_dir: Optional[Union[str, Path]] = None,
    sequence_length: int = 256,
) -> None:
    """Save HuggingFace encoder, export FP32 ONNX (opset 17), and quantize to INT8."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class _TextEncoderWrapper(nn.Module):
        def __init__(self, encoder: nn.Module) -> None:
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).type_as(outputs.last_hidden_state)
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return F.normalize(pooled.float(), p=2, dim=1)

    if hf_save_dir is not None:
        hf_dir = Path(hf_save_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        encoder_model.save_pretrained(hf_dir)
        tokenizer.save_pretrained(hf_dir)

    onnx_file = Path(onnx_path)
    onnx_file.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = encoder_model.to("cpu").eval()
    wrapper = _TextEncoderWrapper(cpu_model)
    dummy_input_ids = torch.ones(1, sequence_length, dtype=torch.long)
    dummy_attention_mask = torch.ones_like(dummy_input_ids)

    torch.onnx.export(
        wrapper,
        (dummy_input_ids, dummy_attention_mask),
        str(onnx_file),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "embeddings": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    if quantized_onnx_path is not None:
        quant_file = Path(quantized_onnx_path)
        quant_file.parent.mkdir(parents=True, exist_ok=True)
        quantize_dynamic(
            model_input=onnx_file,
            model_output=quant_file,
            weight_type=QuantType.QUInt8,
        )

