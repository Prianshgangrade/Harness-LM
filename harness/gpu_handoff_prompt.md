# GPU Machine Continuation Prompt

Read `CLAUDE.md`, `harness/progress.md`, `harness/features.json`, and `context/01-04` first. Check git status and ensure you are on the latest `antigravity-edge-v2` commit (`166 / 175` features already pass offline/CPU and `local-model`; only `CLI-012` and `GPU-001`..`GPU-008` remain).

Your goal is to take this repository cleanly to **175 / 175** passing features on the GPU machine, strictly following every boundary, single-implementation, leakage-guard, provenance, and raw-answer rule in `CLAUDE.md` and `context/01-04`.

## 1. Environment & GPU setup
1. Verify the NVIDIA GPU (`nvidia-smi`) and install CUDA PyTorch first so pip does not swap in a CPU build (see `requirements-gpu.txt` for `cu126`, `cu124`, or `cu128` for Blackwell), then:
   - `pip install -r requirements-gpu.txt`
   - `pip install -e ".[api,dev,rerank,llm,app,train]" --no-deps`
   - Install `llama-cpp-python` wheel (GPU or CPU).
2. Run and verify `GPU-001`:
   - `python scripts/check_gpu.py`
   - `python harness/verify_local.py gpu`
3. Ensure a `llama.cpp` checkout built at tag `b4600` (`config.LLAMA_CPP_TAG`) is available (with `llama-quantize` and `convert_hf_to_gguf.py`) for QLoRA GGUF export (`GPU-008`).

## 2. Fetch non-gitignored assets & verify network / smoke GPU checks
1. Download datasets and local models (gitignored in `.gitignore`):
   - `python scripts/download_medqa.py`
   - `python scripts/download_model.py --reranker --tinyllama`
2. Verify `CLI-012` (`@pytest.mark.network`):
   - `python -m pytest tests/test_cli.py -q --no-skips -k CLI_012`
3. Verify `GPU-002`:
   - `python -m pytest tests/test_gpu_training.py -q --no-skips -k GPU_002`

## 3. Full GPU training, calibration, export, and evaluation pipeline
Run these steps in order (never bypass leakage guards):

1. **NFCorpus BGE distillation -> INT8 ONNX (`GPU-003`):**
   - `python scripts/distill.py --device cuda`
   - Verify `python -m pytest tests/test_gpu_training.py -q --no-skips -k GPU_003`
2. **MedQA student fine-tuning (`GPU-004`):**
   - `python scripts/preprocess_medqa.py`
   - `python scripts/finetune_medqa.py --device cuda --variant medqa`
   - Verify `python -m pytest tests/test_gpu_training.py -q --no-skips -k GPU_004`
   - *Important for `GPU-006`:* commit the refreshed MedQA artifacts/metrics before step 4 so `GPU-006` sees the MedQA artifacts unchanged relative to `git HEAD`.
3. **Medical datasets + rationale student (`GPU-006`):**
   - `python scripts/build_medical_datasets.py`
   - `python scripts/build_medical_datasets.py --check`
   - `python scripts/finetune_medqa.py --device cuda --variant rationale`
   - Verify `python -m pytest tests/test_gpu_training.py -q --no-skips -k GPU_006`
4. **Qwen2.5-1.5B QLoRA SFT & GGUF export (`GPU-007`, `GPU-008`):**
   - `python scripts/finetune_qwen_qlora.py --download-base`
   - Verify `python -m pytest tests/test_gpu_training.py -q --no-skips -k GPU_007`
   - `python scripts/export_qwen_gguf.py --llama-cpp-dir <PATH_TO_LLAMA_CPP>`
5. **Re-calibrate retrieval confidence thresholds & update `config/edge_config.yaml`:**
   - Run `python scripts/calibrate_confidence.py --encoder <KEY> --corpus <CORPUS>` across `medqa_ft`, `distilled`, and `rationale_ft` on `medqa-memory`, `medqa-memory-demo`, and `med-knowledge` (writing `results/confidence_calibration.json` and updating `retriever.confidence` in `config/edge_config.yaml`).
6. **Final scored evaluations & integrity manifest:**
   - `python scripts/eval_retriever.py --split test` (`results/retriever_eval.json`)
   - `harness-lm eval-medqa --eval-split test --corpus-split train` (`results/medqa_rag_eval.json`)
   - `python scripts/eval_clinical_rag.py --configs all --limit 500` (`results/clinical_rag_eval.json`)
   - `python scripts/eval_pubmedqa.py` (`results/pubmedqa_rag_eval.json`, reading comprehension only)
   - `python scripts/prepare_offline_bundle.py --include-corpora` and `python scripts/prepare_offline_bundle.py --check`

## 4. Docs update & full hardware gate (`GPU-005`, `GPU-008`, `175 / 175`)
1. Update `README.md` (`Results` tables and `<!-- MEDQA_RAG_TABLE:BEGIN -->...<!-- MEDQA_RAG_TABLE:END -->`) citing `results/retriever_eval.json`, `results/medqa_rag_eval.json`, and `results/clinical_rag_eval.json` with exact `n`, 95% Wilson CIs, and paired McNemar / Holm-adjusted p-values only (no relative-improvement percentages, and nothing matching `harness/doc_claims.json`). Update any remaining "pending regeneration" notes per `DOC-004`/`DOC-005` once metrics are regenerated, and re-verify `python harness/run_features.py docs`.
2. Verify `GPU-005` and `GPU-008`:
   - `python -m pytest tests/test_gpu_training.py -q --no-skips -k "GPU_005 or GPU_008"`
3. Run full validation:
   - `python harness/verify_local.py hardware`
   - `bash harness/quality_gate.sh all --hardware`
4. Flip `passes: true` in `harness/features.json` only for tests verified passing in this session, run `python harness/hooks/dispatch.py check-features`, `check-boundaries`, `sync-progress`, and update `harness/progress.md` to `175 / 175`.
