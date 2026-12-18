"""THE llama.cpp engine of HARNESS-LM (context/02 section 11): `EdgeLLMEngine`, its Phi-2-default subclass
`LlamaCppGenerator` and per-call `GenerationStats`. `llama_cpp` itself is imported only when an engine is built."""

from harness_lm.edge_llm_engine.engine import EdgeLLMEngine, GenerationStats, LlamaCppGenerator, supports_gpu_offload

__all__ = ["EdgeLLMEngine", "GenerationStats", "LlamaCppGenerator", "supports_gpu_offload"]
