from __future__ import annotations

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from .benchmark import BenchmarkConfig, BenchmarkResult, run_benchmark
from .model_utils import LayerRef, load_causal_lm, load_tokenizer, resolve_transformer_blocks
from .profiler import LayerCall, LayerSummary, TransformerBlockProfiler, summarize_layer_calls

__all__ = [
    "BenchmarkConfig",
    "BenchmarkResult",
    "LayerCall",
    "LayerRef",
    "LayerSummary",
    "TransformerBlockProfiler",
    "load_causal_lm",
    "load_tokenizer",
    "resolve_kv_attention_modules",
    "resolve_transformer_blocks",
    "run_benchmark",
    "summarize_layer_calls",
]
