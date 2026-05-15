from __future__ import annotations

from pathlib import Path
import os
from pkgutil import extend_path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

_package_root = Path(__file__).resolve().parent
_src_package = _package_root.parent / "src" / "llm_latency_profiler"

__path__ = extend_path(__path__, __name__)  # type: ignore[name-defined]
if _src_package.exists():
    src_path = str(_src_package)
    if src_path not in __path__:
        __path__.append(src_path)

from .benchmark import BenchmarkConfig, BenchmarkResult, run_benchmark
from .model_utils import LayerRef, load_causal_lm, load_tokenizer, resolve_kv_attention_modules, resolve_transformer_blocks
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