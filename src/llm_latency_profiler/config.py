from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class BenchmarkConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt: str = "Explain what transformer latency profiling measures."
    max_new_tokens: int = 16
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 42
    device: str = "auto"
    dtype: str = "auto"
    trust_remote_code: bool = False
    hf_endpoint: str | None = "https://hf-mirror.com"
    local_files_only: bool = False
    cache_dir: str | None = None
    profile_kv_cache: bool = True
    warmup: bool = True
