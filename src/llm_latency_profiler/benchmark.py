from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from .config import BenchmarkConfig
from .model_utils import (
    LayerRef,
    load_causal_lm,
    load_tokenizer,
    resolve_device,
    resolve_kv_attention_modules,
    resolve_transformer_blocks,
)
from .profiler import LayerCall, LayerSummary, TransformerBlockProfiler, summarize_layer_calls


@dataclass(slots=True)
class BenchmarkResult:
    model_name: str
    device: str
    dtype: str
    prompt: str
    prompt_token_count: int
    generated_token_count: int
    generated_token_ids: list[int]
    generated_text: str
    prefill_ms: float
    decode_step_ms: list[float]
    decode_total_ms: float
    total_ms: float
    throughput_tokens_per_second: float
    layer_calls: list[LayerCall]
    layer_summaries: list[LayerSummary]

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "dtype": self.dtype,
            "prompt": self.prompt,
            "prompt_token_count": self.prompt_token_count,
            "generated_token_count": self.generated_token_count,
            "generated_token_ids": self.generated_token_ids,
            "generated_text": self.generated_text,
            "prefill_ms": self.prefill_ms,
            "decode_step_ms": self.decode_step_ms,
            "decode_total_ms": self.decode_total_ms,
            "total_ms": self.total_ms,
            "throughput_tokens_per_second": self.throughput_tokens_per_second,
            "layer_calls": [call.to_dict() for call in self.layer_calls],
            "layer_summaries": [summary.to_dict() for summary in self.layer_summaries],
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _encode_prompt(tokenizer, prompt: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            rendered_prompt = prompt
    else:
        rendered_prompt = prompt

    encoded = tokenizer(rendered_prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    if input_ids.size(0) != 1:
        raise ValueError("This benchmark currently supports batch size 1 only.")
    return input_ids, attention_mask


def _warmup(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, device: torch.device) -> None:
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
        _sync_if_needed(device)
        past_key_values = outputs.past_key_values
        next_input_ids = input_ids[:, -1:]
        next_attention_mask = torch.cat(
            [attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))],
            dim=-1,
        )
        _ = model(
            input_ids=next_input_ids,
            attention_mask=next_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        _sync_if_needed(device)


def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    if logits.size(0) != 1:
        raise ValueError("This benchmark currently supports batch size 1 only.")
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled_logits = logits / temperature
    probabilities = torch.softmax(scaled_logits, dim=-1)
    if top_p < 1.0:
        sorted_probabilities, sorted_indices = torch.sort(probabilities, descending=True)
        cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
        cutoff_mask = cumulative_probabilities > top_p
        cutoff_mask[..., 0] = False
        sorted_probabilities = sorted_probabilities.masked_fill(cutoff_mask, 0.0)
        sorted_probabilities = sorted_probabilities / sorted_probabilities.sum(dim=-1, keepdim=True)
        sampled_index = torch.multinomial(sorted_probabilities, num_samples=1)
        return sorted_indices.gather(-1, sampled_index)
    return torch.multinomial(probabilities, num_samples=1)


def run_benchmark(config: BenchmarkConfig) -> BenchmarkResult:
    seed_everything(config.seed)
    device = resolve_device(config.device)
    tokenizer = load_tokenizer(
        config.model_name,
        trust_remote_code=config.trust_remote_code,
        hf_endpoint=config.hf_endpoint,
        local_files_only=config.local_files_only,
        cache_dir=config.cache_dir,
    )
    model = load_causal_lm(
        config.model_name,
        device=device,
        dtype_name=config.dtype,
        trust_remote_code=config.trust_remote_code,
        hf_endpoint=config.hf_endpoint,
        local_files_only=config.local_files_only,
        cache_dir=config.cache_dir,
    )
    layer_refs = resolve_transformer_blocks(model)
    kv_attention_refs: list[LayerRef] = []
    if config.profile_kv_cache:
        kv_attention_refs = resolve_kv_attention_modules(model, layer_refs)
    profiler = TransformerBlockProfiler(layer_refs, kv_attention_refs, device)
    profiler.attach()

    input_ids, attention_mask = _encode_prompt(tokenizer, config.prompt, device)
    if config.warmup:
        _warmup(model, input_ids, attention_mask, device)

    raw_start_index = profiler.raw_call_count
    layer_calls: list[LayerCall] = []
    generated_ids = input_ids
    decode_step_ms: list[float] = []
    generated_token_ids: list[int] = []

    total_start = time.perf_counter()
    with torch.inference_mode():
        profiler.set_phase("prefill", 0)
        prefill_start = time.perf_counter()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
        _sync_if_needed(device)
        prefill_ms = (time.perf_counter() - prefill_start) * 1000.0
        layer_calls.extend(profiler.drain_records(raw_start_index))
        raw_start_index = profiler.raw_call_count

        past_key_values = outputs.past_key_values
        for step in range(config.max_new_tokens):
            next_input_ids = generated_ids[:, -1:]
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))],
                dim=-1,
            )
            profiler.set_phase("decode", step)
            step_start = time.perf_counter()
            outputs = model(
                input_ids=next_input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            _sync_if_needed(device)
            step_ms = (time.perf_counter() - step_start) * 1000.0
            decode_step_ms.append(step_ms)
            layer_calls.extend(profiler.drain_records(raw_start_index))
            raw_start_index = profiler.raw_call_count

            logits = outputs.logits[:, -1, :]
            next_token = _sample_next_token(logits, config.temperature, config.top_p)
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)
            generated_token_ids.append(int(next_token.item()))
            past_key_values = outputs.past_key_values

    total_ms = (time.perf_counter() - total_start) * 1000.0
    decode_total_ms = float(sum(decode_step_ms))
    throughput_tokens_per_second = (
        1000.0 * len(generated_token_ids) / decode_total_ms if decode_total_ms > 0.0 else 0.0
    )
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    layer_summaries = summarize_layer_calls(layer_calls, layer_refs)

    return BenchmarkResult(
        model_name=config.model_name,
        device=device.type,
        dtype=config.dtype,
        prompt=config.prompt,
        prompt_token_count=int(input_ids.size(-1)),
        generated_token_count=len(generated_token_ids),
        generated_token_ids=generated_token_ids,
        generated_text=generated_text,
        prefill_ms=prefill_ms,
        decode_step_ms=decode_step_ms,
        decode_total_ms=decode_total_ms,
        total_ms=total_ms,
        throughput_tokens_per_second=throughput_tokens_per_second,
        layer_calls=layer_calls,
        layer_summaries=layer_summaries,
    )
