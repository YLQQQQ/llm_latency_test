from __future__ import annotations

import os
from pathlib import Path
import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(slots=True, frozen=True)
class LayerRef:
    index: int
    name: str
    module: nn.Module


KV_ATTENTION_CANDIDATE_NAMES: tuple[str, ...] = (
    "attn",
    "self_attn",
    "attention",
    "self_attention",
    "decoder_attn",
    "cross_attn",
)


def resolve_device(device_name: str) -> torch.device:
    normalized = device_name.lower().strip()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device '{device_name}'. Use auto, cpu, or cuda.")
    if normalized == "cuda" and not torch.cuda.is_available():
        warnings.warn("CUDA was requested but is not available; falling back to CPU.", stacklevel=2)
        return torch.device("cpu")
    return torch.device(normalized)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    normalized = dtype_name.lower().strip()
    if normalized == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Use auto, float16, float32, or bfloat16.")
    dtype = mapping[normalized]
    if device.type != "cuda" and dtype == torch.float16:
        warnings.warn("float16 on CPU is not recommended; using float32 instead.", stacklevel=2)
        return torch.float32
    return dtype


def _is_local_model_source(model_name: str) -> bool:
    return Path(model_name).expanduser().exists()


def _load_failure_message(model_name: str, local_files_only: bool) -> str:
    if local_files_only:
        return (
            f"Unable to load '{model_name}' from local files only. "
            "Make sure the model/tokenizer files are already cached locally or point --model to a local directory."
        )
    return (
        f"Unable to load '{model_name}' from the configured Hugging Face endpoint. "
        "If the network is unavailable, rerun with --hf-endpoint https://hf-mirror.com, point --model to a local "
        "directory, or first download the files once so they are cached locally."
    )


def _configure_hf_endpoint(hf_endpoint: str | None) -> None:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint


def load_tokenizer(
    model_name: str,
    trust_remote_code: bool = False,
    hf_endpoint: str | None = None,
    local_files_only: bool = False,
    cache_dir: str | None = None,
):
    _configure_hf_endpoint(hf_endpoint)
    resolved_local_files_only = local_files_only or _is_local_model_source(model_name)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=trust_remote_code,
            local_files_only=resolved_local_files_only,
            cache_dir=cache_dir,
        )
    except OSError as exc:
        raise RuntimeError(_load_failure_message(model_name, resolved_local_files_only)) from exc

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        elif tokenizer.sep_token is not None:
            tokenizer.pad_token = tokenizer.sep_token
        else:
            raise ValueError(
                "The tokenizer does not define a pad/eos/unk/sep token. "
                "Set a pad token before benchmarking."
            )
    tokenizer.padding_side = "left"
    return tokenizer


def load_causal_lm(
    model_name: str,
    device: torch.device,
    dtype_name: str = "auto",
    trust_remote_code: bool = False,
    hf_endpoint: str | None = None,
    local_files_only: bool = False,
    cache_dir: str | None = None,
):
    dtype = resolve_dtype(dtype_name, device)
    _configure_hf_endpoint(hf_endpoint)
    resolved_local_files_only = local_files_only or _is_local_model_source(model_name)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
            local_files_only=resolved_local_files_only,
            cache_dir=cache_dir,
        )
    except OSError as exc:
        raise RuntimeError(_load_failure_message(model_name, resolved_local_files_only)) from exc

    model.to(device)
    model.eval()
    return model


def _resolve_path(root: Any, path: Sequence[str]) -> Any | None:
    current = root
    for part in path:
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def _extract_blocks(container: Any) -> list[nn.Module] | None:
    if isinstance(container, nn.ModuleList):
        modules = list(container)
    elif isinstance(container, nn.Sequential):
        modules = list(container)
    elif isinstance(container, (list, tuple)) and all(isinstance(item, nn.Module) for item in container):
        modules = list(container)
    else:
        return None
    if not modules or not all(isinstance(item, nn.Module) for item in modules):
        return None
    return modules


def resolve_transformer_blocks(model: nn.Module) -> list[LayerRef]:
    candidate_paths: list[tuple[str, ...]] = [
        ("transformer", "h"),
        ("transformer", "layers"),
        ("gpt_neox", "layers"),
        ("model", "layers"),
        ("model", "decoder", "layers"),
        ("decoder", "layers"),
        ("layers",),
        ("h",),
    ]

    for path in candidate_paths:
        container = _resolve_path(model, path)
        modules = _extract_blocks(container)
        if modules is None:
            continue
        path_name = ".".join(path)
        return [LayerRef(index=index, name=f"{path_name}[{index}]", module=module) for index, module in enumerate(modules)]

    best_name: str | None = None
    best_modules: list[nn.Module] | None = None
    for name, candidate in model.named_modules():
        modules = _extract_blocks(candidate)
        if modules is None:
            continue
        if best_modules is None or len(modules) > len(best_modules):
            best_name = name
            best_modules = modules

    if best_modules is not None and best_name is not None:
        return [
            LayerRef(index=index, name=f"{best_name}[{index}]", module=module)
            for index, module in enumerate(best_modules)
        ]

    raise ValueError(
        "Unable to resolve transformer blocks from this model. "
        "Supported layouts include transformer.h, transformer.layers, gpt_neox.layers, model.layers, and decoder.layers."
    )


def resolve_kv_attention_modules(model: nn.Module, layer_refs: Sequence[LayerRef]) -> list[LayerRef]:
    resolved: list[LayerRef] = []

    for layer_ref in layer_refs:
        matched_name: str | None = None
        matched_module: nn.Module | None = None

        for child_name, child_module in layer_ref.module.named_modules():
            if not child_name:
                continue
            last_segment = child_name.rsplit(".", 1)[-1]
            if last_segment in KV_ATTENTION_CANDIDATE_NAMES:
                matched_name = child_name
                matched_module = child_module
                break

        if matched_name is None or matched_module is None:
            continue

        resolved.append(
            LayerRef(
                index=layer_ref.index,
                name=f"{layer_ref.name}.{matched_name}",
                module=matched_module,
            )
        )

    return resolved
