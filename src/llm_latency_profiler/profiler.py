from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .model_utils import LayerRef


@dataclass(slots=True)
class RawLayerCall:
    phase: str
    step: int
    layer_index: int
    layer_name: str
    component: str
    start_marker: Any
    end_marker: Any
    device_type: str


@dataclass(slots=True)
class LayerCall:
    phase: str
    step: int
    layer_index: int
    layer_name: str
    duration_ms: float
    component: str = "transformer"

    def to_dict(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "step": self.step,
            "layer_index": self.layer_index,
            "layer_name": self.layer_name,
            "component": self.component,
            "duration_ms": self.duration_ms,
        }


@dataclass(slots=True)
class LayerSummary:
    layer_index: int
    layer_name: str
    prefill_total_ms: float
    decode_total_ms: float
    decode_avg_ms: float
    decode_min_ms: float
    decode_max_ms: float
    call_count: int
    kv_cache_total_ms: float = 0.0
    kv_cache_avg_ms: float = 0.0
    kv_cache_min_ms: float = 0.0
    kv_cache_max_ms: float = 0.0
    kv_cache_call_count: int = 0
    kv_read_total_ms: float = 0.0
    kv_read_avg_ms: float = 0.0
    kv_read_min_ms: float = 0.0
    kv_read_max_ms: float = 0.0
    kv_read_call_count: int = 0
    kv_write_total_ms: float = 0.0
    kv_write_avg_ms: float = 0.0
    kv_write_min_ms: float = 0.0
    kv_write_max_ms: float = 0.0
    kv_write_call_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "layer_index": self.layer_index,
            "layer_name": self.layer_name,
            "prefill_total_ms": self.prefill_total_ms,
            "decode_total_ms": self.decode_total_ms,
            "decode_avg_ms": self.decode_avg_ms,
            "decode_min_ms": self.decode_min_ms,
            "decode_max_ms": self.decode_max_ms,
            "call_count": self.call_count,
            "kv_cache_total_ms": self.kv_cache_total_ms,
            "kv_cache_avg_ms": self.kv_cache_avg_ms,
            "kv_cache_min_ms": self.kv_cache_min_ms,
            "kv_cache_max_ms": self.kv_cache_max_ms,
            "kv_cache_call_count": self.kv_cache_call_count,
            "kv_read_total_ms": self.kv_read_total_ms,
            "kv_read_avg_ms": self.kv_read_avg_ms,
            "kv_read_min_ms": self.kv_read_min_ms,
            "kv_read_max_ms": self.kv_read_max_ms,
            "kv_read_call_count": self.kv_read_call_count,
            "kv_write_total_ms": self.kv_write_total_ms,
            "kv_write_avg_ms": self.kv_write_avg_ms,
            "kv_write_min_ms": self.kv_write_min_ms,
            "kv_write_max_ms": self.kv_write_max_ms,
            "kv_write_call_count": self.kv_write_call_count,
        }


class TransformerBlockProfiler:
    def __init__(self, layers: Sequence[LayerRef], kv_attention_layers: Sequence[LayerRef], device: torch.device) -> None:
        self.layers = list(layers)
        self.kv_attention_layers = list(kv_attention_layers)
        self.device = device
        self.device_type = device.type
        self.use_cuda_events = device.type == "cuda"
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._pending: dict[int, tuple[int, str, str, int, str, Any]] = {}
        self._kv_contexts: dict[int, _KVContext] = {}
        self._original_attention_get_interface: Callable[[str | None, Callable], Callable] | None = None
        self._raw_calls: list[RawLayerCall] = []
        self._phase = "idle"
        self._step = -1

    @property
    def raw_call_count(self) -> int:
        return len(self._raw_calls)

    @property
    def raw_calls(self) -> list[RawLayerCall]:
        return list(self._raw_calls)

    def clear(self) -> None:
        self._pending.clear()
        self._kv_contexts.clear()
        self._raw_calls.clear()
        self._phase = "idle"
        self._step = -1

    def attach(self) -> None:
        if self._handles:
            return
        if self.kv_attention_layers:
            self._patch_attention_interface()
        for ref in self.layers:
            self._handles.append(ref.module.register_forward_pre_hook(self._make_pre_hook(ref, "transformer")))
            self._handles.append(ref.module.register_forward_hook(self._make_post_hook(ref, "transformer")))
        for ref in self.kv_attention_layers:
            self._handles.append(ref.module.register_forward_pre_hook(self._make_kv_pre_hook(ref), with_kwargs=True))
            self._handles.append(ref.module.register_forward_hook(self._make_kv_post_hook(ref), with_kwargs=True))

    def detach(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            handle.remove()
        self._pending.clear()
        self._kv_contexts.clear()
        self._restore_attention_interface()

    def set_phase(self, phase: str, step: int) -> None:
        self._phase = phase
        self._step = step

    def drain_records(self, from_index: int = 0) -> list[LayerCall]:
        finalized: list[LayerCall] = []
        for raw_call in self._raw_calls[from_index:]:
            finalized.append(
                LayerCall(
                    phase=raw_call.phase,
                    step=raw_call.step,
                    layer_index=raw_call.layer_index,
                    layer_name=raw_call.layer_name,
                    duration_ms=self._duration_ms(raw_call),
                    component=raw_call.component,
                )
            )
        return finalized

    def _patch_attention_interface(self) -> None:
        if self._original_attention_get_interface is not None:
            return

        self._original_attention_get_interface = ALL_ATTENTION_FUNCTIONS.get_interface

        def patched_get_interface(attn_implementation: str | None, default: Callable) -> Callable:
            attention_interface = self._original_attention_get_interface(attn_implementation, default)

            def wrapped_attention_interface(attention_module: torch.nn.Module, *args: object, **kwargs: object):
                context = self._kv_contexts.get(id(attention_module))
                if context is None:
                    return attention_interface(attention_module, *args, **kwargs)

                start_marker = self._make_marker()
                try:
                    return attention_interface(attention_module, *args, **kwargs)
                finally:
                    end_marker = self._make_marker()
                    self._raw_calls.append(
                        RawLayerCall(
                            phase=context.phase,
                            step=context.step,
                            layer_index=context.layer_index,
                            layer_name=context.layer_name,
                            component="kv_read",
                            start_marker=start_marker,
                            end_marker=end_marker,
                            device_type=self.device_type,
                        )
                    )

            return wrapped_attention_interface

        ALL_ATTENTION_FUNCTIONS.get_interface = patched_get_interface  # type: ignore[assignment]

    def _restore_attention_interface(self) -> None:
        if self._original_attention_get_interface is None:
            return
        ALL_ATTENTION_FUNCTIONS.get_interface = self._original_attention_get_interface  # type: ignore[assignment]
        self._original_attention_get_interface = None

    def _make_pre_hook(self, ref: LayerRef, component: str):
        def pre_hook(module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
            marker = self._make_marker()
            self._pending[id(module)] = (ref.index, ref.name, self._phase, self._step, component, marker)

        return pre_hook

    def _make_post_hook(self, ref: LayerRef, component: str):
        def post_hook(module: torch.nn.Module, inputs: tuple[object, ...], output: object) -> object:
            pending = self._pending.pop(id(module), None)
            if pending is None:
                return output
            layer_index, layer_name, phase, step, pending_component, start_marker = pending
            end_marker = self._make_marker()
            self._raw_calls.append(
                RawLayerCall(
                    phase=phase,
                    step=step,
                    layer_index=layer_index,
                    layer_name=layer_name,
                    component=pending_component,
                    start_marker=start_marker,
                    end_marker=end_marker,
                    device_type=self.device_type,
                )
            )
            return output

        return post_hook

    def _make_kv_pre_hook(self, ref: LayerRef):
        def pre_hook(module: torch.nn.Module, args: tuple[object, ...], kwargs: dict[str, object]) -> None:
            past_key_values = kwargs.get("past_key_values")
            if past_key_values is None or not hasattr(past_key_values, "update"):
                self._kv_contexts.pop(id(module), None)
                return

            context = _KVContext(
                layer_index=ref.index,
                layer_name=ref.name,
                phase=self._phase,
                step=self._step,
                cache=past_key_values,
                original_update=past_key_values.update,
            )

            def timed_update(*update_args: object, **update_kwargs: object):
                start_marker = self._make_marker()
                try:
                    return context.original_update(*update_args, **update_kwargs)
                finally:
                    end_marker = self._make_marker()
                    self._raw_calls.append(
                        RawLayerCall(
                            phase=context.phase,
                            step=context.step,
                            layer_index=context.layer_index,
                            layer_name=context.layer_name,
                            component="kv_write",
                            start_marker=start_marker,
                            end_marker=end_marker,
                            device_type=self.device_type,
                        )
                    )

            context.cache.update = timed_update  # type: ignore[method-assign]
            self._kv_contexts[id(module)] = context

        return pre_hook

    def _make_kv_post_hook(self, ref: LayerRef):
        def post_hook(module: torch.nn.Module, args: tuple[object, ...], kwargs: dict[str, object], output: object) -> object:
            context = self._kv_contexts.pop(id(module), None)
            if context is not None:
                context.cache.update = context.original_update  # type: ignore[method-assign]
            return output

        return post_hook

    def _make_marker(self) -> Any:
        if self.use_cuda_events:
            marker: Any = torch.cuda.Event(enable_timing=True)
            marker.record()
            return marker
        return time.perf_counter()

    @staticmethod
    def _duration_ms(raw_call: RawLayerCall) -> float:
        if raw_call.device_type == "cuda":
            return float(raw_call.start_marker.elapsed_time(raw_call.end_marker))
        return float((raw_call.end_marker - raw_call.start_marker) * 1000.0)


def summarize_layer_calls(raw_calls: Sequence[LayerCall], layer_refs: Sequence[LayerRef]) -> list[LayerSummary]:
    grouped: dict[int, list[LayerCall]] = defaultdict(list)
    for call in raw_calls:
        grouped[call.layer_index].append(call)

    summaries: list[LayerSummary] = []
    for ref in layer_refs:
        calls = grouped.get(ref.index, [])
        transformer_calls = [call for call in calls if call.component == "transformer"]
        kv_read_calls = [call for call in calls if call.component == "kv_read"]
        kv_write_calls = [call for call in calls if call.component == "kv_write"]
        prefill_values = [call.duration_ms for call in transformer_calls if call.phase == "prefill"]
        decode_values = [call.duration_ms for call in transformer_calls if call.phase == "decode"]
        kv_read_values = [call.duration_ms for call in kv_read_calls]
        kv_write_values = [call.duration_ms for call in kv_write_calls]
        kv_values = kv_read_values + kv_write_values
        decode_total = float(sum(decode_values))
        decode_avg = float(decode_total / len(decode_values)) if decode_values else 0.0
        decode_min = float(min(decode_values)) if decode_values else 0.0
        decode_max = float(max(decode_values)) if decode_values else 0.0
        kv_total = float(sum(kv_values))
        kv_avg = float(kv_total / len(kv_values)) if kv_values else 0.0
        kv_min = float(min(kv_values)) if kv_values else 0.0
        kv_max = float(max(kv_values)) if kv_values else 0.0
        kv_read_total = float(sum(kv_read_values))
        kv_read_avg = float(kv_read_total / len(kv_read_values)) if kv_read_values else 0.0
        kv_read_min = float(min(kv_read_values)) if kv_read_values else 0.0
        kv_read_max = float(max(kv_read_values)) if kv_read_values else 0.0
        kv_write_total = float(sum(kv_write_values))
        kv_write_avg = float(kv_write_total / len(kv_write_values)) if kv_write_values else 0.0
        kv_write_min = float(min(kv_write_values)) if kv_write_values else 0.0
        kv_write_max = float(max(kv_write_values)) if kv_write_values else 0.0
        summaries.append(
            LayerSummary(
                layer_index=ref.index,
                layer_name=ref.name,
                prefill_total_ms=float(sum(prefill_values)),
                decode_total_ms=decode_total,
                decode_avg_ms=decode_avg,
                decode_min_ms=decode_min,
                decode_max_ms=decode_max,
                call_count=len(transformer_calls),
                kv_cache_total_ms=kv_total,
                kv_cache_avg_ms=kv_avg,
                kv_cache_min_ms=kv_min,
                kv_cache_max_ms=kv_max,
                kv_cache_call_count=len(kv_read_calls) + len(kv_write_calls),
                kv_read_total_ms=kv_read_total,
                kv_read_avg_ms=kv_read_avg,
                kv_read_min_ms=kv_read_min,
                kv_read_max_ms=kv_read_max,
                kv_read_call_count=len(kv_read_calls),
                kv_write_total_ms=kv_write_total,
                kv_write_avg_ms=kv_write_avg,
                kv_write_min_ms=kv_write_min,
                kv_write_max_ms=kv_write_max,
                kv_write_call_count=len(kv_write_calls),
            )
        )
    return summaries


@dataclass(slots=True)
class _KVContext:
    layer_index: int
    layer_name: str
    phase: str
    step: int
    cache: Any
    original_update: Any
