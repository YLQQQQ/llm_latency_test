from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .model_utils import LayerRef


@dataclass(slots=True)
class RawLayerCall:
    phase: str
    step: int
    layer_index: int
    layer_name: str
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

    def to_dict(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "step": self.step,
            "layer_index": self.layer_index,
            "layer_name": self.layer_name,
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
        }


class TransformerBlockProfiler:
    def __init__(self, layers: Sequence[LayerRef], device: torch.device) -> None:
        self.layers = list(layers)
        self.device = device
        self.device_type = device.type
        self.use_cuda_events = device.type == "cuda"
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._pending: dict[int, tuple[int, str, str, int, Any]] = {}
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
        self._raw_calls.clear()
        self._phase = "idle"
        self._step = -1

    def attach(self) -> None:
        if self._handles:
            return
        for ref in self.layers:
            self._handles.append(ref.module.register_forward_pre_hook(self._make_pre_hook(ref)))
            self._handles.append(ref.module.register_forward_hook(self._make_post_hook(ref)))

    def detach(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            handle.remove()
        self._pending.clear()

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
                )
            )
        return finalized

    def _make_pre_hook(self, ref: LayerRef):
        def pre_hook(module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
            if self.use_cuda_events:
                marker: Any = torch.cuda.Event(enable_timing=True)
                marker.record()
            else:
                marker = time.perf_counter()
            self._pending[id(module)] = (ref.index, ref.name, self._phase, self._step, marker)

        return pre_hook

    def _make_post_hook(self, ref: LayerRef):
        def post_hook(module: torch.nn.Module, inputs: tuple[object, ...], output: object) -> object:
            pending = self._pending.pop(id(module), None)
            if pending is None:
                return output
            layer_index, layer_name, phase, step, start_marker = pending
            if self.use_cuda_events:
                end_marker: Any = torch.cuda.Event(enable_timing=True)
                end_marker.record()
            else:
                end_marker = time.perf_counter()
            self._raw_calls.append(
                RawLayerCall(
                    phase=phase,
                    step=step,
                    layer_index=layer_index,
                    layer_name=layer_name,
                    start_marker=start_marker,
                    end_marker=end_marker,
                    device_type=self.device_type,
                )
            )
            return output

        return post_hook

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
        prefill_values = [call.duration_ms for call in calls if call.phase == "prefill"]
        decode_values = [call.duration_ms for call in calls if call.phase == "decode"]
        decode_total = float(sum(decode_values))
        decode_avg = float(decode_total / len(decode_values)) if decode_values else 0.0
        decode_min = float(min(decode_values)) if decode_values else 0.0
        decode_max = float(max(decode_values)) if decode_values else 0.0
        summaries.append(
            LayerSummary(
                layer_index=ref.index,
                layer_name=ref.name,
                prefill_total_ms=float(sum(prefill_values)),
                decode_total_ms=decode_total,
                decode_avg_ms=decode_avg,
                decode_min_ms=decode_min,
                decode_max_ms=decode_max,
                call_count=len(calls),
            )
        )
    return summaries
