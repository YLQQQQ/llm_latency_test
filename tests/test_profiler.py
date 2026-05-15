from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_latency_profiler.model_utils import LayerRef
from llm_latency_profiler.profiler import LayerCall, RawLayerCall, TransformerBlockProfiler, summarize_layer_calls


class SummarizeLayerCallsTest(unittest.TestCase):
    def test_drain_records_preserves_component(self) -> None:
        profiler = TransformerBlockProfiler([], [], torch.device("cpu"))
        profiler._raw_calls = [
            RawLayerCall(
                phase="decode",
                step=0,
                layer_index=0,
                layer_name="layers[0]",
                component="kv_write",
                start_marker=0.0,
                end_marker=0.001,
                device_type="cpu",
            )
        ]

        calls = profiler.drain_records()

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].component, "kv_write")

    def test_aggregates_prefill_and_decode_metrics(self) -> None:
        refs = [
            LayerRef(index=0, name="layers[0]", module=nn.Identity()),
            LayerRef(index=1, name="layers[1]", module=nn.Identity()),
        ]
        calls = [
            LayerCall(phase="prefill", step=0, layer_index=0, layer_name="layers[0]", duration_ms=1.0, component="transformer"),
            LayerCall(phase="decode", step=0, layer_index=0, layer_name="layers[0]", duration_ms=2.0, component="transformer"),
            LayerCall(phase="decode", step=1, layer_index=0, layer_name="layers[0]", duration_ms=3.0, component="transformer"),
            LayerCall(phase="prefill", step=0, layer_index=0, layer_name="layers[0]", duration_ms=0.4, component="kv_write"),
            LayerCall(phase="decode", step=0, layer_index=0, layer_name="layers[0]", duration_ms=0.6, component="kv_write"),
            LayerCall(phase="prefill", step=0, layer_index=0, layer_name="layers[0]", duration_ms=0.2, component="kv_read"),
            LayerCall(phase="decode", step=0, layer_index=0, layer_name="layers[0]", duration_ms=0.3, component="kv_read"),
            LayerCall(phase="prefill", step=0, layer_index=1, layer_name="layers[1]", duration_ms=4.0, component="transformer"),
            LayerCall(phase="decode", step=0, layer_index=1, layer_name="layers[1]", duration_ms=5.0, component="transformer"),
        ]

        summaries = summarize_layer_calls(calls, refs)

        self.assertEqual(len(summaries), 2)
        self.assertAlmostEqual(summaries[0].prefill_total_ms, 1.0)
        self.assertAlmostEqual(summaries[0].decode_total_ms, 5.0)
        self.assertAlmostEqual(summaries[0].decode_avg_ms, 2.5)
        self.assertAlmostEqual(summaries[0].decode_min_ms, 2.0)
        self.assertAlmostEqual(summaries[0].decode_max_ms, 3.0)
        self.assertEqual(summaries[0].call_count, 3)
        self.assertAlmostEqual(summaries[0].kv_cache_total_ms, 1.5)
        self.assertAlmostEqual(summaries[0].kv_read_total_ms, 0.5)
        self.assertAlmostEqual(summaries[0].kv_write_total_ms, 1.0)
        self.assertEqual(summaries[0].kv_read_call_count, 2)
        self.assertEqual(summaries[0].kv_write_call_count, 2)
        self.assertAlmostEqual(summaries[1].prefill_total_ms, 4.0)
        self.assertAlmostEqual(summaries[1].decode_total_ms, 5.0)
        self.assertEqual(summaries[1].call_count, 2)
        self.assertAlmostEqual(summaries[1].kv_cache_total_ms, 0.0)
        self.assertEqual(summaries[1].kv_read_call_count, 0)
        self.assertEqual(summaries[1].kv_write_call_count, 0)


if __name__ == "__main__":
    unittest.main()
