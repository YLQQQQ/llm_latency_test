from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_latency_profiler.model_utils import LayerRef
from llm_latency_profiler.profiler import LayerCall, summarize_layer_calls


class SummarizeLayerCallsTest(unittest.TestCase):
    def test_aggregates_prefill_and_decode_metrics(self) -> None:
        refs = [
            LayerRef(index=0, name="layers[0]", module=nn.Identity()),
            LayerRef(index=1, name="layers[1]", module=nn.Identity()),
        ]
        calls = [
            LayerCall(phase="prefill", step=0, layer_index=0, layer_name="layers[0]", duration_ms=1.0),
            LayerCall(phase="decode", step=0, layer_index=0, layer_name="layers[0]", duration_ms=2.0),
            LayerCall(phase="decode", step=1, layer_index=0, layer_name="layers[0]", duration_ms=3.0),
            LayerCall(phase="prefill", step=0, layer_index=1, layer_name="layers[1]", duration_ms=4.0),
            LayerCall(phase="decode", step=0, layer_index=1, layer_name="layers[1]", duration_ms=5.0),
        ]

        summaries = summarize_layer_calls(calls, refs)

        self.assertEqual(len(summaries), 2)
        self.assertAlmostEqual(summaries[0].prefill_total_ms, 1.0)
        self.assertAlmostEqual(summaries[0].decode_total_ms, 5.0)
        self.assertAlmostEqual(summaries[0].decode_avg_ms, 2.5)
        self.assertAlmostEqual(summaries[0].decode_min_ms, 2.0)
        self.assertAlmostEqual(summaries[0].decode_max_ms, 3.0)
        self.assertEqual(summaries[0].call_count, 3)
        self.assertAlmostEqual(summaries[1].prefill_total_ms, 4.0)
        self.assertAlmostEqual(summaries[1].decode_total_ms, 5.0)
        self.assertEqual(summaries[1].call_count, 2)


if __name__ == "__main__":
    unittest.main()
