from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_latency_profiler.model_utils import resolve_kv_attention_modules, resolve_transformer_blocks


class Block(nn.Module):
    def __init__(self, hidden_size: int = 4) -> None:
        super().__init__()
        self.self_attn = nn.Identity()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        return self.linear(x)


class GPTStyleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = types.SimpleNamespace(h=nn.ModuleList([Block(), Block()]))


class LlamaStyleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = types.SimpleNamespace(layers=nn.ModuleList([Block(), Block(), Block()]))


class ResolveTransformerBlocksTest(unittest.TestCase):
    def test_detects_gpt_style_blocks(self) -> None:
        refs = resolve_transformer_blocks(GPTStyleModel())
        self.assertEqual([ref.name for ref in refs], ["transformer.h[0]", "transformer.h[1]"])
        self.assertEqual(len(refs), 2)

    def test_detects_llama_style_blocks(self) -> None:
        refs = resolve_transformer_blocks(LlamaStyleModel())
        self.assertEqual([ref.name for ref in refs], ["model.layers[0]", "model.layers[1]", "model.layers[2]"])
        self.assertEqual(len(refs), 3)

    def test_detects_kv_attention_modules(self) -> None:
        model = GPTStyleModel()
        block_refs = resolve_transformer_blocks(model)
        kv_refs = resolve_kv_attention_modules(model, block_refs)

        self.assertEqual([ref.name for ref in kv_refs], ["transformer.h[0].self_attn", "transformer.h[1].self_attn"])
        self.assertEqual(len(kv_refs), 2)


if __name__ == "__main__":
    unittest.main()
