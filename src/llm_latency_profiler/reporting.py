from __future__ import annotations

import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from typing import Sequence

from .benchmark import BenchmarkResult


def _format_ms(value: float) -> str:
    return f"{value:10.3f}"


def _format_num(value: float) -> str:
    return f"{value:10.3f}"


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render_row(values: Sequence[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    separator = "-+-".join("-" * width for width in widths)
    lines = [render_row(headers), separator]
    lines.extend(render_row(row) for row in rows)
    return "\n".join(lines)


def format_benchmark_result(result: BenchmarkResult) -> str:
    lines: list[str] = []
    lines.append("Benchmark Summary")
    lines.append(f"Model: {result.model_name}")
    lines.append(f"Device: {result.device}")
    lines.append(f"Dtype: {result.dtype}")
    lines.append(f"Prompt tokens: {result.prompt_token_count}")
    lines.append(f"Generated tokens: {result.generated_token_count}")
    lines.append(f"Prefill latency (ms): {_format_ms(result.prefill_ms)}")
    lines.append(f"Decode latency total (ms): {_format_ms(result.decode_total_ms)}")
    lines.append(f"Total latency (ms): {_format_ms(result.total_ms)}")
    lines.append(f"Decode throughput (tok/s): {_format_num(result.throughput_tokens_per_second)}")
    if result.decode_step_ms:
        decode_steps = ", ".join(f"{step:.3f}" for step in result.decode_step_ms)
        lines.append(f"Decode steps (ms): {decode_steps}")
    lines.append("")
    lines.append("Generated Text")
    lines.append(result.generated_text)
    lines.append("")

    headers = [
        "Layer",
        "Prefill ms",
        "Decode total ms",
        "Decode avg ms",
        "Decode max ms",
        "KV total ms",
        "KV read ms",
        "KV write ms",
        "Calls",
    ]
    rows = [
        [
            summary.layer_name,
            f"{summary.prefill_total_ms:.3f}",
            f"{summary.decode_total_ms:.3f}",
            f"{summary.decode_avg_ms:.3f}",
            f"{summary.decode_max_ms:.3f}",
            f"{summary.kv_cache_total_ms:.3f}",
            f"{summary.kv_read_total_ms:.3f}",
            f"{summary.kv_write_total_ms:.3f}",
            str(summary.call_count),
        ]
        for summary in result.layer_summaries
    ]
    lines.append(_format_table(headers, rows) if rows else "No layer records were captured.")
    return "\n".join(lines)


def build_default_result_path(results_dir: str | Path = "results", now: datetime | None = None) -> Path:
    beijing_tz = timezone(timedelta(hours=8))
    current_time = now or datetime.now(beijing_tz)
    filename = f"results_{current_time.month}_{current_time.day}_{current_time:%H_%M}.json"
    return Path(results_dir) / filename


def save_benchmark_result(result: BenchmarkResult, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
