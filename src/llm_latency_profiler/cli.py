from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import BenchmarkConfig, run_benchmark
from .reporting import build_default_result_path, format_benchmark_result, save_benchmark_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-latency-profiler",
        description="Profile full inference and per-layer transformer latency for a local causal LM.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model name or local path.",
    )
    parser.add_argument(
        "--prompt",
        default="Explain what transformer latency profiling measures.",
        help="Prompt used for the benchmark run.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16, help="Number of tokens to decode.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature. 0 uses greedy decode.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling threshold.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Target device.")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "float32", "bfloat16"],
        help="Model weight dtype.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from Hugging Face repositories.",
    )
    parser.add_argument(
        "--hf-endpoint",
        type=str,
        default="https://hf-mirror.com",
        help="Hugging Face download endpoint. Use https://hf-mirror.com when the official site is slow or blocked.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not contact Hugging Face; only use files already present in the local cache or a local path.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional Hugging Face cache directory to use for model and tokenizer files.",
    )
    parser.add_argument(
        "--no-profile-kv-cache",
        action="store_true",
        help="Disable per-layer KV cache timing on attention modules.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the unprofiled warmup pass before measurement.",
    )
    parser.add_argument("--output", type=str, default=None, help="Write the full JSON result to this path.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = BenchmarkConfig(
        model_name=args.model,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        hf_endpoint=args.hf_endpoint,
        local_files_only=args.local_files_only,
        cache_dir=args.cache_dir,
        profile_kv_cache=not args.no_profile_kv_cache,
        warmup=not args.no_warmup,
    )

    result = run_benchmark(config)
    print(format_benchmark_result(result))

    output_path = Path(args.output) if args.output else build_default_result_path()
    path = save_benchmark_result(result, output_path)
    print(f"\nSaved JSON result to: {path}")


if __name__ == "__main__":
    main()
