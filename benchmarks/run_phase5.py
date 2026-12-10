"""Run Phase 5 decode, end-to-end and operator profile benchmarks."""

import argparse
import json
import logging
from pathlib import Path

import torch
from run_phase4 import CHAT_QUESTIONS

from minivllm.benchmark import machine_info, to_markdown
from minivllm.config import load_config
from minivllm.decode_bench import bench_decode_step, bench_end_to_end, profile_decode_step
from minivllm.generate import find_model_dir
from minivllm.hub import load_stop_ids
from minivllm.scheduler import SchedulerConfig
from minivllm.tokenizer import format_chat, load_tokenizer
from minivllm.weights import load_weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(args.threads)
    # The Triton CPU interpreter proves correctness but its timing is meaningless (D-034).
    backends = (
        ("loop", "batched", "triton")
        if torch.device(args.device).type == "cuda"
        else ("loop", "batched")
    )
    settings = {
        "threads": args.threads,
        "device": args.device,
        "backends": backends,
        "batch_sizes": [1, 4, 8, 16],
        "history": 256,
        "block_size": 16,
        "repeats": 15,
        "max_new_tokens": 256,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 512,
        "max_cache_tokens": 2048,
        "profile_batch": 16,
        "profile_history": 256,
        "profile_top": 12,
    }
    logging.info("Loading model and tokenizer")
    directory = find_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config, device=args.device)
    tokenizer = load_tokenizer(directory)
    prompts = [tokenizer.encode(format_chat([("user", q)])) for q in CHAT_QUESTIONS]
    limits = SchedulerConfig(
        settings["max_num_seqs"],
        settings["max_num_batched_tokens"],
        settings["max_cache_tokens"],
        block_size=settings["block_size"],
    )
    logging.info("Measuring decode steps")
    decode = bench_decode_step(
        weights,
        config,
        settings["batch_sizes"],
        settings["history"],
        settings["block_size"],
        settings["repeats"],
        backends,
    )
    logging.info("Measuring end to end")
    end = bench_end_to_end(
        weights,
        config,
        prompts,
        settings["max_new_tokens"],
        load_stop_ids(directory),
        limits,
        backends,
    )
    logging.info("Profiling decode steps")
    profiles = [
        profile_decode_step(
            weights,
            config,
            settings["profile_batch"],
            settings["profile_history"],
            settings["block_size"],
            b,
            settings["profile_top"],
        )
        for b in backends
    ]
    result = {
        "machine": machine_info(),
        "settings": settings,
        "decode_step": decode,
        "end_to_end": end,
        "profile": profiles,
    }
    markdown = (
        "# Phase 5 benchmark\n\nTriton CPU interpreter timings are omitted "
        "because they are not meaningful.\n"
    )
    markdown += f"\n## Decode step\n\n{to_markdown(decode)}\n"
    markdown += f"\n## End to end\n\n{to_markdown(end)}\n\n## Profile\n"
    for profile in profiles:
        markdown += f"\n### {profile['backend']}\n\nTotal: {profile['total_ms']:.3f} ms; "
        markdown += f"operator calls: {profile['op_calls']}.\n\n{to_markdown(profile['top'])}\n"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = args.output_dir / "phase5.json", args.output_dir / "phase5.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    logging.info("Wrote %s and %s", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
