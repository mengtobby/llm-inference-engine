"""Run Phase 4 cache allocation and gather benchmarks."""

import argparse
import json
import logging
from pathlib import Path

import torch

from minivllm.benchmark import machine_info, to_markdown
from minivllm.config import load_config
from minivllm.generate import find_model_dir
from minivllm.hub import load_stop_ids
from minivllm.paging_bench import bench_allocation, bench_gather
from minivllm.scheduler import SchedulerConfig
from minivllm.tokenizer import format_chat, load_tokenizer
from minivllm.weights import load_weights

CHAT_QUESTIONS = (
    "What is the capital of France?",
    "Name three primary colors.",
    "What is 12 times 12?",
    "Who wrote Hamlet?",
    "How many days are in a leap year?",
    "What is the largest planet?",
    "What is the chemical symbol for water?",
    "Name a mammal that can fly.",
    "What is the square root of 81?",
    "Which ocean is the largest?",
    "What language is spoken in Brazil?",
    "How many sides does a hexagon have?",
    "Explain how a hash table works.",
    "Write a short story about a robot learning to paint.",
    "Describe the water cycle in detail.",
    "Explain the causes of the seasons.",
    "How does a bicycle stay balanced?",
    "Describe how a seed grows into a tree.",
    "Explain the difference between weather and climate.",
    "How do vaccines train the immune system?",
    "Describe the steps involved in baking bread.",
    "Explain how a solar panel produces electricity.",
    "Compare renewable and nonrenewable energy sources.",
    "Write a poem about a quiet forest.",
)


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
    settings = {
        "threads": args.threads,
        "device": args.device,
        "max_new_tokens": 256,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 512,
        "block_sizes": [1, 8, 16, 64, 256],
        "gather_batch_sizes": [1, 16],
        "history": 256,
        "gather_block_sizes": [1, 16, 256],
        "repeats": 15,
    }
    logging.info("Loading model and tokenizer")
    directory = find_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config, device=args.device)
    tokenizer = load_tokenizer(directory)
    stop_ids = load_stop_ids(directory)
    prompts = [tokenizer.encode(format_chat([("user", q)])) for q in CHAT_QUESTIONS]
    limits = [
        (
            "reserve, 2048 slots",
            SchedulerConfig(16, 512, 2048, block_size=16, allocation="reserve"),
        ),
        ("on demand, 2048 slots", SchedulerConfig(16, 512, 2048, block_size=16)),
        ("on demand, 1024 slots", SchedulerConfig(16, 512, 1024, block_size=16)),
    ]
    logging.info("Measuring allocation policies")
    allocation = bench_allocation(
        weights, config, prompts, settings["max_new_tokens"], stop_ids, limits
    )
    logging.info("Measuring block sizes")
    sizes = [
        (str(b), SchedulerConfig(16, 512, 2048, block_size=b)) for b in settings["block_sizes"]
    ]
    block_size = bench_allocation(
        weights, config, prompts, settings["max_new_tokens"], stop_ids, sizes
    )
    logging.info("Measuring gather cost")
    # Batch sizes 1 and 16 at the default block size; other block sizes at batch 16 only.
    gather = [
        row
        for size in settings["gather_block_sizes"]
        for row in bench_gather(
            weights,
            config,
            settings["gather_batch_sizes"] if size == 16 else [16],
            settings["history"],
            size,
            settings["repeats"],
        )
    ]
    result = {
        "machine": machine_info(),
        "settings": settings,
        "allocation": allocation,
        "block_size": block_size,
        "gather": gather,
    }
    markdown = "# Phase 4 benchmark\n"
    for title, rows in (("Allocation", allocation), ("Block size", block_size), ("Gather", gather)):
        markdown += f"\n## {title}\n\n{to_markdown(rows)}\n"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "phase4.json"
    md_path = args.output_dir / "phase4.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    logging.info("Wrote %s and %s", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
