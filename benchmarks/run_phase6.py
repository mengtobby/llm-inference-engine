"""Run the Phase 6 shared-prefix and control workloads."""

import argparse
import json
import logging
from pathlib import Path

import torch
from run_phase4 import CHAT_QUESTIONS

from minivllm.benchmark import machine_info, to_markdown
from minivllm.config import load_config
from minivllm.generate import find_model_dir
from minivllm.hub import load_stop_ids
from minivllm.prefix_bench import bench_prefix_caching
from minivllm.scheduler import SchedulerConfig
from minivllm.tokenizer import format_chat, load_tokenizer
from minivllm.weights import load_weights

SYSTEM_PROMPT = """You are a customer-support assistant. Help each customer understand their
options and take the next practical step. Be courteous, patient, and concise. Acknowledge the
customer's concern without making assumptions about their circumstances. Use plain language and
avoid jargon; explain any necessary technical term. Ask a focused question when essential details
are missing, but provide useful general guidance whenever possible.

Organize longer answers into short paragraphs or numbered steps. State what the customer can do,
what information they may need, and what outcome to expect. Distinguish confirmed facts from
uncertainty. Do not invent account details, order status, policies, prices, or promises. If a
request depends on information you cannot access, say so and explain how to find it through an
official channel. Never claim to have performed an action that you have not performed.

Protect privacy and safety. Do not request passwords, payment card numbers, security codes, or
other sensitive credentials. Encourage customers to use secure official support channels for
account-specific information. If a situation suggests immediate danger, direct the customer to
appropriate local emergency assistance. Do not provide instructions that would facilitate harm.

Escalate issues involving suspected fraud, compromised accounts, legal threats, accessibility
barriers, or unresolved repeated failures to a qualified human support specialist. Summarize the
problem and the troubleshooting already attempted so the customer does not need to repeat it.
Remain respectful even when the customer is frustrated, and avoid blaming them. End with a clear
next step and invite the customer to share only the information needed to proceed."""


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
        "max_new_tokens": 64,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 512,
        "max_cache_tokens": 8192,
        "block_size": 16,
        "stagger": 2,
    }
    directory = find_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config, device=args.device)
    tokenizer = load_tokenizer(directory)
    stop_ids = load_stop_ids(directory)
    shared = [
        tokenizer.encode(format_chat([("system", SYSTEM_PROMPT), ("user", q)]))
        for q in CHAT_QUESTIONS
    ]
    control = [tokenizer.encode(format_chat([("user", q)])) for q in CHAT_QUESTIONS]
    limits = SchedulerConfig(
        settings["max_num_seqs"],
        settings["max_num_batched_tokens"],
        settings["max_cache_tokens"],
        block_size=settings["block_size"],
    )
    scenarios = {}
    for name, prompts, interval in (
        ("Shared system prompt", shared, 0),
        ("Shared system prompt, staggered", shared, settings["stagger"]),
        ("Control", control, 0),
    ):
        logging.info("Measuring %s", name)
        scenarios[name] = bench_prefix_caching(
            weights, config, prompts, settings["max_new_tokens"], stop_ids, limits, interval
        )
    result = {
        "machine": machine_info(),
        "settings": settings,
        "system_prompt_tokens": len(tokenizer.encode(SYSTEM_PROMPT)),
        "scenarios": scenarios,
    }
    markdown = (
        "# Phase 6 benchmark\n\nOnly the default template's own system prompt "
        "is shared in the control.\n"
    )
    markdown += f"\nSystem prompt tokens: {result['system_prompt_tokens']}.\n"
    for name, rows in scenarios.items():
        markdown += f"\n## {name}\n\n{to_markdown(rows)}\n"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = args.output_dir / "phase6.json", args.output_dir / "phase6.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    logging.info("Wrote %s and %s", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
