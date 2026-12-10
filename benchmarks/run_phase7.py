"""Compare Hugging Face and minivllm on the same chat workload."""

import argparse
import json
import logging
from functools import partial
from pathlib import Path

import torch
from hf_baseline import load_hf_model, run_hf_sequential, run_hf_static_batch
from run_phase4 import CHAT_QUESTIONS

from minivllm.benchmark import machine_info, to_markdown
from minivllm.compare_bench import (
    HF_REFERENCE,
    SystemRun,
    agreement,
    run_minivllm_engine,
    run_minivllm_sequential,
    summarize,
)
from minivllm.config import load_config
from minivllm.generate import find_model_dir
from minivllm.hub import load_stop_ids
from minivllm.scheduler import SchedulerConfig
from minivllm.tokenizer import format_chat, load_tokenizer
from minivllm.weights import load_weights


def _details(runs: list[SystemRun]) -> dict[str, dict[str, object]]:
    """Agreement of every system's first pass with HF one at a time, per question."""
    first = {}
    for run in runs:
        first.setdefault(run.name, run)
    reference = first.pop(HF_REFERENCE)
    details = {}
    for name, run in first.items():
        result = agreement(reference.outputs, run.outputs)
        result["questions"] = [
            {"question": question, "first_divergence": index}
            for question, index in zip(CHAT_QUESTIONS, result["first_divergence"], strict=True)
        ]
        details[name] = result
    return details


def _markdown(rows: list[dict[str, object]], details: dict[str, dict[str, object]]) -> str:
    text = f"# Phase 7 benchmark\n\n{to_markdown(rows)}\n\n## Agreement\n"
    for name, result in details.items():
        text += f"\n### {name}\n\n"
        divergent = [item for item in result["questions"] if item["first_divergence"] is not None]
        if not divergent:
            text += "All answers match.\n"
        for item in divergent:
            text += f"- {item['question']} (divergence index: {item['first_divergence']})\n"
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1 or args.passes < 1:
        parser.error("threads and passes must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(args.threads)
    settings = dict(
        threads=args.threads,
        device=args.device,
        max_new_tokens=256,
        max_num_seqs=16,
        max_num_batched_tokens=512,
        max_cache_tokens=8192,
        block_size=16,
        attention="batched",
        passes=args.passes,
    )
    logging.info("Loading model and tokenizer")
    directory = find_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config, device=args.device)
    model = load_hf_model(directory, args.device)
    tokenizer = load_tokenizer(directory)
    prompts = [tokenizer.encode(format_chat([("user", q)])) for q in CHAT_QUESTIONS]
    stops = load_stop_ids(directory)
    pad = model.generation_config.pad_token_id
    if pad is None:
        if not stops:
            raise ValueError("model must have a pad token or at least one stop token")
        pad = min(stops)
    limits = SchedulerConfig(
        settings["max_num_seqs"],
        settings["max_num_batched_tokens"],
        settings["max_cache_tokens"],
        block_size=settings["block_size"],
    )
    systems = [
        partial(run_hf_sequential, model, stop_ids=stops, pad_id=pad),
        partial(run_minivllm_sequential, weights, config, stop_ids=stops),
        partial(run_hf_static_batch, model, stop_ids=stops, pad_id=pad),
        partial(
            run_minivllm_engine,
            weights,
            config,
            stop_ids=stops,
            scheduler_config=limits,
            attention=settings["attention"],
        ),
    ]
    for system in systems:
        logging.info("Warming up %s", system.func.__name__)
        system(prompts=prompts[:2], max_new_tokens=4)
    runs = []
    for p in range(settings["passes"]):
        for system in systems if p % 2 == 0 else reversed(systems):
            logging.info("Pass %d: %s", p + 1, system.func.__name__)
            runs.append(system(prompts=prompts, max_new_tokens=settings["max_new_tokens"]))
    rows = summarize(runs, reference=HF_REFERENCE)
    details = _details(runs)
    result = {"machine": machine_info(), "settings": settings, "rows": rows, "agreement": details}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "phase7.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.output_dir / "phase7.md").write_text(_markdown(rows, details), encoding="utf-8")
    logging.info("Wrote Phase 7 results to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
