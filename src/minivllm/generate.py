"""Command-line streaming generation."""

import argparse
import sys
import time
from collections.abc import Sequence

from minivllm.config import load_config
from minivllm.generation import stream_generate
from minivllm.hub import load_stop_ids, resolve_model_dir
from minivllm.sampling import SamplingParams
from minivllm.tokenizer import Tokenizer, format_chat, load_tokenizer
from minivllm.weights import load_weights


def new_text(tokenizer: Tokenizer, generated_ids: Sequence[int], printed: str) -> str:
    """Return the complete decoded suffix, waiting for incomplete UTF-8."""
    decoded = tokenizer.decode(generated_ids)
    if decoded.endswith("\ufffd"):
        return ""
    if not decoded.startswith(printed):
        raise ValueError("decoded text no longer starts with the printed text")
    return decoded[len(printed) :]


def main(argv: list[str] | None = None) -> int:
    """Load a checkpoint and stream a response to the terminal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)
    params = SamplingParams(args.temperature, args.top_k, args.top_p)
    directory = resolve_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config)
    tokenizer = load_tokenizer(directory)
    stops = load_stop_ids(directory)
    prompt = args.prompt if args.raw else format_chat([("user", args.prompt)])
    prompt_ids = tokenizer.encode(prompt)
    start = time.perf_counter()
    first = 0.0
    ids: list[int] = []
    printed = ""
    for token in stream_generate(
        weights,
        config,
        prompt_ids,
        args.max_new_tokens,
        params,
        stops,
        args.seed,
        not args.no_cache,
    ):
        if not ids:
            first = time.perf_counter() - start
        ids.append(token)
        if token not in stops:
            suffix = new_text(tokenizer, ids, printed)
            print(suffix, end="", flush=True)
            printed += suffix
    elapsed = time.perf_counter() - start
    rate = (len(ids) - 1) / (elapsed - first) if len(ids) > 1 and elapsed > first else 0.0
    print(
        f"Prompt tokens: {len(prompt_ids)}; generated tokens: {len(ids)}; "
        f"time to first token: {first:.3f} s; decode tokens/s: {rate:.2f}; "
        f"Cache: {'no' if args.no_cache else 'yes'}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
