"""Command-line streaming generation: python -m minivllm.generate "your prompt"."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from minivllm.config import load_config
from minivllm.generation import stream_generate
from minivllm.hub import load_stop_ids, resolve_model_dir
from minivllm.sampling import SamplingParams
from minivllm.tokenizer import Tokenizer, format_chat, load_tokenizer
from minivllm.weights import load_weights


def new_text(tokenizer: Tokenizer, generated_ids: Sequence[int], printed: str) -> str:
    """Return the complete decoded suffix, waiting for incomplete UTF-8."""
    decoded = tokenizer.decode(generated_ids)
    if decoded.endswith("�"):
        return ""
    if not decoded.startswith(printed):
        raise ValueError("decoded text no longer starts with the printed text")
    return decoded[len(printed) :]


def find_model_dir() -> Path:
    """Use the local copy when present (no network, no progress bar); download otherwise."""
    try:
        return resolve_model_dir(local_only=True)
    except (RuntimeError, ValueError):
        return resolve_model_dir()


def _parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, SamplingParams]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--raw", action="store_true", help="send the prompt without chat format")
    parser.add_argument("--no-cache", action="store_true", help="recompute everything each step")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be >= 0")
    try:
        params = SamplingParams(args.temperature, args.top_k, args.top_p)
    except ValueError as exc:
        parser.error(str(exc))
    return args, params


def _use_utf8_stdout() -> None:
    """Model output often contains emoji or CJK; a redirected Windows stdout may not."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    """Load the checkpoint and stream a response to the terminal."""
    args, params = _parse_args(argv)
    _use_utf8_stdout()
    directory = find_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config)
    tokenizer = load_tokenizer(directory)
    stops = load_stop_ids(directory)
    prompt = args.prompt if args.raw else format_chat([("user", args.prompt)])
    prompt_ids = tokenizer.encode(prompt)
    use_cache = not args.no_cache
    start = time.perf_counter()
    first = 0.0
    ids: list[int] = []
    printed = ""
    stream = stream_generate(
        weights, config, prompt_ids, args.max_new_tokens, params, stops, args.seed, use_cache
    )
    for token in stream:
        if not ids:
            first = time.perf_counter() - start
        ids.append(token)
        if token not in stops:
            suffix = new_text(tokenizer, ids, printed)
            print(suffix, end="", flush=True)
            printed += suffix
    elapsed = time.perf_counter() - start
    # Flush anything held back (a cut-off multi-byte character at the token limit), end the line.
    tail = tokenizer.decode([t for t in ids if t not in stops])[len(printed) :]
    print(tail, flush=True)
    rate = (len(ids) - 1) / (elapsed - first) if len(ids) > 1 and elapsed > first else 0.0
    print(
        f"Prompt tokens: {len(prompt_ids)}; generated tokens: {len(ids)}; "
        f"time to first token: {first:.3f} s; decode tokens/s: {rate:.2f}; "
        f"cache: {'yes' if use_cache else 'no'}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
