"""Generate streaming HTTP load and summarize observed latencies."""

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import httpx

# Qwen2.5's ordinary vocabulary is ids 0..151642; higher ids are special or untrained padding
# tokens, so random benchmark prompts stay below this.
ORDINARY_VOCAB_SIZE = 151643


@dataclass(frozen=True)
class RequestRecord:
    """What one client observed for one request (perf_counter seconds)."""

    start_s: float
    first_token_s: float | None
    end_s: float
    chunk_times_s: tuple[float, ...]
    output_tokens: int
    prompt_tokens: int
    error: str | None


@dataclass(frozen=True)
class LoadSummary:
    """Throughput plus mean/p50/p90/p99 of each latency metric, in milliseconds."""

    num_requests: int
    num_errors: int
    duration_s: float
    output_tokens: int
    output_tokens_per_s: float
    requests_per_s: float
    ttft_ms: dict[str, float]
    tpot_ms: dict[str, float]
    itl_ms: dict[str, float]
    e2e_ms: dict[str, float]


def percentile(values: Sequence[float], q: float) -> float:
    """Interpolate between adjacent sorted observations."""
    if not values or not 0 <= q <= 1:
        raise ValueError("values must be nonempty and q must be between 0 and 1")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    low = math.floor(rank)
    high = math.ceil(rank)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))


def _metrics(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values) if values else 0.0,
        **{f"p{int(q * 100)}": percentile(values, q) if values else 0.0 for q in (0.5, 0.9, 0.99)},
    }


def summarize(records: Sequence[RequestRecord], duration_s: float) -> LoadSummary:
    """Summarize successful requests, excluding errors from metrics and throughput."""
    if duration_s < 0 or not math.isfinite(duration_s):
        raise ValueError("duration_s must be finite and nonnegative")
    good = [r for r in records if r.error is None]
    tokens = sum(r.output_tokens for r in good)
    ttft = [(r.first_token_s - r.start_s) * 1000 for r in good if r.first_token_s is not None]
    tpot = [
        (r.end_s - r.first_token_s) * 1000 / (r.output_tokens - 1)
        for r in good
        if r.first_token_s is not None and r.output_tokens > 1
    ]
    itl = [
        (b - a) * 1000
        for r in good
        for a, b in zip(r.chunk_times_s, r.chunk_times_s[1:], strict=False)
    ]
    e2e = [(r.end_s - r.start_s) * 1000 for r in good]
    return LoadSummary(
        len(records),
        len(records) - len(good),
        duration_s,
        tokens,
        tokens / duration_s if duration_s else 0.0,
        len(good) / duration_s if duration_s else 0.0,
        _metrics(ttft),
        _metrics(tpot),
        _metrics(itl),
        _metrics(e2e),
    )


def make_prompts(num: int, prompt_len: int, vocab_size: int, seed: int) -> list[list[int]]:
    """Create reproducible token prompts without touching global random state."""
    if any(type(x) is not int or x < 1 for x in (num, prompt_len, vocab_size)):
        raise ValueError("num, prompt_len and vocab_size must be positive integers")
    rng = random.Random(seed)
    return [[rng.randrange(vocab_size) for _ in range(prompt_len)] for _ in range(num)]


async def _request(
    client: httpx.AsyncClient, url: str, prompt: list[int], count: int, model: str | None = None
) -> RequestRecord:
    start = time.perf_counter()
    times: list[float] = []
    usage = None
    error = None
    try:
        body = {
            "prompt": prompt,
            "max_tokens": count,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if model is not None:
            body["model"] = model  # other servers (e.g. vLLM) may require the served model name
        async with client.stream(
            "POST", url.rstrip("/") + "/v1/completions", json=body
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    continue
                chunk = json.loads(data)
                if not isinstance(chunk, dict):
                    raise ValueError("SSE chunk must be an object")
                if chunk.get("error") is not None:
                    # A failure after the 200 header arrives as an error event, not a status code.
                    raise ValueError(f"server error event: {chunk['error']}")
                if chunk.get("usage") is not None:
                    usage = int(chunk["usage"]["completion_tokens"])
                if chunk.get("choices"):
                    choice = chunk["choices"][0]
                    if (
                        choice.get("token_ids")
                        or choice.get("text")
                        or choice.get("finish_reason") is None
                    ):
                        times.append(time.perf_counter())
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
        error = str(exc)
    end = time.perf_counter()
    return RequestRecord(
        start,
        times[0] if times else None,
        end,
        tuple(times),
        usage if usage is not None else len(times),
        len(prompt),
        error,
    )


async def run_load(
    url: str,
    num_requests: int,
    prompt_len: int,
    max_tokens: int,
    concurrency: int | None = None,
    rate: float | None = None,
    seed: int = 0,
    vocab_size: int = ORDINARY_VOCAB_SIZE,
    client: httpx.AsyncClient | None = None,
    model: str | None = None,
) -> tuple[list[RequestRecord], float]:
    """Send closed-loop or Poisson-arrival streaming requests."""
    if (concurrency is None) == (rate is None):
        raise ValueError("specify exactly one of concurrency or rate")
    if concurrency is not None and (type(concurrency) is not int or concurrency < 1):
        raise ValueError("concurrency must be a positive integer")
    if rate is not None and (not math.isfinite(rate) or rate <= 0):
        raise ValueError("rate must be positive and finite")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    prompts = make_prompts(num_requests, prompt_len, vocab_size, seed)
    if client is None:
        async with httpx.AsyncClient(timeout=None) as owned:
            return await _run(owned, url, prompts, max_tokens, concurrency, rate, seed, model)
    return await _run(client, url, prompts, max_tokens, concurrency, rate, seed, model)


async def _run(
    client: httpx.AsyncClient,
    url: str,
    prompts: list[list[int]],
    count: int,
    concurrency: int | None,
    rate: float | None,
    seed: int,
    model: str | None = None,
) -> tuple[list[RequestRecord], float]:
    """Closed loop: a semaphore keeps `concurrency` in flight. Open loop: exponential gaps."""
    start = time.perf_counter()
    semaphore = asyncio.Semaphore(concurrency or len(prompts))
    rng = random.Random(seed)

    async def send(prompt: list[int]) -> RequestRecord:
        async with semaphore:
            return await _request(client, url, prompt, count, model)

    tasks = []
    for index, prompt in enumerate(prompts):
        if rate is not None and index:
            await asyncio.sleep(rng.expovariate(rate))
        tasks.append(asyncio.create_task(send(prompt)))
    records = await asyncio.gather(*tasks)
    return list(records), time.perf_counter() - start


def summary_to_dict(summary: LoadSummary) -> dict:
    """Plain dict for JSON output."""
    return asdict(summary)


def main(argv: list[str] | None = None) -> int:
    """Run a load test against a running server and print the summary as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=64)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--concurrency", type=int)
    group.add_argument("--rate", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vocab-size", type=int, default=ORDINARY_VOCAB_SIZE)
    parser.add_argument("--model", help="model name to send (some servers require it)")
    args = parser.parse_args(argv)
    records, duration = asyncio.run(
        run_load(
            args.url,
            args.num_requests,
            args.prompt_len,
            args.max_tokens,
            args.concurrency,
            args.rate,
            args.seed,
            args.vocab_size,
            model=args.model,
        )
    )
    print(json.dumps(summary_to_dict(summarize(records, duration)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
