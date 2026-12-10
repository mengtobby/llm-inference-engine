"""OpenAI-style completions over a single asynchronous engine loop."""

import argparse
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from uuid import uuid4

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, StrictBool, StrictInt, StrictStr

from minivllm.config import load_config
from minivllm.engine import LLMEngine, RequestOutput
from minivllm.generate import find_model_dir, new_text
from minivllm.hub import load_stop_ids
from minivllm.paged_model import ATTENTION_BACKENDS
from minivllm.sampling import SamplingParams
from minivllm.scheduler import SchedulerConfig
from minivllm.tokenizer import Tokenizer, load_tokenizer
from minivllm.weights import load_weights


@dataclass(frozen=True)
class _PendingRequest:
    """A request accepted by the web layer, waiting to be added between engine steps."""

    request_id: str
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    params: SamplingParams
    seed: int | None
    ignore_eos: bool


class AsyncEngine:
    """Serialize engine mutations around a single worker-thread step.

    The event loop never touches the engine while a step runs: new requests and aborts are queued
    and applied by the loop task between steps, and each request's outputs go to its own queue.
    """

    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.stats = engine.stats()
        self._pending: list[_PendingRequest] = []
        self._aborts: list[str] = []
        self._queues: dict[str, asyncio.Queue] = {}
        self._event = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        """Start the background step loop (idempotent)."""
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Cancel the loop, then fail and abort every request still in flight."""
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        for request_id, queue in list(self._queues.items()):
            self.engine.abort_request(request_id)
            queue.put_nowait(RuntimeError("engine stopped"))
        self._queues.clear()
        self._pending.clear()
        self._aborts.clear()

    def validate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        params: SamplingParams,
        seed: int | None = None,
    ) -> None:
        """Check a request without touching engine state (safe while a step runs)."""
        self.engine.validate(prompt_ids, max_new_tokens, params, seed)

    async def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        params: SamplingParams,
        seed: int | None = None,
        ignore_eos: bool = False,
    ) -> AsyncIterator[RequestOutput]:
        """Queue a request and yield its outputs; leaving early (disconnect) aborts it."""
        self.validate(prompt_ids, max_new_tokens, params, seed)
        request_id = uuid4().hex
        queue: asyncio.Queue = asyncio.Queue()
        self._queues[request_id] = queue
        self._pending.append(
            _PendingRequest(request_id, tuple(prompt_ids), max_new_tokens, params, seed, ignore_eos)
        )
        self._event.set()
        finished = False
        try:
            while True:
                output = await queue.get()
                if isinstance(output, Exception):
                    raise output
                finished = output.finished
                yield output
                if finished:
                    break
        finally:
            self._queues.pop(request_id, None)
            if not finished:
                self._aborts.append(request_id)
                self._event.set()

    def _apply_pending(self) -> None:
        """Hand queued requests and aborts to the engine (only ever called between steps)."""
        for pending in self._pending:
            queue = self._queues.get(pending.request_id)
            if queue is None:  # the client left before its request reached the engine
                continue
            try:
                self.engine.add_request(
                    pending.prompt_ids,
                    pending.max_new_tokens,
                    pending.params,
                    pending.seed,
                    pending.request_id,
                    pending.ignore_eos,
                )
            except Exception as exc:
                queue.put_nowait(RuntimeError(str(exc)))
        self._pending.clear()
        for request_id in self._aborts:
            self.engine.abort_request(request_id)
        self._aborts.clear()

    async def _loop(self) -> None:
        """Apply pending work, run one step in a worker thread, route outputs; sleep when idle."""
        while True:
            self._event.clear()
            self._apply_pending()
            self.stats = self.engine.stats()
            if not self.engine.has_unfinished():
                await self._event.wait()
                continue
            try:
                # Shield the worker so cancellation never races engine cleanup.
                step = asyncio.create_task(asyncio.to_thread(self.engine.step))
                try:
                    outputs = await asyncio.shield(step)
                except asyncio.CancelledError:
                    await step
                    raise
                for output in outputs:
                    queue = self._queues.get(output.request_id)
                    if queue is not None:
                        queue.put_nowait(output)
            except Exception as exc:
                logging.exception("engine step failed")
                for request_id, queue in list(self._queues.items()):
                    self.engine.abort_request(request_id)
                    queue.put_nowait(RuntimeError(str(exc)))
                self._pending.clear()


class CompletionRequest(BaseModel):
    """The OpenAI /v1/completions fields we support, plus vLLM's top_k, seed and ignore_eos.

    `stream_options` is accepted for client compatibility; usage is always in the final chunk.
    """

    prompt: StrictStr | list[StrictInt]
    max_tokens: StrictInt = 16
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: StrictInt = 0
    seed: StrictInt | None = None
    stream: StrictBool = False
    ignore_eos: StrictBool = False
    stream_options: dict | None = None


DISCONNECT_POLL_S = 0.1


def _error(message: str, kind: str) -> dict:
    """OpenAI-style error body."""
    return {"error": {"message": message, "type": kind}}


async def collect_until_disconnect(
    chunks: AsyncIterator[dict], is_disconnected: Callable[[], Awaitable[bool]]
) -> list[dict] | None:
    """Gather every chunk, or return None once the client has gone.

    A normal (non-streaming) endpoint is not cancelled when its client disconnects, so poll for it.
    Cancelling the consumer runs AsyncEngine.generate's cleanup, which aborts the request and
    frees its cache reservation.
    """
    collected: list[dict] = []

    async def consume() -> None:
        async for chunk in chunks:
            collected.append(chunk)

    consumer = asyncio.create_task(consume())
    while True:
        done, _ = await asyncio.wait({consumer}, timeout=DISCONNECT_POLL_S)
        if done:
            consumer.result()  # re-raise an engine failure
            return collected
        if await is_disconnected():
            consumer.cancel()
            with suppress(asyncio.CancelledError):
                await consumer
            return None


def _usage(output: RequestOutput) -> dict:
    """OpenAI-style token counts."""
    return {
        "prompt_tokens": output.num_prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": output.num_cached_tokens},
        "completion_tokens": output.num_output_tokens,
        "total_tokens": output.num_prompt_tokens + output.num_output_tokens,
    }


def create_app(
    engine: LLMEngine, tokenizer: Tokenizer | None = None, model_name: str = "minivllm"
) -> FastAPI:
    """Create a completions API with lifecycle-managed engine execution."""
    bridge = AsyncEngine(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await bridge.start()
        yield
        await bridge.stop()

    app = FastAPI(lifespan=lifespan)
    app.state.async_engine = bridge

    @app.get("/health")
    async def health():
        stats = bridge.stats
        return {"status": "ok", "running": stats.num_running, "waiting": stats.num_waiting}

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        try:
            if isinstance(body.prompt, str):
                if tokenizer is None:
                    raise ValueError("text prompts require a tokenizer")
                prompt = tokenizer.encode(body.prompt)
            else:
                prompt = body.prompt
            params = SamplingParams(body.temperature, body.top_k, body.top_p)
            bridge.validate(prompt, body.max_tokens, params, body.seed)
        except ValueError as exc:
            return JSONResponse(status_code=400, content=_error(str(exc), "invalid_request_error"))
        metadata = {
            "id": "cmpl-" + uuid4().hex,
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_name,
        }

        async def events():
            ids: list[int] = []
            printed = ""
            async for output in bridge.generate(
                prompt, body.max_tokens, params, body.seed, body.ignore_eos
            ):
                ids.extend(output.new_token_ids)
                # Like OpenAI/vLLM, the stop token (e.g. <|im_end|>) stays in token_ids but its
                # text is never shown.
                shown = ids[:-1] if output.finish_reason == "stop" else ids
                text = ""
                if tokenizer is not None:
                    text = (
                        tokenizer.decode(shown)[len(printed) :]
                        if output.finished
                        else new_text(tokenizer, shown, printed)
                    )
                    printed += text
                choice = {
                    "index": 0,
                    "text": text,
                    "token_ids": list(output.new_token_ids),
                    "finish_reason": output.finish_reason,
                }
                chunk = {**metadata, "choices": [choice]}
                if output.finished:
                    chunk["usage"] = _usage(output)
                yield chunk

        if body.stream:

            async def sse():
                try:
                    async for chunk in events():
                        yield "data: " + json.dumps(chunk) + "\n\n"
                except RuntimeError as exc:
                    # Headers (200) are already sent, so report the failure as a final event.
                    yield "data: " + json.dumps(_error(str(exc), "server_error")) + "\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")
        try:
            chunks = await collect_until_disconnect(events(), request.is_disconnected)
        except RuntimeError as exc:
            return JSONResponse(status_code=500, content=_error(str(exc), "server_error"))
        if chunks is None:  # client gone; nobody reads this response
            return JSONResponse(status_code=499, content=_error("client disconnected", "aborted"))
        ids = []
        text = ""
        for chunk in chunks:
            choice = chunk["choices"][0]
            ids.extend(choice["token_ids"])
            text += choice["text"]
        return {
            **metadata,
            "choices": [
                {
                    "index": 0,
                    "text": text,
                    "token_ids": ids,
                    "finish_reason": choice["finish_reason"],
                }
            ],
            "usage": chunk["usage"],
        }

    return app


def main(argv: list[str] | None = None) -> int:
    """Load a model and serve completions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-cache-tokens", type=int, default=16384)
    parser.add_argument("--policy", default="continuous")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--allocation", default="on_demand")
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--attention", default="batched", choices=ATTENTION_BACKENDS)
    args = parser.parse_args(argv)
    try:
        limits = SchedulerConfig(
            args.max_num_seqs,
            args.max_num_batched_tokens,
            args.max_cache_tokens,
            args.policy,
            block_size=args.block_size,
            allocation=args.allocation,
            enable_prefix_caching=args.enable_prefix_caching,
        )
        if not 1 <= args.port <= 65535 or (args.threads is not None and args.threads < 1):
            raise ValueError("port must be 1..65535 and threads must be positive")
        torch.device(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    directory = find_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config, device=args.device)
    engine = LLMEngine(weights, config, limits, load_stop_ids(directory), args.attention)
    uvicorn.run(create_app(engine, load_tokenizer(directory)), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
