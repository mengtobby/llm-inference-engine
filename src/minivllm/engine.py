"""Synchronous continuous batching and request-local sampling."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from uuid import uuid4

import torch

from minivllm.block_manager import blocks_needed
from minivllm.config import ModelConfig
from minivllm.generation import cache_slots_needed, validate_request
from minivllm.paged_cache import allocate_paged_cache
from minivllm.paged_model import ATTENTION_BACKENDS, PagedChunk, check_triton_shapes, forward_paged
from minivllm.sampling import GREEDY, SamplingParams, make_generator, sample_next
from minivllm.scheduler import ScheduledChunk, Scheduler, SchedulerConfig
from minivllm.weights import ModelWeights

# torch.Generator.manual_seed accepts exactly this range.
SEED_MIN, SEED_MAX = -(2**63), 2**64 - 1


@dataclass(frozen=True)
class RequestOutput:
    """New tokens and the request's cumulative progress."""

    request_id: str
    new_token_ids: tuple[int, ...]
    finished: bool
    finish_reason: str | None
    num_prompt_tokens: int
    num_output_tokens: int
    num_cached_tokens: int = 0


@dataclass(frozen=True)
class EngineStats:
    """Current cache occupancy and completed batch count."""

    num_running: int
    num_waiting: int
    reserved_cache_tokens: int
    used_cache_tokens: int
    reserved_cache_bytes: int
    steps: int
    allocated_cache_tokens: int
    num_preemptions: int
    recomputed_tokens: int
    prefix_hit_tokens: int = 0
    prefix_query_tokens: int = 0
    computed_tokens: int = 0


@dataclass
class _Request:
    prompt: tuple[int, ...]
    max_new_tokens: int
    params: SamplingParams
    generator: torch.Generator
    ignore_eos: bool
    generated: list[int] = field(default_factory=list)


class LLMEngine:
    """Run batches on a shared paged pool; preempted requests recompute their history.

    Request bookkeeping is mutable under D-022.

    Batched attention is the fastest correct CPU default; Triton targets GPUs and uses a slow
    interpreter on CPU.

    This engine is not thread-safe.
    """

    def __init__(
        self,
        weights: ModelWeights,
        config: ModelConfig,
        scheduler_config: SchedulerConfig = SchedulerConfig(),  # noqa: B008
        stop_ids: Collection[int] = (),
        attention: str = "batched",
    ):
        if attention not in ATTENTION_BACKENDS:
            raise ValueError(f"unknown attention backend: {attention}")
        if attention == "triton":
            check_triton_shapes(scheduler_config.block_size, config.head_dim)
        self.attention = attention
        self.weights = weights
        self.config = config
        self.cache = allocate_paged_cache(
            config,
            scheduler_config.num_blocks,
            scheduler_config.block_size,
            weights.embed.dtype,
            weights.embed.device,
        )
        self.scheduler_config = scheduler_config
        self.stop_ids = frozenset(stop_ids)
        self._scheduler = Scheduler(scheduler_config)
        self._requests: dict[str, _Request] = {}
        self._steps = 0
        self._computed_tokens = 0

    def validate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        params: SamplingParams = GREEDY,
        seed: int | None = None,
    ) -> None:
        """Validate a request without changing engine state."""
        validate_request(self.config, prompt_ids, max_new_tokens)
        if seed is not None and (type(seed) is not int or not SEED_MIN <= seed <= SEED_MAX):
            raise ValueError(f"seed must be an integer in [{SEED_MIN}, {SEED_MAX}]")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if not isinstance(params, SamplingParams):
            raise ValueError("params must be SamplingParams")
        if (
            blocks_needed(
                cache_slots_needed(len(prompt_ids), max_new_tokens),
                self.scheduler_config.block_size,
            )
            > self.scheduler_config.num_blocks
        ):
            raise ValueError("request exceeds max_cache_tokens")

    def add_request(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        params: SamplingParams = GREEDY,
        seed: int | None = None,
        request_id: str | None = None,
        ignore_eos: bool = False,
    ) -> str:
        """Queue a validated request and return its identifier."""
        self.validate(prompt_ids, max_new_tokens, params, seed)
        request_id = uuid4().hex if request_id is None else request_id
        if not isinstance(request_id, str):
            raise ValueError("request_id must be a string")
        if request_id in self._requests:
            raise ValueError("duplicate request_id")
        generator = make_generator(seed, self.weights.embed.device)
        request = _Request(tuple(prompt_ids), max_new_tokens, params, generator, ignore_eos)
        self._scheduler.add(request_id, len(prompt_ids), max_new_tokens, prompt_ids)
        self._requests[request_id] = request
        return request_id

    def _output(
        self, request_id: str, tokens: tuple[int, ...], reason: str | None
    ) -> RequestOutput:
        request = self._requests[request_id]
        return RequestOutput(
            request_id,
            tokens,
            reason is not None,
            reason,
            len(request.prompt),
            len(request.generated),
            self._scheduler.cached_tokens(request_id),
        )

    def abort_request(self, request_id: str) -> RequestOutput | None:
        """Remove a waiting or running request, if present."""
        if request_id not in self._requests:
            return None
        output = self._output(request_id, (), "abort")
        self._scheduler.finish(request_id)
        del self._requests[request_id]
        return output

    def _chunk(self, chunk: ScheduledChunk) -> PagedChunk:
        request = self._requests[chunk.request_id]
        tokens = request.prompt + tuple(request.generated)
        return PagedChunk(
            tokens[chunk.start : chunk.start + chunk.num_tokens],
            chunk.start,
            self._scheduler.block_table(chunk.request_id),
            chunk.samples,
        )

    def _sample(self, request_id: str, logits: torch.Tensor) -> RequestOutput:
        request = self._requests[request_id]
        token = sample_next(logits, request.params, request.generator)
        request.generated.append(token)
        reason = None
        if token in self.stop_ids and not request.ignore_eos:
            reason = "stop"
        elif len(request.generated) == request.max_new_tokens:
            reason = "length"
        output = self._output(request_id, (token,), reason)
        if reason is None:
            self._scheduler.append_token(request_id, token)
        else:
            self._scheduler.finish(request_id)
            del self._requests[request_id]
        return output

    def step(self) -> list[RequestOutput]:
        """Run one scheduled batch and emit any sampled tokens."""
        chunks = self._scheduler.schedule()
        if not chunks:
            return []
        logits = forward_paged(
            self.weights, self.config, self.cache, [self._chunk(c) for c in chunks], self.attention
        )
        self._computed_tokens += sum(chunk.num_tokens for chunk in chunks)
        outputs = []
        row = 0
        for chunk in chunks:
            if chunk.samples:
                outputs.append(self._sample(chunk.request_id, logits[row]))
                row += 1
        self._steps += 1
        return outputs

    def has_unfinished(self) -> bool:
        """Return whether requests remain queued or running."""
        return self._scheduler.has_work()

    def stats(self) -> EngineStats:
        """Report slots held and used in the shared pool and cumulative preemption work."""
        reserved = self._scheduler.reserved_tokens
        used = self._scheduler.used_tokens
        return EngineStats(
            self._scheduler.num_running,
            self._scheduler.num_waiting,
            reserved,
            used,
            reserved * self.cache.bytes_per_token(),
            self._steps,
            self._scheduler.allocated_tokens,
            self._scheduler.num_preemptions,
            self._scheduler.recomputed_tokens,
            self._scheduler.prefix_hit_tokens,
            self._scheduler.prefix_query_tokens,
            self._computed_tokens,
        )


def drain(engine: LLMEngine) -> dict[str, tuple[int, ...]]:
    """Collect all tokens emitted while finishing the current workload."""
    collected: dict[str, list[int]] = {}
    while engine.has_unfinished():
        for output in engine.step():
            collected.setdefault(output.request_id, []).extend(output.new_token_ids)
    return {key: tuple(tokens) for key, tokens in collected.items()}
