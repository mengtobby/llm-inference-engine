"""Pure bookkeeping for continuous and static request batches."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from minivllm.block_manager import BlockAllocator, blocks_needed
from minivllm.prefix_cache import GENESIS, PrefixCachingAllocator, block_hashes


@dataclass(frozen=True)
class SchedulerConfig:
    """Limits on concurrent requests, work per step, and reserved cache."""

    max_num_seqs: int = 16
    max_num_batched_tokens: int = 512
    max_cache_tokens: int = 16384
    policy: str = "continuous"
    block_size: int = 16
    allocation: str = "on_demand"
    enable_prefix_caching: bool = False

    def __post_init__(self) -> None:
        for name in ("max_num_seqs", "max_num_batched_tokens", "max_cache_tokens", "block_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("max_num_batched_tokens must be at least max_num_seqs")
        if self.policy not in ("continuous", "static"):
            raise ValueError("policy must be continuous or static")

        if self.allocation not in ("on_demand", "reserve"):
            raise ValueError("allocation must be on_demand or reserve")
        if type(self.enable_prefix_caching) is not bool:
            raise ValueError("enable_prefix_caching must be a bool")
        if self.enable_prefix_caching and self.allocation != "on_demand":
            raise ValueError("prefix caching requires on_demand allocation")
        if self.max_cache_tokens % self.block_size:
            raise ValueError("max_cache_tokens must be a multiple of block_size")

    @property
    def num_blocks(self) -> int:
        return self.max_cache_tokens // self.block_size


@dataclass(frozen=True)
class ScheduledChunk:
    """A contiguous range of known tokens to compute for one request."""

    request_id: str
    start: int
    num_tokens: int
    samples: bool


@dataclass
class _Request:
    """Mutable progress of one request (D-022): `known` grows by one per sampled token."""

    prompt_len: int
    max_new_tokens: int
    known: int
    tokens: list[int] = field(default_factory=list)
    registered: int = 0
    last_digest: bytes = GENESIS
    first_hit: int | None = None
    computed: int = 0
    block_table: tuple[int, ...] = ()

    @property
    def reserved(self) -> int:
        """Worst-case cache slots, held from admission to finish (same as cache_slots_needed)."""
        return self.prompt_len + self.max_new_tokens - 1


class Scheduler:
    """Serve running requests first and admit waiting requests in FIFO order."""

    def __init__(self, config: SchedulerConfig):
        self.config = config
        self._requests: dict[str, _Request] = {}
        self._waiting: deque[str] = deque()
        self._running: dict[str, None] = {}
        self._allocator = (
            PrefixCachingAllocator(config.num_blocks)
            if config.enable_prefix_caching
            else BlockAllocator(config.num_blocks)
        )
        self.prefix_hit_tokens = 0
        self.prefix_query_tokens = 0
        self.num_preemptions = 0
        self.recomputed_tokens = 0

    def add(
        self,
        request_id: str,
        prompt_len: int,
        max_new_tokens: int,
        prompt_ids: Sequence[int] | None = None,
    ) -> None:
        """Queue a request at the back of the waiting line; reject one that could never fit."""
        if not isinstance(request_id, str):
            raise ValueError("request_id must be a string")
        if request_id in self._requests:
            raise ValueError("duplicate request_id")
        if type(prompt_len) is not int or prompt_len < 1:
            raise ValueError("prompt_len must be a positive integer")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if self.config.enable_prefix_caching and (
            not isinstance(prompt_ids, Sequence)
            or len(prompt_ids) != prompt_len
            or any(type(t) is not int or not 0 <= t < 2**63 for t in prompt_ids)
        ):
            raise ValueError("prompt_ids must contain prompt_len non-negative integer token ids")
        request = _Request(prompt_len, max_new_tokens, prompt_len, list(prompt_ids or ()))
        if blocks_needed(request.reserved, self.config.block_size) > self.config.num_blocks:
            raise ValueError("request exceeds max_cache_tokens")
        self._requests[request_id] = request
        self._waiting.append(request_id)

    def _chunk(self, request_id: str, budget: int) -> ScheduledChunk | None:
        """Give a request up to `budget` of its not-yet-computed tokens (chunked prefill)."""
        request = self._requests[request_id]
        count = min(request.known - request.computed, budget)
        if count == 0:
            return None
        start = request.computed
        request.computed += count
        return ScheduledChunk(request_id, start, count, request.computed == request.known)

    def _grow(self, request: _Request, count: int) -> bool:
        needed = blocks_needed(request.computed + count, self.config.block_size)
        blocks = self._allocator.allocate(needed - len(request.block_table))
        if blocks is None:
            return False
        request.block_table += blocks
        return True

    def _register(self, request: _Request) -> None:
        if not self.config.enable_prefix_caching:
            return
        assert isinstance(self._allocator, PrefixCachingAllocator)
        size = self.config.block_size
        while request.registered < request.computed // size:
            i = request.registered
            digest = block_hashes(
                request.tokens[i * size : (i + 1) * size], size, request.last_digest
            )[0]
            self._allocator.register(request.block_table[i], digest)
            request.registered += 1
            request.last_digest = digest

    def _admit_cached(self, request: _Request, budget: int) -> bool:
        assert isinstance(self._allocator, PrefixCachingAllocator)
        size = self.config.block_size
        # Leave the last known token to compute logits; written blocks are private.
        n = (request.known - 1) // size
        digests = block_hashes(request.tokens[: n * size], size)
        hits = self._allocator.lookup(digests)
        hit_tokens = len(hits) * size
        count = min(request.known - hit_tokens, budget)
        new = blocks_needed(hit_tokens + count, size) - len(hits)
        if new + self._allocator.revive_cost(hits) > self._allocator.num_free:
            return False
        self._allocator.acquire(hits)
        blocks = self._allocator.allocate(new)
        assert blocks is not None
        request.block_table = hits + blocks
        request.computed = hit_tokens
        request.registered = len(hits)
        request.last_digest = digests[len(hits) - 1] if hits else GENESIS
        self.prefix_hit_tokens += hit_tokens
        self.prefix_query_tokens += request.known
        if request.first_hit is None:
            request.first_hit = hit_tokens
        return True

    def _preempt(self, request_id: str) -> None:
        """Evict the youngest request, preserving its tokens for recomputation."""
        request = self._requests[request_id]
        self._register(request)
        self._allocator.free(request.block_table)
        request.registered = 0
        request.last_digest = GENESIS
        self.recomputed_tokens += request.computed
        request.computed = 0
        request.block_table = ()
        del self._running[request_id]
        self._waiting.appendleft(request_id)
        self.num_preemptions += 1

    def schedule(self) -> tuple[ScheduledChunk, ...]:
        """Serve oldest first; evict younger work so the oldest can always finish."""
        # Computed advances before the forward pass writes K/V; wait until the next step.
        for request_id in self._running:
            self._register(self._requests[request_id])
        budget = self.config.max_num_batched_tokens
        chunks: list[ScheduledChunk] = []
        preempted = False
        index = 0
        while index < len(self._running):
            request_id = tuple(self._running)[index]
            request = self._requests[request_id]
            count = min(request.known - request.computed, budget)
            if count:
                while not self._grow(request, count):
                    victim = next(reversed(self._running))
                    self._preempt(victim)
                    preempted = True
                    if victim == request_id:
                        break
                if request_id not in self._running:
                    break
                chunk = self._chunk(request_id, budget)
                assert chunk is not None
                chunks.append(chunk)
                budget -= chunk.num_tokens
            index += 1
        admit = not preempted and (self.config.policy == "continuous" or not self._running)
        while admit and self._waiting and len(self._running) < self.config.max_num_seqs:
            if self.config.policy == "continuous" and budget == 0:
                break
            request_id = self._waiting[0]
            request = self._requests[request_id]
            reservation = blocks_needed(request.reserved, self.config.block_size)
            if self.config.allocation == "reserve" and (
                self.reserved_tokens // self.config.block_size + reservation
                > self.config.num_blocks
            ):
                break
            count = min(request.known - request.computed, budget)
            if self.config.enable_prefix_caching:
                if not self._admit_cached(request, budget):
                    break
            elif not self._grow(request, count):
                break
            self._waiting.popleft()
            self._running[request_id] = None
            chunk = self._chunk(request_id, budget)
            if chunk is not None:
                chunks.append(chunk)
                budget -= chunk.num_tokens
        return tuple(chunks)

    def append_token(self, request_id: str, token_id: int | None = None) -> None:
        """Record a sampled token: it becomes the request's one input token next step."""
        if request_id not in self._running:
            raise ValueError("request is not running")
        request = self._requests[request_id]
        if request.computed != request.known:
            raise ValueError("request has uncomputed tokens")
        if request.known >= request.reserved:
            raise ValueError("request would exceed its reservation")
        if self.config.enable_prefix_caching and (
            type(token_id) is not int or not 0 <= token_id < 2**63
        ):
            raise ValueError("token_id must be a non-negative integer")
        if token_id is not None:
            request.tokens.append(token_id)
        request.known += 1

    def finish(self, request_id: str) -> None:
        """Remove a finished or aborted request and release its reservation."""
        request = self._requests.pop(request_id)
        if request_id in self._running:
            del self._running[request_id]
            self._register(request)
            self._allocator.free(request.block_table)
        else:
            self._waiting.remove(request_id)

    @property
    def num_waiting(self) -> int:
        return len(self._waiting)

    @property
    def num_running(self) -> int:
        return len(self._running)

    @property
    def reserved_tokens(self) -> int:
        if self.config.allocation == "on_demand":
            return self.allocated_tokens
        return (
            sum(
                blocks_needed(self._requests[key].reserved, self.config.block_size)
                for key in self._running
            )
            * self.config.block_size
        )

    @property
    def allocated_tokens(self) -> int:
        return self._allocator.num_used * self.config.block_size

    @property
    def used_tokens(self) -> int:
        return sum(self._requests[key].computed for key in self._running)

    @property
    def num_free_blocks(self) -> int:
        return self._allocator.num_free

    def block_table(self, request_id: str) -> tuple[int, ...]:
        """Return a request's physical blocks, or an empty table while waiting."""
        if request_id not in self._requests:
            raise ValueError("unknown request_id")
        return self._requests[request_id].block_table

    def cached_tokens(self, request_id: str) -> int:
        """Return the stable first-admission hit count."""
        if request_id not in self._requests:
            raise ValueError("unknown request_id")
        return self._requests[request_id].first_hit or 0

    def has_work(self) -> bool:
        """Whether any request is waiting or running."""
        return bool(self._requests)

    def is_running(self, request_id: str) -> bool:
        """Whether the request has been admitted and not finished."""
        return request_id in self._running

    def running_ids(self) -> tuple[str, ...]:
        """Running request ids in admission order."""
        return tuple(self._running)
