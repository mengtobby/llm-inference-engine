"""Pure bookkeeping for continuous and static request batches."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class SchedulerConfig:
    """Limits on concurrent requests, work per step, and reserved cache."""

    max_num_seqs: int = 16
    max_num_batched_tokens: int = 512
    max_cache_tokens: int = 16384
    policy: str = "continuous"

    def __post_init__(self) -> None:
        for name in ("max_num_seqs", "max_num_batched_tokens", "max_cache_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("max_num_batched_tokens must be at least max_num_seqs")
        if self.policy not in ("continuous", "static"):
            raise ValueError("policy must be continuous or static")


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
    computed: int = 0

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
        self._reserved_tokens = 0

    def add(self, request_id: str, prompt_len: int, max_new_tokens: int) -> None:
        """Queue a request at the back of the waiting line; reject one that could never fit."""
        if not isinstance(request_id, str):
            raise ValueError("request_id must be a string")
        if request_id in self._requests:
            raise ValueError("duplicate request_id")
        if type(prompt_len) is not int or prompt_len < 1:
            raise ValueError("prompt_len must be a positive integer")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        request = _Request(prompt_len, max_new_tokens, prompt_len)
        if request.reserved > self.config.max_cache_tokens:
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

    def schedule(self) -> tuple[ScheduledChunk, ...]:
        """Choose this step's work: running requests first, then FCFS admission within limits.

        Marks the chosen tokens as computed, so the caller must run every returned chunk.
        """
        budget = self.config.max_num_batched_tokens
        chunks: list[ScheduledChunk] = []
        for request_id in self._running:
            chunk = self._chunk(request_id, budget)
            if chunk is not None:
                chunks.append(chunk)
                budget -= chunk.num_tokens
        admit = self.config.policy == "continuous" or not self._running
        while admit and self._waiting and len(self._running) < self.config.max_num_seqs:
            if self.config.policy == "continuous" and budget == 0:
                break
            request_id = self._waiting[0]
            request = self._requests[request_id]
            if self._reserved_tokens + request.reserved > self.config.max_cache_tokens:
                break
            self._waiting.popleft()
            self._running[request_id] = None
            self._reserved_tokens += request.reserved
            chunk = self._chunk(request_id, budget)
            if chunk is not None:
                chunks.append(chunk)
                budget -= chunk.num_tokens
        return tuple(chunks)

    def append_token(self, request_id: str) -> None:
        """Record a sampled token: it becomes the request's one input token next step."""
        if request_id not in self._running:
            raise ValueError("request is not running")
        request = self._requests[request_id]
        if request.computed != request.known:
            raise ValueError("request has uncomputed tokens")
        if request.known >= request.reserved:
            raise ValueError("request would exceed its reservation")
        request.known += 1

    def finish(self, request_id: str) -> None:
        """Remove a finished or aborted request and release its reservation."""
        request = self._requests.pop(request_id)
        if request_id in self._running:
            del self._running[request_id]
            self._reserved_tokens -= request.reserved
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
        return self._reserved_tokens

    def has_work(self) -> bool:
        """Whether any request is waiting or running."""
        return bool(self._requests)

    def is_running(self, request_id: str) -> bool:
        """Whether the request has been admitted and not finished."""
        return request_id in self._running

    def running_ids(self) -> tuple[str, ...]:
        """Running request ids in admission order."""
        return tuple(self._running)
