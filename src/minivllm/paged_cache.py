"""Shared paged key and value buffers."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from minivllm.config import ModelConfig


@dataclass(frozen=True)
class PagedKVCache:
    """Hold shared buffers; writes mutate only these buffers in place (D-013)."""

    keys: Tensor
    values: Tensor

    @property
    def num_layers(self) -> int:
        """Return the number of model layers."""
        return self.keys.shape[0]

    @property
    def num_blocks(self) -> int:
        """Return the number of physical blocks."""
        return self.keys.shape[1]

    @property
    def block_size(self) -> int:
        """Return the number of token slots per block."""
        return self.keys.shape[2]

    def slots(self, block_table: Sequence[int], start: int, end: int) -> Tensor:
        """Translate a range of logical positions to physical slot indices."""
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("start and end must define a nonempty non-negative range")
        if end > len(block_table) * self.block_size:
            raise ValueError("block table is too short for the requested range")
        if any(type(block) is not int or not 0 <= block < self.num_blocks for block in block_table):
            raise ValueError("block table must contain valid integer block ids")
        if len(set(block_table)) != len(block_table):
            raise ValueError("block table entries must be unique")
        table = torch.tensor(block_table, dtype=torch.int64, device=self.keys.device)
        positions = torch.arange(start, end, dtype=torch.int64, device=self.keys.device)
        return table[positions // self.block_size] * self.block_size + positions % self.block_size

    def _validate_indices(self, layer: int, slots: Tensor) -> None:
        if type(layer) is not int or not 0 <= layer < self.num_layers:
            raise ValueError("layer must be an integer within the cache")
        if not isinstance(slots, Tensor) or slots.ndim != 1 or slots.dtype != torch.int64:
            raise ValueError("slots must be a one-dimensional int64 tensor")
        if slots.device != self.keys.device:
            raise ValueError("slots must be on the cache device")
        if torch.any(slots < 0) or torch.any(slots >= self.num_blocks * self.block_size):
            raise ValueError("slots must be within the cache")
        if torch.unique(slots).numel() != slots.numel():
            raise ValueError("slots must be unique")

    def write(self, layer: int, slots: Tensor, k: Tensor, v: Tensor) -> None:
        """Copy keys and values into the selected slots in place."""
        self._validate_indices(layer, slots)
        shape = (slots.numel(), *self.keys.shape[3:])
        for tensor, buffer in ((k, self.keys), (v, self.values)):
            if not isinstance(tensor, Tensor) or tensor.shape != shape:
                raise ValueError("k and v must match the slot count and cache head shape")
            if tensor.dtype != buffer.dtype or tensor.device != buffer.device:
                raise ValueError("k and v must match the cache dtype and device")
        self.write_unchecked(layer, slots, k, v)

    def write_unchecked(self, layer: int, slots: Tensor, k: Tensor, v: Tensor) -> None:
        """Write without validation, for callers that validated once per pass (forward_paged).

        `write` checks every call (a sort to find duplicate slots, range checks); the forward pass
        would otherwise repeat those checks for every layer of every step.
        """
        shape = self.keys.shape[3:]
        self.keys[layer].view(-1, *shape).index_copy_(0, slots, k)
        self.values[layer].view(-1, *shape).index_copy_(0, slots, v)

    def gather(self, layer: int, slots: Tensor) -> tuple[Tensor, Tensor]:
        """Gather copies of cached rows; a Phase 5 kernel removes this copy."""
        self._validate_indices(layer, slots)
        return self.gather_unchecked(layer, slots)

    def gather_unchecked(self, layer: int, slots: Tensor) -> tuple[Tensor, Tensor]:
        """Gather without validation, for callers that validated once per pass."""
        shape = self.keys.shape[3:]
        return (
            self.keys[layer].view(-1, *shape).index_select(0, slots),
            self.values[layer].view(-1, *shape).index_select(0, slots),
        )

    def bytes_per_token(self) -> int:
        """Return the bytes required for one token across all layers."""
        return (
            2 * self.num_layers * self.keys.shape[3] * self.keys.shape[4] * self.keys.element_size()
        )

    def reserved_bytes(self) -> int:
        """Return the bytes reserved by both buffers."""
        return sum(t.numel() * t.element_size() for t in (self.keys, self.values))


def allocate_paged_cache(
    config: ModelConfig,
    num_blocks: int,
    block_size: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> PagedKVCache:
    """Allocate zero-filled buffers for a shared block pool."""
    if type(num_blocks) is not int or num_blocks < 1:
        raise ValueError("num_blocks must be a positive integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    shape = (config.num_layers, num_blocks, block_size, config.num_kv_heads, config.head_dim)
    return PagedKVCache(
        torch.zeros(shape, dtype=dtype, device=device),
        torch.zeros(shape, dtype=dtype, device=device),
    )
