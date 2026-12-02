"""Preallocated, request-local key and value storage."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from minivllm.config import ModelConfig


@dataclass(frozen=True)
class KVCache:
    """Use linearly: each advanced cache supersedes its predecessor.

    Writing through an older cache overwrites slots in the shared buffers.
    """

    keys: Tensor
    values: Tensor
    length: int = 0

    @property
    def max_len(self) -> int:
        """Return the number of preallocated token slots."""
        return self.keys.shape[1]

    @property
    def num_layers(self) -> int:
        """Return the number of layers in the cache."""
        return self.keys.shape[0]

    def write(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Copy new keys and values in place, the deliberate mutation allowed by D-013."""
        if type(layer) is not int or not 0 <= layer < self.num_layers:
            raise ValueError(f"layer {layer!r} is out of range for {self.num_layers} layers")
        expected = self.keys.shape[2:]
        if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape or k.shape[1:] != expected:
            raise ValueError(f"k and v must have matching shape [T, {expected[0]}, {expected[1]}]")
        count = k.shape[0]
        if count == 0:
            raise ValueError("cannot write zero tokens")
        end = self.length + count
        if end > self.max_len:
            raise ValueError(
                f"cache is full: length {self.length} + {count} exceeds {self.max_len}"
            )
        if k.dtype != self.keys.dtype or v.dtype != self.values.dtype:
            raise ValueError("k and v dtypes must match their cache buffers")
        if k.device != self.keys.device or v.device != self.values.device:
            raise ValueError("k and v devices must match their cache buffers")
        self.keys[layer, self.length : end].copy_(k)
        self.values[layer, self.length : end].copy_(v)
        return self.keys[layer, :end], self.values[layer, :end]

    def advance(self, num_tokens: int) -> "KVCache":
        """Return the next cache value while sharing its buffers."""
        if type(num_tokens) is not int or num_tokens < 1:
            raise ValueError(f"num_tokens must be a positive integer, got {num_tokens!r}")
        if self.length + num_tokens > self.max_len:
            raise ValueError(
                f"cache is full: length {self.length} + {num_tokens} exceeds {self.max_len}"
            )
        return replace(self, length=self.length + num_tokens)

    def reserved_bytes(self) -> int:
        """Return storage reserved for keys and values."""
        return (
            self.keys.numel() * self.keys.element_size()
            + self.values.numel() * self.values.element_size()
        )

    def used_bytes(self) -> int:
        """Return storage occupied by filled token slots."""
        return self.reserved_bytes() * self.length // self.max_len


def allocate_kv_cache(
    config: ModelConfig,
    max_len: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> KVCache:
    """Allocate zero-filled buffers for all layers and token slots."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError(f"max_len must be a positive integer, got {max_len!r}")
    shape = (config.num_layers, max_len, config.num_kv_heads, config.head_dim)
    return KVCache(
        torch.zeros(shape, dtype=dtype, device=device),
        torch.zeros(shape, dtype=dtype, device=device),
    )
