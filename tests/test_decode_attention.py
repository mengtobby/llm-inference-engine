import pytest
import torch

from minivllm.decode_attention import batched_decode_attention, make_decode_batch
from minivllm.layers import gqa_attention


def reference(q, k, v, batch):
    result = []
    for i, length in enumerate(batch.context_lens.tolist()):
        slots = batch.slots[i, :length]
        keys = k.reshape(-1, *k.shape[2:])[slots]
        values = v.reshape(-1, *v.shape[2:])[slots]
        result.append(
            gqa_attention(
                q[i : i + 1], keys, values, torch.tensor([length - 1]), torch.arange(length)
            )
        )
    return torch.cat(result)


def test_batch_example():
    batch = make_decode_batch(((3, 1), (0,)), (6, 2), 4, "cpu")
    assert batch.block_tables.tolist() == [[3, 1], [0, 0]]
    assert batch.slots.tolist() == [[12, 13, 14, 15, 4, 5], [0, 1, 0, 0, 0, 0]]
    assert batch.mask.tolist() == [[True] * 6, [True, True, False, False, False, False]]


@pytest.mark.parametrize(
    "tables,lens,size",
    [
        ([], [], 4),
        ([[0]], [], 4),
        ([[0]], [0], 4),
        ([[0]], [5], 4),
        ([[-1]], [1], 4),
        ([[0]], [1], 0),
    ],
)
def test_bad_batch(tables, lens, size):
    with pytest.raises(ValueError):
        make_decode_batch(tables, lens, size, "cpu")


@pytest.mark.parametrize("group", [1, 2, 7])
@pytest.mark.parametrize("size", [1, 4, 16])
def test_batched_reference(group, size):
    gen = torch.Generator().manual_seed(42)
    lengths = [1, size, size + 1, 5 * size + 3]
    counts = [(n + size - 1) // size for n in lengths]
    ids = torch.randperm(sum(counts), generator=gen).tolist()
    tables = []
    for count in counts:
        tables.append(ids[:count])
        ids = ids[count:]
    batch = make_decode_batch(tables, lengths, size, "cpu")
    q = torch.randn(4, group * 2, 16, generator=gen)
    k = torch.randn(sum(counts), size, 2, 16, generator=gen)
    v = torch.randn(k.shape, generator=gen)
    before = [x.clone() for x in (q, k, v)]
    actual = batched_decode_attention(q, k, v, batch, 16**-0.5)
    torch.testing.assert_close(actual, reference(q, k, v, batch), atol=1e-5, rtol=1e-5)
    assert all(torch.equal(x, y) for x, y in zip((q, k, v), before, strict=True))


def test_bad_attention():
    batch = make_decode_batch([[0]], [1], 4, "cpu")
    q = torch.randn(1, 2, 16)
    k = torch.randn(1, 4, 2, 16)
    for args in [(q[0], k, k), (q, k, k.double()), (q[:, :1], k, k), (q, k, k[:, :, :, :8])]:
        with pytest.raises(ValueError):
            batched_decode_attention(*args, batch, 0.25)
