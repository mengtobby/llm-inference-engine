import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint
from test_decode_attention import reference

from minivllm.decode_attention import batched_decode_attention, make_decode_batch
from minivllm.kernels.paged_attention import paged_attention_decode


@pytest.mark.parametrize("group", [1, 2, 7])
@pytest.mark.parametrize("size", [1, 4, 16])
@pytest.mark.parametrize("dim", [16])
def test_kernel_reference(group, size, dim):
    gen = torch.Generator().manual_seed(42)
    lengths = [1, size, size + 1, 5 * size + 3]
    counts = [(n + size - 1) // size for n in lengths]
    ids = torch.randperm(sum(counts), generator=gen).tolist()
    tables = []
    for count in counts:
        tables.append(ids[:count])
        ids = ids[count:]
    batch = make_decode_batch(tables, lengths, size, "cpu")
    q = torch.randn(4, group * 2, dim, generator=gen)
    k = torch.randn(sum(counts), size, 2, dim, generator=gen)
    v = torch.randn(k.shape, generator=gen)
    actual = paged_attention_decode(q, k, v, batch.block_tables, batch.context_lens, dim**-0.5)
    torch.testing.assert_close(actual, reference(q, k, v, batch), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        actual, batched_decode_attention(q, k, v, batch, dim**-0.5), atol=1e-5, rtol=1e-5
    )


def test_qwen_shape():
    test_kernel_reference(7, 16, 64)


def test_bad_kernel():
    q = torch.randn(1, 2, 16)
    k = torch.randn(1, 4, 2, 16)
    tables = torch.zeros((1, 1), dtype=torch.int32)
    lens = torch.ones(1, dtype=torch.int32)
    cases = [
        (q, k[:, :3], k[:, :3], tables, lens),
        (q[..., :8], k[..., :8], k[..., :8], tables.long(), lens),
        (q, k, k.double(), tables, lens),
        (q, k, k[:, :2], tables, lens),
        (q[:, :1], k, k, tables, lens),
        (torch.randn(1, 2, 24), torch.randn(1, 4, 2, 24), torch.randn(1, 4, 2, 24), tables, lens),
    ]
    for args in cases:
        with pytest.raises(ValueError):
            paged_attention_decode(*args, 0.25)


def test_package_does_not_import_triton():
    import minivllm.kernels

    assert "import triton" not in Path(minivllm.kernels.__file__).read_text()


@pytest.mark.parametrize(
    "table,length,message",
    [
        (-1, 1, "block ids"),
        (1, 1, "block ids"),
        (0, 0, "context lengths"),
        (0, 5, "context lengths"),
    ],
)
def test_kernel_rejects_invalid_indices(table, length, message):
    q = torch.randn(1, 2, 16)
    cache = torch.randn(1, 4, 2, 16)
    with pytest.raises(ValueError, match=message):
        paged_attention_decode(
            q,
            cache,
            cache,
            torch.tensor([[table]], dtype=torch.int32),
            torch.tensor([length], dtype=torch.int32),
            0.25,
        )


def test_imports_in_clean_process(tmp_path):
    """A fresh interpreter (this one already imported triton) serves on the default backend."""
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    path = make_tiny_hf_checkpoint(tmp_path, seed=3)
    code = """
import sys
import minivllm, minivllm.kernels, minivllm.server
from minivllm.config import load_config
from minivllm.engine import LLMEngine, drain
from minivllm.weights import load_weights
config = load_config(sys.argv[1])
engine = LLMEngine(load_weights(sys.argv[1], config), config)
engine.add_request([1, 2, 3, 4, 5], 4)
engine.add_request([6, 7], 4)
assert engine.attention == 'batched' and len(drain(engine)) == 2
print('triton' in sys.modules)
"""
    output = subprocess.check_output(
        [sys.executable, "-c", code, str(path)], env=env, text=True
    ).strip()
    assert output == "False"
    env["TRITON_INTERPRET"] = "0"
    code = (
        "import os; import minivllm.kernels.paged_attention; print(os.environ['TRITON_INTERPRET'])"
    )
    assert subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip() == "0"
