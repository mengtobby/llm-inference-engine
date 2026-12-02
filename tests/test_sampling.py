import pytest
import torch

from minivllm.sampling import GREEDY, SamplingParams, filter_logits, make_generator, sample_next


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -1},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": "1"},
        {"top_k": -1},
        {"top_k": 1.5},
        {"top_k": True},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_p": float("nan")},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SamplingParams(**kwargs)


def test_filter_order_and_immutability():
    logits = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=torch.float64).log()
    original = logits.clone()
    result = filter_logits(logits, SamplingParams(top_k=3, top_p=0.75))
    assert result.dtype == torch.float32
    assert torch.equal(logits, original)
    assert torch.equal(torch.isfinite(result), torch.tensor([True, True, False, False]))
    assert filter_logits(logits, SamplingParams(top_k=20)).isfinite().all()
    assert filter_logits(logits, SamplingParams(top_p=0.001)).isfinite().sum() == 1
    with pytest.raises(ValueError):
        filter_logits(logits, GREEDY)


def test_invalid_logits():
    for logits in (
        torch.tensor([]),
        torch.ones(2, 2),
        torch.tensor([float("nan")]),
        torch.tensor([float("-inf")]),
        torch.tensor([float("inf"), 1.0]),
    ):
        with pytest.raises(ValueError):
            sample_next(logits, SamplingParams())
        with pytest.raises(ValueError):
            sample_next(logits, GREEDY)


def test_greedy_and_low_temperature():
    logits = torch.tensor([0.0, 1.0, 2.0])
    assert GREEDY.is_greedy
    assert sample_next(logits, GREEDY) == 2
    generator = make_generator(7)
    assert all(
        sample_next(logits, SamplingParams(temperature=1e-4), generator) == 2 for _ in range(200)
    )


def test_seeded_sequences():
    logits = torch.zeros(8)

    def draws(seed):
        generator = make_generator(seed)
        return [sample_next(logits, SamplingParams(), generator) for _ in range(200)]

    assert draws(1) == draws(1)
    assert draws(1) != draws(2)
    assert isinstance(make_generator(None), torch.Generator)


def test_top_k_and_top_p_sampling():
    logits = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
    generator = make_generator(3)
    assert all(sample_next(logits, SamplingParams(top_k=3), generator) < 3 for _ in range(2000))
    assert all(sample_next(logits, SamplingParams(top_p=0.75), generator) < 2 for _ in range(2000))


def test_temperature_is_applied_before_top_p():
    # D-015 order. Scaled by T=0.5, token 0 alone holds 86.5% >= 0.8, so only it survives.
    # Applying top-p to the unscaled logits first would keep tokens 0 and 1 (64% + 24%).
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    params = SamplingParams(temperature=0.5, top_p=0.8)
    kept = torch.isfinite(filter_logits(logits, params))
    assert torch.equal(kept, torch.tensor([True, False, False, False]))
    generator = make_generator(11)
    assert all(sample_next(logits, params, generator) == 0 for _ in range(500))


def test_extreme_low_temperature_is_greedy():
    logits = torch.tensor([0.0, 1.0, 2.0])
    generator = make_generator(5)
    assert sample_next(logits, SamplingParams(temperature=1e-39), generator) == 2


def test_sampling_distribution():
    logits = torch.tensor([0.0, 0.5, 1.0, -0.5])
    generator = make_generator(42)
    draws = [sample_next(logits, SamplingParams(), generator) for _ in range(20000)]
    frequencies = torch.bincount(torch.tensor(draws), minlength=4).float() / len(draws)
    torch.testing.assert_close(frequencies, logits.softmax(0), atol=0.02, rtol=0)
