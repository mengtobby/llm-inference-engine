import pytest

from minivllm.scheduler import ScheduledChunk, Scheduler, SchedulerConfig


def test_chunking_and_decode():
    s = Scheduler(SchedulerConfig(2, 3, 20))
    s.add("a", 5, 3)
    assert s.schedule() == (ScheduledChunk("a", 0, 3, False),)
    assert s.schedule() == (ScheduledChunk("a", 3, 2, True),)
    s.append_token("a")
    assert s.schedule() == (ScheduledChunk("a", 5, 1, True),)
    s.append_token("a")
    assert s.schedule() == (ScheduledChunk("a", 6, 1, True),)
    with pytest.raises(ValueError):
        s.append_token("a")


def test_running_first_and_sequence_limit():
    s = Scheduler(SchedulerConfig(2, 3, 30))
    s.add("a", 1, 3)
    assert s.schedule()[0].samples
    s.append_token("a")
    s.add("b", 3, 1)
    s.add("c", 1, 1)
    assert s.schedule() == (ScheduledChunk("a", 1, 1, True), ScheduledChunk("b", 0, 2, False))
    assert s.running_ids() == ("a", "b")
    assert s.num_waiting == 1
    assert s.schedule() == (ScheduledChunk("b", 2, 1, True),)


def test_fcfs_memory_and_finish_waiting():
    s = Scheduler(SchedulerConfig(3, 3, 6))
    s.add("a", 3, 1)
    s.add("b", 4, 1)
    s.add("c", 1, 1)
    assert s.schedule() == (ScheduledChunk("a", 0, 3, True),)
    assert s.schedule() == ()
    assert s.reserved_tokens == 3
    s.finish("a")
    assert s.schedule() == (ScheduledChunk("b", 0, 3, False),)
    s.finish("c")
    assert s.num_waiting == 0
    assert s.reserved_tokens == 4
    with pytest.raises(KeyError):
        s.finish("missing")


def test_static_batch_waits_and_admits_without_budget():
    s = Scheduler(SchedulerConfig(3, 3, 20, "static"))
    s.add("a", 4, 1)
    s.add("b", 1, 1)
    assert s.schedule() == (ScheduledChunk("a", 0, 3, False),)
    assert s.running_ids() == ("a", "b")
    s.add("c", 1, 1)
    assert s.schedule() == (ScheduledChunk("a", 3, 1, True), ScheduledChunk("b", 0, 1, True))
    s.finish("a")
    assert s.schedule() == ()
    s.finish("b")
    assert s.schedule() == (ScheduledChunk("c", 0, 1, True),)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_num_seqs": 0},
        {"max_num_batched_tokens": 0},
        {"max_cache_tokens": -1},
        {"max_num_seqs": 2, "max_num_batched_tokens": 1},
        {"policy": "other"},
        {"max_num_seqs": True},
        {"max_cache_tokens": 1.5},
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        SchedulerConfig(**kwargs)


def test_invalid_requests_and_append():
    s = Scheduler(SchedulerConfig(1, 1, 3))
    for prompt, output in [(0, 1), (1, 0), (4, 1), (True, 1), (1, 1.5)]:
        with pytest.raises(ValueError):
            s.add("bad", prompt, output)
    s.add("a", 2, 2)
    with pytest.raises(ValueError):
        s.add("a", 1, 1)
    with pytest.raises(ValueError):
        s.append_token("a")
    with pytest.raises(ValueError):
        s.append_token("missing")
    s.schedule()
    with pytest.raises(ValueError):
        s.append_token("a")


@pytest.mark.parametrize("policy", ["continuous", "static"])
def test_simulation(policy):
    s = Scheduler(SchedulerConfig(3, 4, 12, policy))
    lengths = [(3, 3), (5, 2), (1, 4), (2, 1), (4, 2)]
    outputs = {str(i): 0 for i in range(len(lengths))}
    for i, (prompt, output) in enumerate(lengths):
        s.add(str(i), prompt, output)
    for _ in range(100):
        if not s.has_work():
            break
        chunks = s.schedule()
        assert sum(c.num_tokens for c in chunks) <= 4
        assert s.reserved_tokens <= 12
        assert s.num_running <= 3
        for chunk in chunks:
            assert s.is_running(chunk.request_id)
            if chunk.samples:
                outputs[chunk.request_id] += 1
                if outputs[chunk.request_id] == lengths[int(chunk.request_id)][1]:
                    s.finish(chunk.request_id)
                else:
                    s.append_token(chunk.request_id)
    assert not s.has_work()
    assert list(outputs.values()) == [output for _, output in lengths]
    assert s.reserved_tokens == 0
