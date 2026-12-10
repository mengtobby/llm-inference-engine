import pytest

from minivllm.scheduler import ScheduledChunk, Scheduler, SchedulerConfig


def test_chunking_and_decode():
    s = Scheduler(SchedulerConfig(2, 3, 20, block_size=1, allocation="reserve"))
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
    s = Scheduler(SchedulerConfig(2, 3, 30, block_size=1, allocation="reserve"))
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
    s = Scheduler(SchedulerConfig(3, 3, 6, block_size=1, allocation="reserve"))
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
    s = Scheduler(SchedulerConfig(3, 3, 20, "static", 1, "reserve"))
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
    s = Scheduler(SchedulerConfig(1, 1, 3, block_size=1, allocation="reserve"))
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
    s = Scheduler(SchedulerConfig(3, 4, 12, policy, 1, "reserve"))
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


def test_preemption_and_recomputation():
    s = Scheduler(SchedulerConfig(2, 8, 8, block_size=4))
    s.add("a", 4, 5)
    s.add("b", 4, 5)
    s.schedule()
    s.append_token("a")
    s.append_token("b")
    assert s.schedule() == (ScheduledChunk("a", 4, 1, True),)
    assert s.num_preemptions == 1 and s.recomputed_tokens == 4
    assert s.block_table("b") == () and s.num_waiting == 1
    s.finish("a")
    assert s.schedule() == (ScheduledChunk("b", 0, 5, True),)


def test_block_config_validation():
    for kwargs in ({"block_size": 0}, {"allocation": "bad"}, {"max_cache_tokens": 17}):
        with pytest.raises(ValueError):
            SchedulerConfig(**kwargs)


@pytest.mark.parametrize("policy", ["continuous", "static"])
@pytest.mark.parametrize("allocation", ["on_demand", "reserve"])
@pytest.mark.parametrize("block_size", [1, 2, 4])
def test_random_accounting(policy, allocation, block_size):
    import random

    rng = random.Random(42)
    capacity = 12 * block_size
    s = Scheduler(SchedulerConfig(4, 5, capacity, policy, block_size, allocation))
    lengths = [(rng.randint(1, capacity // 2), rng.randint(1, capacity // 2)) for _ in range(12)]
    outputs = [0] * len(lengths)
    for i, (prompt, count) in enumerate(lengths):
        s.add(str(i), prompt, count)
    for _ in range(2000):
        if not s.has_work():
            break
        chunks = s.schedule()
        assert sum(c.num_tokens for c in chunks) <= 5
        assert s.num_running <= 4
        assert s.allocated_tokens // block_size + s.num_free_blocks == capacity // block_size
        assert (
            s.allocated_tokens == sum(len(s.block_table(i)) for i in s.running_ids()) * block_size
        )
        for i in s.running_ids():
            assert len(s.block_table(i)) * block_size >= s._requests[i].computed
        for chunk in chunks:
            if chunk.samples:
                i = int(chunk.request_id)
                outputs[i] += 1
                if outputs[i] == lengths[i][1]:
                    s.finish(chunk.request_id)
                else:
                    s.append_token(chunk.request_id)
    assert not s.has_work()
    assert outputs == [count for _, count in lengths]
    assert s.allocated_tokens == s.reserved_tokens == 0


def test_growth_and_self_preemption():
    s = Scheduler(SchedulerConfig(2, 8, 8, block_size=4))
    s.add("a", 4, 5)
    s.add("b", 4, 5)
    s.schedule()
    s.append_token("b")
    assert s.schedule() == ()
    assert s.num_preemptions == 1
    assert s.block_table("b") == ()
    s.finish("a")
    assert s.schedule() == (ScheduledChunk("b", 0, 5, True),)
    assert len(s.block_table("b")) == 2


def test_reservation_limits_admission():
    for allocation, expected in (("reserve", 1), ("on_demand", 2)):
        s = Scheduler(SchedulerConfig(2, 8, 8, block_size=4, allocation=allocation))
        s.add("a", 1, 5)
        s.add("b", 1, 5)
        s.schedule()
        assert s.num_running == expected
        assert s.num_preemptions == 0
    with pytest.raises(ValueError, match="request exceeds max_cache_tokens"):
        s.add("oversized", 9, 1)


def test_preemption_requeues_first_and_defers_admission():
    s = Scheduler(SchedulerConfig(2, 4, 6, block_size=1))
    s.add("a", 2, 5)
    s.add("b", 4, 1)
    assert s.schedule() == (ScheduledChunk("a", 0, 2, True), ScheduledChunk("b", 0, 2, False))
    assert s.schedule() == (ScheduledChunk("b", 2, 2, True),)
    s.add("c", 1, 1)
    s.append_token("a")

    # Evicting b frees four blocks; a needs one and b's next chunk needs only three.
    assert s.schedule() == (ScheduledChunk("a", 2, 1, True),)
    assert s.num_preemptions == 1
    assert s.num_free_blocks == 3
    assert s.running_ids() == ("a",)
    assert s.num_waiting == 2

    # The evicted request precedes c and can be admitted on the following step.
    s.finish("a")
    assert s.schedule() == (ScheduledChunk("b", 0, 4, True),)


def test_prefix_cache_delays_registration_and_reuses_blocks():
    scheduler = Scheduler(
        SchedulerConfig(block_size=2, max_cache_tokens=32, enable_prefix_caching=True)
    )
    scheduler.add("a", 4, 2, [1, 2, 3, 4])
    scheduler.add("b", 4, 2, [1, 2, 3, 4])
    chunks = scheduler.schedule()
    assert [c.start for c in chunks] == [0, 0]
    scheduler.finish("a")
    scheduler.finish("b")
    scheduler.add("c", 4, 2, [1, 2, 3, 4])
    assert scheduler.schedule()[0].start == 2
    assert scheduler.cached_tokens("c") == 2


@pytest.mark.parametrize("policy", ["static", "continuous"])
@pytest.mark.parametrize("size", [1, 2, 4])
def test_prefix_scheduler_random_accounting(policy, size):
    import random

    rng = random.Random(42)
    scheduler = Scheduler(
        SchedulerConfig(
            max_num_seqs=3,
            max_num_batched_tokens=6,
            max_cache_tokens=max(12, 4 * size),
            block_size=size,
            policy=policy,
            enable_prefix_caching=True,
        )
    )
    outputs = {}
    for i in range(12):
        prompt = [1, 2, 3, 4] + [rng.randrange(10, 20) for _ in range(2)]
        scheduler.add(str(i), len(prompt), 6, prompt)
        outputs[str(i)] = 0
    for _ in range(1000):
        if not scheduler.has_work():
            break
        chunks = scheduler.schedule()
        allocator = scheduler._allocator
        assert allocator.num_used + allocator.num_free == allocator.num_blocks
        assert sum(c.num_tokens for c in chunks) <= 6
        for chunk in chunks:
            table = scheduler.block_table(chunk.request_id)
            for block in table[
                chunk.start // size : (chunk.start + chunk.num_tokens - 1) // size + 1
            ]:
                assert allocator.refcount(block) == 1
        for chunk in chunks:
            if chunk.samples:
                outputs[chunk.request_id] += 1
                if outputs[chunk.request_id] == 6:
                    scheduler.finish(chunk.request_id)
                else:
                    scheduler.append_token(chunk.request_id, rng.randrange(20, 30))
    assert not scheduler.has_work()
    assert set(outputs.values()) == {6}
    assert scheduler.num_preemptions > 0
    assert scheduler.recomputed_tokens > 0
    assert scheduler._allocator.num_used == 0


def test_prefix_validation():
    with pytest.raises(ValueError):
        SchedulerConfig(enable_prefix_caching=1)
    with pytest.raises(ValueError):
        SchedulerConfig(enable_prefix_caching=True, allocation="reserve")
    scheduler = Scheduler(SchedulerConfig(enable_prefix_caching=True))
    for ids in (None, [1], [1, -1], [True, 2]):
        with pytest.raises(ValueError):
            scheduler.add("a", 2, 2, ids)
    scheduler.add("a", 2, 2, [1, 2])
    scheduler.schedule()
    with pytest.raises(ValueError):
        scheduler.append_token("a")


def test_prefix_preemption_readmits_registered_blocks():
    scheduler = Scheduler(SchedulerConfig(2, 4, 6, block_size=2, enable_prefix_caching=True))
    scheduler.add("older", 2, 5, [10, 11])
    scheduler.add("younger", 4, 1, [20, 21, 22, 23])
    scheduler.schedule()
    assert scheduler.schedule() == (ScheduledChunk("younger", 2, 2, True),)
    old_blocks = scheduler.block_table("younger")
    scheduler.append_token("older", 12)
    assert scheduler.schedule() == (ScheduledChunk("older", 2, 1, True),)
    assert scheduler.num_preemptions == 1
    assert scheduler.recomputed_tokens == 4
    scheduler.finish("older")
    assert scheduler.schedule() == (ScheduledChunk("younger", 2, 2, True),)
    assert scheduler.block_table("younger")[0] == old_blocks[0]
    assert scheduler._allocator.refcount(old_blocks[0]) == 1
