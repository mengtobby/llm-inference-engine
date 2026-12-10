import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient
from tiny_model import make_tiny_model_dir

from minivllm.config import load_config
from minivllm.engine import LLMEngine
from minivllm.generation import generate
from minivllm.scheduler import SchedulerConfig
from minivllm.server import create_app
from minivllm.weights import load_weights


async def wait_until_idle(engine: LLMEngine, timeout_s: float = 10.0) -> None:
    """Wait in real time, not a count of sleeps.

    An abort is applied only after the step in flight finishes, and asyncio.sleep(0.001) lasts
    ~1 ms on Linux but ~15 ms on Windows, so iteration-count budgets differ 15x per platform.
    """
    deadline = time.monotonic() + timeout_s
    while engine.has_unfinished() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = make_tiny_model_dir(tmp_path_factory.mktemp("server"), seed=42)
    config = load_config(path)
    return load_weights(path, config), config


def test_completion_and_stream(model):
    weights, config = model
    app = create_app(LLMEngine(weights, config))
    body = {"prompt": [1, 2], "max_tokens": 3, "temperature": 0}
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        result = client.post("/v1/completions", json=body).json()
        lines = client.post("/v1/completions", json={**body, "stream": True}).text.splitlines()
        chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
        assert lines[-2] == "data: [DONE]"
        ids = [token for chunk in chunks for token in chunk["choices"][0]["token_ids"]]
        assert ids == list(generate(weights, config, [1, 2], 3).token_ids)
        assert ids == result["choices"][0]["token_ids"]
        assert chunks[-1]["usage"]["completion_tokens"] == 3
        assert client.post("/v1/completions", json={**body, "prompt": []}).status_code == 400
        assert client.post("/v1/completions", json={**body, "prompt": "hello"}).status_code == 400


def test_validation_and_text(model, tmp_path_factory):
    from minivllm.tokenizer import load_tokenizer

    weights, config = model
    path = make_tiny_model_dir(tmp_path_factory.mktemp("tokenizer"), seed=42)
    tokenizer = load_tokenizer(path)
    with TestClient(create_app(LLMEngine(weights, config), tokenizer)) as client:
        for body in (
            {"prompt": [], "temperature": 0},
            {"prompt": [9999]},
            {"prompt": [1], "temperature": -1},
            {"prompt": [1], "max_tokens": 300},
        ):
            response = client.post("/v1/completions", json=body)
            assert response.status_code == 400
            assert response.json()["error"]["type"] == "invalid_request_error"
        assert client.post("/v1/completions", json={"prompt": ["bad"]}).status_code == 422
        result = client.post(
            "/v1/completions", json={"prompt": "hello", "max_tokens": 2, "temperature": 0}
        ).json()
        choice = result["choices"][0]
        assert choice["text"] == tokenizer.decode(choice["token_ids"])


def test_async_abort_and_recovery(model):
    import asyncio

    from minivllm.sampling import GREEDY
    from minivllm.server import AsyncEngine

    async def run():
        weights, config = model
        engine = LLMEngine(weights, config)
        bridge = AsyncEngine(engine)
        await bridge.start()
        stream = bridge.generate([1], 20, GREEDY)
        await anext(stream)
        await stream.aclose()
        await wait_until_idle(engine)
        assert not engine.has_unfinished()
        assert engine.stats().reserved_cache_tokens == 0
        original = engine.step

        def fail():
            engine.step = original
            raise ValueError("broken step")

        engine.step = fail
        with pytest.raises(RuntimeError, match="broken step"):
            async for _ in bridge.generate([1], 2, GREEDY):
                pass
        outputs = [out async for out in bridge.generate([1], 2, GREEDY)]
        assert outputs[-1].finished
        await bridge.stop()

    asyncio.run(run())


def test_main_invalid_arguments():
    from minivllm.server import main

    for args in (
        ["--port", "0"],
        ["--threads", "0"],
        ["--policy", "invalid"],
        ["--block-size", "0"],
        ["--allocation", "invalid"],
        ["--attention", "bogus"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2


def test_concurrent_requests_and_stop(model):
    from concurrent.futures import ThreadPoolExecutor

    weights, config = model
    first = generate(weights, config, [1], 1).token_ids[0]
    engine = LLMEngine(weights, config, stop_ids=[first])
    with TestClient(create_app(engine)) as client:

        def request(prompt):
            return client.post(
                "/v1/completions",
                json={"prompt": prompt, "max_tokens": 3, "temperature": 0, "ignore_eos": True},
            ).json()["choices"][0]["token_ids"]

        prompts = [[1], [2, 3], [4, 5, 6]]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(request, prompts))
        assert results == [list(generate(weights, config, p, 3).token_ids) for p in prompts]
        stopped = client.post(
            "/v1/completions", json={"prompt": [1], "max_tokens": 3, "temperature": 0}
        ).json()
        assert stopped["choices"][0]["finish_reason"] == "stop"
        assert stopped["choices"][0]["token_ids"] == [first]


def test_out_of_range_seed_is_a_400(model):
    weights, config = model
    with TestClient(create_app(LLMEngine(weights, config))) as client:
        for seed in (2**64, -(2**63) - 1):
            response = client.post("/v1/completions", json={"prompt": [1], "seed": seed})
            assert response.status_code == 400
            assert "seed" in response.json()["error"]["message"]
        assert client.post("/v1/completions", json={"prompt": [1], "seed": 2**64 - 1}).is_success


def test_engine_failure_gives_error_body_and_event(model):
    weights, config = model
    engine = LLMEngine(weights, config)

    def broken():
        raise ValueError("broken step")

    engine.step = broken
    body = {"prompt": [1], "max_tokens": 2, "temperature": 0}
    with TestClient(create_app(engine)) as client:
        response = client.post("/v1/completions", json=body)
        assert response.status_code == 500
        assert response.json()["error"] == {"message": "broken step", "type": "server_error"}
        lines = client.post("/v1/completions", json={**body, "stream": True}).text.splitlines()
        events = [line for line in lines if line.startswith("data: ")]
        assert json.loads(events[-2][6:])["error"]["type"] == "server_error"
        assert events[-1] == "data: [DONE]"


def test_non_streaming_disconnect_aborts_and_frees_cache(model):
    import asyncio

    from minivllm.sampling import GREEDY
    from minivllm.server import AsyncEngine, collect_until_disconnect

    async def run():
        weights, config = model
        engine = LLMEngine(weights, config)
        bridge = AsyncEngine(engine)
        await bridge.start()
        calls = 0

        async def gone_after_first_poll():
            nonlocal calls
            calls += 1
            return calls > 1

        async def chunks():
            async for output in bridge.generate([1], 200, GREEDY, ignore_eos=True):
                yield {"output": output}

        assert await collect_until_disconnect(chunks(), gone_after_first_poll) is None
        await wait_until_idle(engine)
        assert not engine.has_unfinished()
        assert engine.stats().reserved_cache_tokens == 0

        async def connected():
            return False

        done = await collect_until_disconnect(chunks_of(bridge, 2), connected)
        assert len(done) == 2
        await bridge.stop()

    async def chunks_of(bridge, count):
        async for output in bridge.generate([1], count, GREEDY, ignore_eos=True):
            yield {"output": output}

    asyncio.run(run())


def test_stop_token_text_is_not_shown(model, tmp_path_factory):
    from minivllm.tokenizer import load_tokenizer

    weights, config = model
    tokenizer = load_tokenizer(make_tiny_model_dir(tmp_path_factory.mktemp("stoptext"), seed=42))
    # A prompt whose first two greedy tokens differ, so stopping on the second is unambiguous.
    prompt, tokens = next(
        ([p], t)
        for p in range(4, 256)
        if len(set((t := generate(weights, config, [p], 3).token_ids)[:2])) == 2
    )
    engine = LLMEngine(weights, config, stop_ids=[tokens[1]])
    body = {"prompt": prompt, "max_tokens": 3, "temperature": 0}
    with TestClient(create_app(engine, tokenizer)) as client:
        choice = client.post("/v1/completions", json=body).json()["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert choice["token_ids"] == list(tokens[:2])
        assert choice["text"] == tokenizer.decode(tokens[:1])
        lines = client.post("/v1/completions", json={**body, "stream": True}).text.splitlines()
        chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
        assert "".join(c["choices"][0]["text"] for c in chunks) == tokenizer.decode(tokens[:1])


def test_usage_reports_cached_tokens(model):
    with TestClient(create_app(LLMEngine(*model))) as client:
        usage = client.post("/v1/completions", json={"prompt": [1, 2], "max_tokens": 1}).json()[
            "usage"
        ]
        assert usage["prompt_tokens_details"] == {"cached_tokens": 0}


def test_usage_reports_prefix_cache_hits(model):
    limits = SchedulerConfig(block_size=4, enable_prefix_caching=True)
    body = {"prompt": list(range(1, 14)), "max_tokens": 2}
    with TestClient(create_app(LLMEngine(*model, limits))) as client:
        first = client.post("/v1/completions", json=body).json()["usage"]
        second = client.post("/v1/completions", json=body).json()["usage"]
    assert first["prompt_tokens_details"] == {"cached_tokens": 0}
    # 13 prompt tokens: the 3 full blocks before the last token are reused.
    assert second["prompt_tokens_details"] == {"cached_tokens": 12}
