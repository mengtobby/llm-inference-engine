import asyncio
import json

import httpx
import pytest

from minivllm.loadgen import RequestRecord, make_prompts, percentile, run_load, summarize


def test_metrics():
    assert percentile([0, 10, 20, 30], 0.9) == pytest.approx(27)
    with pytest.raises(ValueError):
        percentile([], 0.5)
    records = [
        RequestRecord(0, 1, 4, (1, 2, 3), 3, 4, None),
        RequestRecord(0, None, 2, (), 0, 4, "bad"),
    ]
    s = summarize(records, 2)
    assert (s.num_errors, s.output_tokens, s.output_tokens_per_s) == (1, 3, 1.5)
    assert s.ttft_ms["mean"] == 1000
    assert s.tpot_ms["mean"] == 1500
    assert s.itl_ms["mean"] == 1000
    assert s.e2e_ms["mean"] == 4000
    assert make_prompts(3, 4, 7, 1) == make_prompts(3, 4, 7, 1)
    assert all(0 <= x < 7 for p in make_prompts(3, 4, 7, 1) for x in p)


def test_http_error():
    async def run():
        transport = httpx.MockTransport(lambda request: httpx.Response(500))
        async with httpx.AsyncClient(transport=transport) as client:
            records, _ = await run_load("http://test", 2, 2, 3, concurrency=2, client=client)
        assert all(r.error for r in records)

    asyncio.run(run())


def test_model_name_is_sent_only_when_given():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await run_load("http://test", 1, 2, 3, concurrency=1, client=client)
            await run_load("http://test", 1, 2, 3, concurrency=1, client=client, model="m")

    asyncio.run(run())
    assert "model" not in bodies[0] and bodies[1]["model"] == "m"


def test_error_event_mid_stream_is_an_error():
    # The server reports a failed engine step as a final SSE event (its 200 header is already sent).
    token = '{"choices": [{"text": "a", "token_ids": [7], "finish_reason": null}]}'
    error = '{"error": {"message": "engine step failed", "type": "server_error"}}'
    body = f"data: {token}\n\ndata: {error}\n\ndata: [DONE]\n\n"

    async def run():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
        async with httpx.AsyncClient(transport=transport) as client:
            records, _ = await run_load("http://test", 1, 2, 3, concurrency=1, client=client)
        assert records[0].error is not None and "engine step failed" in records[0].error
        assert summarize(records, 1.0).num_errors == 1

    asyncio.run(run())


def test_in_process_streaming(tmp_path):
    from tiny_model import make_tiny_model_dir

    from minivllm.config import load_config
    from minivllm.engine import LLMEngine
    from minivllm.server import create_app
    from minivllm.weights import load_weights

    make_tiny_model_dir(tmp_path, 1)
    config = load_config(tmp_path)
    app = create_app(LLMEngine(load_weights(tmp_path, config), config))

    async def run():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport) as client:
                for mode in ({"concurrency": 2}, {"rate": 1000.0}):
                    records, duration = await run_load(
                        "http://test", 2, 4, 3, vocab_size=256, client=client, **mode
                    )
                    assert duration > 0
                    assert all(r.error is None and r.output_tokens == 3 for r in records)

    import torch

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        asyncio.run(run())
    finally:
        torch.set_num_threads(threads)
