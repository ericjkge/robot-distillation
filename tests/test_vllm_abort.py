"""opd.vllm_abort: verl's server aborts by vLLM's own abort, which resolves the caller's id to vLLM's internal ones."""

import asyncio
from types import SimpleNamespace

import pytest

server_module = pytest.importorskip("verl.workers.rollout.vllm_rollout.vllm_async_server")


def test_abort_request_goes_through_vllms_abort_by_external_id():
    import opd.vllm_abort  # noqa: F401  (patches the class)

    calls = []

    async def abort(request_id):
        calls.append(("abort", request_id))

    async def clear_kv_cache():
        calls.append(("clear",))

    server = SimpleNamespace(node_rank=0, engine=SimpleNamespace(abort=abort), clear_kv_cache=clear_kv_cache)
    result = asyncio.run(server_module.vLLMHttpServer.abort_request(server, "req-1", reset_prefix_cache=False))
    assert result == {"aborted": True, "request_id": "req-1"} and calls == [("abort", "req-1")]
    asyncio.run(server_module.vLLMHttpServer.abort_request(server, "req-2"))
    assert calls[-2:] == [("abort", "req-2"), ("clear",)]
    server.node_rank = 1
    assert asyncio.run(server_module.vLLMHttpServer.abort_request(server, "req-3"))["aborted"] is False
