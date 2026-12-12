"""verl's vLLMHttpServer.abort_request finds the request under the id its caller gave, but vLLM keys a request's state
by an internal id, the given one with a random suffix (vllm/v1/engine/input_processor.py): the lookup misses, the
abort reports "not found" and the request runs to its end. opd.first_k's losing samples then cost a full sample each
and hold their turn until they finish. This replaces it with vLLM's own abort by the given (external) id, which ends
the request's stream with an aborted output of the tokens generated so far.

Imported in every Ray process through VERL_USE_EXTERNAL_MODULES (scripts/collect.sh with FIRST_K > 1), before a
server actor runs: PEAR's server classes inherit abort_request from vLLMHttpServer."""

from typing import Any

from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer


async def abort_request(self, request_id: str, reset_prefix_cache: bool = True) -> dict[str, Any]:
    if self.node_rank != 0:
        return {"aborted": False, "request_id": request_id}
    await self.engine.abort(request_id)  # internal=False: every request vLLM made under this id
    if reset_prefix_cache:
        await self.clear_kv_cache()
    return {"aborted": True, "request_id": request_id}


vLLMHttpServer.abort_request = abort_request
