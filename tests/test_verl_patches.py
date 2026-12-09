"""This repository's verl patches (patches/verl), in the checkout every step runs (scripts/verl.sh)."""

import ast
import asyncio
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch.nn as nn
from conftest import VERL_SRC


def select_fsdp2_wrap_targets():
    """verl's _select_fsdp2_wrap_targets, read from the checkout: its module imports what the tests lack."""
    source = (VERL_SRC / "verl" / "utils" / "fsdp_utils.py").read_text()
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    (node,) = [n for n in functions if n.name == "_select_fsdp2_wrap_targets"]
    namespace = {"nn": nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "fsdp_utils.py", "exec"), namespace)
    return namespace["_select_fsdp2_wrap_targets"]


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Linear(4, 4)


class Toy(nn.Module):
    def __init__(self, tie: bool):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=tie)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(8, 4)
        self.model.layers = nn.ModuleList([Layer(), Layer()])
        self.lm_head = nn.Linear(4, 8, bias=False)


def test_an_untied_lm_head_stays_in_the_root_unit():
    """0045: the fused forward reads lm_head.weight without calling lm_head. As an FSDP2 unit of its own the head's
    hooks never run: under CPU offload the weight stays on the CPU (the 9B's SFT failed at step 1), and on the GPU its
    gradient is wrong (a 2-GPU check: relative error 1.0; in the root unit, exact)."""
    select = select_fsdp2_wrap_targets()
    untied = Toy(tie=False)
    targets = select(untied, ["Layer"])
    assert untied.lm_head not in targets
    assert untied.model.embed_tokens in targets and all(layer in targets for layer in untied.model.layers)
    tied = Toy(tie=True)  # shared with the embedding: both in the root unit, as before
    assert tied.lm_head not in select(tied, ["Layer"]) and tied.model.embed_tokens not in select(tied, ["Layer"])


def test_request_timing_is_returned_only_when_asked():
    """0047: verl's vLLM server returns each request's engine timestamps and generated tokens as request_timing only
    under rollout.custom.request_timing (a speed run), so an accuracy run's records are unchanged."""
    source = (VERL_SRC / "verl" / "workers" / "rollout" / "vllm_rollout" / "vllm_async_server.py").read_text()
    gate = 'if (self.config.custom or {}).get("request_timing") and final_res.metrics is not None:'
    assert source.count(gate) == 1 and source.count('extra_fields["request_timing"]') == 1
    for key in ("queued_ts", "scheduled_ts", "first_token_ts", "last_token_ts", "num_generation_tokens"):
        assert f'"{key}"' in source.split(gate)[1].split("extract_prompt_logprobs")[0]


class Output:
    """verl's TokenOutput (a pydantic model: each instance its own extra_fields)."""

    def __init__(self, token_ids, stop_reason=None, extra_fields=None, log_probs=None, num_preempted=None):
        self.token_ids, self.log_probs, self.routed_experts = token_ids, log_probs, None
        self.stop_reason, self.num_preempted, self.extra_fields = stop_reason, num_preempted, extra_fields or {}


def resumable_client(attempts):
    """verl's FullyAsyncLLMServerClient, read from the checkout (its module needs Ray), over a server that answers
    with `attempts` in turn: the resume loop each of PEAR's rollout requests goes through."""
    source = (VERL_SRC / "verl" / "workers" / "rollout" / "llm_server.py").read_text()
    classes = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)]
    (node,) = [n for n in classes if n.name == "FullyAsyncLLMServerClient"]
    for method in node.body:
        if isinstance(method, ast.AsyncFunctionDef):
            method.decorator_list = []  # rollout_trace_op: tracing only

    class Server:
        def __init__(self, config, **kwargs):
            self.config = config

        async def generate(self, **kwargs):
            return attempts.pop(0)

    async def no_wait(_):
        pass

    namespace = {
        "LLMServerClient": Server,
        "TokenOutput": Output,
        "normalize_token_ids": list,
        "np": np,
        "asyncio": SimpleNamespace(sleep=no_wait),
        "Any": Any,
        "Optional": Optional,
        "DictConfig": object,
        "ray": SimpleNamespace(actor=SimpleNamespace(ActorHandle=object)),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), "llm_server.py", "exec"), namespace)
    return namespace["FullyAsyncLLMServerClient"](config=SimpleNamespace())


def timing(queued, scheduled, first, last, tokens):
    keys = ("queued_ts", "scheduled_ts", "first_token_ts", "last_token_ts", "num_generation_tokens")
    return dict(zip(keys, (queued, scheduled, first, last, tokens), strict=True))


def generate(attempts):
    return asyncio.run(resumable_client(attempts).generate("r", prompt_ids=[0], sampling_params={"max_tokens": 10}))


def test_request_timing_spans_a_resumed_requests_attempts():
    """0047: a request resumed after an abort is one request to the agent loop, so its timing is the first attempt's
    queued, scheduled and first-token times, the last attempt's last-token time and every attempt's generated tokens.
    verl's resume loop rebuilds the output, and dropped request_timing before: a speed run recorded no engine timing
    (the Modal pilot, Dec 9)."""
    resumed = generate(
        [
            Output([1, 2], "aborted", {"request_timing": timing(1.0, 1.5, 2.0, 3.0, 2)}),
            Output([3, 4, 5], "completed", {"request_timing": timing(4.0, 4.5, 5.0, 6.0, 3)}),
        ]
    )
    assert resumed.token_ids == [1, 2, 3, 4, 5]
    assert resumed.extra_fields["request_timing"] == timing(1.0, 1.5, 2.0, 6.0, 5)
    once = generate([Output([1], "completed", {"request_timing": timing(1.0, 1.5, 2.0, 3.0, 1)})])
    assert once.extra_fields["request_timing"] == timing(1.0, 1.5, 2.0, 3.0, 1)
    assert "request_timing" not in generate([Output([1], "completed")]).extra_fields  # an accuracy run: no timing
