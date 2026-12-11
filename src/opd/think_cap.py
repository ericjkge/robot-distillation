"""Inference-time cap on a turn's reasoning (THINK_CAP=<tokens>, scripts/eval.sh): a turn whose reasoning reaches
THINK_CAP tokens without </think> gets THINK_CAP_TEXT (which closes it) and the model answers from there. Off unless
THINK_CAP is set in the workers' environment. CappedPearAgentLoop is PEAR's agent loop with the cap, for an accuracy
run (configs/agent_loop_capped.yaml); a speed run caps inside its timing (src/opd/speed.py)."""

import os

from pear.agent_loop.agent_loop import PearAgentLoop


def think_capped(server_manager, tokenizer):
    """server_manager behind a ThinkCap if THINK_CAP is set (and positive), else itself."""
    cap = int(os.environ.get("THINK_CAP") or 0)
    return ThinkCap(server_manager, cap, tokenizer) if cap > 0 else server_manager


THINK_CAP_TEXT = (
    "\n\nI have thought about this long enough. I will act now and check the next observation.\n</think>\n\n"
)


class ThinkCap:
    """Forwards everything to the wrapped server manager; its generate stops a turn's reasoning at cap tokens: a turn
    that reaches them without </think> gets THINK_CAP_TEXT's tokens and a second request for the answer (at most cap
    tokens more, within the turn's max_tokens). The turn's tokens are the three parts'; its request timing is the
    first request's queue, scheduling and first token and the second's last, its generated tokens both requests', and
    think_capped marks it."""

    def __init__(self, wrapped, cap: int, tokenizer) -> None:
        self._wrapped, self._cap, self._tokenizer = wrapped, cap, tokenizer
        self._forced = tokenizer.encode(THINK_CAP_TEXT, add_special_tokens=False)

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    async def generate(self, *, prompt_ids, sampling_params, **kwargs):
        max_tokens = sampling_params.get("max_tokens")
        if max_tokens is not None and max_tokens <= self._cap:
            return await self._wrapped.generate(prompt_ids=prompt_ids, sampling_params=sampling_params, **kwargs)
        first = await self._wrapped.generate(
            prompt_ids=prompt_ids, sampling_params={**sampling_params, "max_tokens": self._cap}, **kwargs
        )
        if len(first.token_ids) < self._cap or "</think>" in self._tokenizer.decode(first.token_ids):
            return first
        room = self._cap if max_tokens is None else min(self._cap, max_tokens - self._cap - len(self._forced))
        if room <= 0:
            return first
        second = await self._wrapped.generate(
            prompt_ids=list(prompt_ids) + list(first.token_ids) + self._forced,
            sampling_params={**sampling_params, "max_tokens": room},
            **kwargs,
        )
        timing = dict(first.extra_fields.get("request_timing") or {})
        later = second.extra_fields.get("request_timing") or {}
        if timing and later:
            timing["last_token_ts"] = later.get("last_token_ts")
            timing["num_generation_tokens"] = (timing.get("num_generation_tokens") or 0) + (
                later.get("num_generation_tokens") or 0
            )
        timing["think_capped"] = True
        log_probs = (
            list(first.log_probs) + [0.0] * len(self._forced) + list(second.log_probs)
            if first.log_probs and second.log_probs
            else None
        )
        return first.model_copy(
            update={
                "token_ids": list(first.token_ids) + self._forced + list(second.token_ids),
                "log_probs": log_probs,
                "stop_reason": second.stop_reason,
                "num_preempted": (first.num_preempted or 0) + (second.num_preempted or 0),
                "extra_fields": {**first.extra_fields, "request_timing": timing},
            }
        )


class CappedPearAgentLoop(PearAgentLoop):
    """PearAgentLoop whose turns' reasoning is capped (module docstring)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.server_manager = think_capped(self.server_manager, self.tokenizer)
