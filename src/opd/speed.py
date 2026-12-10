"""Step 4's speed run: PEAR's agent loop, timed. Per round (one generation of the model) it writes one JSON line to
$PEAR_LOG_DIR/speed_<pid>.jsonl: the episode's uid and env args, the round, the request's wall-clock start and end, its
vLLM engine timestamps and generated tokens (patch 0047's request_timing: queued, scheduled, first and last token) and
the simulator time of the environment call that produced the round's observation (the episode's opening, else the
previous action's step); at the episode's end one line more: its wall-clock start (before the opening) and end, the
last step's simulator time, success and end reason. The model's behaviour is PEAR's: only clocks are read. Selected by
scripts/eval.sh with SPEED=1 (configs/agent_loop_speed.yaml)."""

import json
import os
import time

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.utils.file_utils import append_line


class Timed:
    """Forwards everything to the wrapped object, timing the coroutine methods named in timed: on_call(name, start,
    end, result) after each call."""

    def __init__(self, wrapped, timed: tuple[str, ...], on_call) -> None:
        self._wrapped, self._timed, self._on_call = wrapped, timed, on_call

    def __getattr__(self, name):
        attribute = getattr(self._wrapped, name)
        if name not in self._timed:
            return attribute

        async def call(*args, **kwargs):
            start = time.time()
            result = await attribute(*args, **kwargs)
            self._on_call(name, start, time.time(), result)
            return result

        return call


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


class TimedPearAgentLoop(PearAgentLoop):
    """PearAgentLoop whose generations and environment calls are timed (module docstring); one instance per
    trajectory, so the proxies are this trajectory's own."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if int(os.environ.get("THINK_CAP") or 0) > 0:  # inside the timing: a capped turn is timed as one round
            self.server_manager = ThinkCap(self.server_manager, int(os.environ["THINK_CAP"]), self.tokenizer)
        self.server_manager = Timed(self.server_manager, ("generate",), self._timed)
        self.tools = {name: Timed(tool, ("open", "step"), self._timed) for name, tool in self.tools.items()}
        self.episode_start = None  # wall clock before the episode's opening (a restart opens a new episode)
        self.env_seconds = 0.0  # the latest environment call's
        self.generation = None  # the latest request's start, end and engine timing

    def _timed(self, name: str, start: float, end: float, result) -> None:
        if name == "generate":
            self.generation = {"start": start, "end": end, **(result.extra_fields.get("request_timing") or {})}
        else:
            self.episode_start = start if name == "open" else self.episode_start
            self.env_seconds = end - start

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination: bool = False):
        env_seconds, self.env_seconds = self.env_seconds, 0.0  # the call that produced this round's observation
        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)
        self._write({"round": self.episode.num_chunks, "env_seconds": env_seconds, **self.generation})
        return state

    async def run(self, sampling_params, **kwargs):
        output = await super().run(sampling_params, **kwargs)
        self._write(
            {
                "episode_start": self.episode_start,
                "episode_end": time.time(),
                "env_seconds": self.env_seconds,  # the last step's, after the last round (0 if the episode ended there)
                "success": self.episode.success,
                "end_reason": self.end_reason.value,
            }
        )
        return output

    def _write(self, fields: dict) -> None:
        record = {"uid": self.episode.uid, "env": self.episode.env_args, **fields}
        append_line(os.path.join(os.environ["PEAR_LOG_DIR"], f"speed_{os.getpid()}.jsonl"), json.dumps(record))
