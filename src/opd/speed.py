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

from opd.think_cap import think_capped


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


class TimedPearAgentLoop(PearAgentLoop):
    """PearAgentLoop whose generations and environment calls are timed (module docstring); one instance per
    trajectory, so the proxies are this trajectory's own."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.server_manager = think_capped(self.server_manager, self.tokenizer)  # inside the timing: one round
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
