"""Step 4's speed run: the timed agent loop (src/opd/speed.py) and its report (opd.report speed)."""

import asyncio
import importlib
import itertools
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

from opd.report import speed_episodes, speed_setup, speed_summary

ENV = {"suite": "libero_goal", "task_id": 3, "trial_id": 0}


class FakePearAgentLoop:
    """PEAR's loop as the timed loop sees it: it opens the episode, generates a round, steps the action, and so on;
    rounds - 1 actions are stepped (the last round's answer ends the episode, as a parse failure or the budget does)."""

    def __init__(self, server_manager, tools, rounds):
        self.server_manager, self.tools, self.rounds, self.tokenizer = server_manager, tools, rounds, None

    async def run(self, sampling_params, **kwargs):
        self.tool = self.tools["libero"]
        self.episode = SimpleNamespace(uid="u1", env_args=ENV, num_chunks=0, success=False)
        await self.tool.open(self.episode)
        for n in range(self.rounds):
            await self._handle_generating_state(None, sampling_params)
            if n < self.rounds - 1:
                await self.tool.step(self.episode, {})
                self.episode.num_chunks += 1
        self.end_reason = SimpleNamespace(value="budget")
        return "output"

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        await self.server_manager.generate(request_id="r")


def timed_loop(tmp_path, rounds=3):
    """The timed loop on the fake base, with a clock that ticks 1 s per reading."""
    modules = {
        "pear.agent_loop.agent_loop": ModuleType("pear.agent_loop.agent_loop"),
        "pear.utils.file_utils": ModuleType("pear.utils.file_utils"),
    }
    modules["pear.agent_loop.agent_loop"].PearAgentLoop = FakePearAgentLoop
    modules["pear.utils.file_utils"].append_line = lambda path, line: open(path, "a").write(line + "\n")
    with mock.patch.dict(sys.modules, modules):
        sys.modules.pop("opd.speed", None)
        speed = importlib.import_module("opd.speed")
    timing = {"queued_ts": 10.0, "scheduled_ts": 10.5, "first_token_ts": 12.0, "last_token_ts": 20.0}
    output = SimpleNamespace(extra_fields={"request_timing": {**timing, "num_generation_tokens": 101}})

    async def generate(**kwargs):
        return output

    async def env_call(*args):
        return "observation", {}

    server = SimpleNamespace(generate=generate)
    tool = SimpleNamespace(open=env_call, step=env_call, close=env_call, config={})
    clock = itertools.count(1000.0)
    with mock.patch.object(speed.time, "time", lambda: next(clock)):
        loop = speed.TimedPearAgentLoop(server, {"libero": tool}, rounds)
        with mock.patch.dict("os.environ", {"PEAR_LOG_DIR": str(tmp_path)}):
            asyncio.run(loop.run({}))
    return [json.loads(line) for path in tmp_path.glob("speed_*.jsonl") for line in path.read_text().splitlines()]


def test_the_timed_loop_writes_each_round_and_the_episode(tmp_path):
    """Each round's line carries the request's wall clock and engine timing and the environment call before it (the
    opening, then each step); the episode's line its wall clock from before the opening to its end."""
    *rounds, episode = timed_loop(tmp_path)
    assert [r["round"] for r in rounds] == [0, 1, 2] and all(r["uid"] == "u1" and r["env"] == ENV for r in rounds)
    assert all(r["end"] - r["start"] == 1 and r["num_generation_tokens"] == 101 for r in rounds)
    assert all(r["env_seconds"] == 1 for r in rounds)  # the opening's, then each step's (1 s on the test's clock)
    assert episode["episode_start"] == 1000 and episode["episode_end"] > rounds[-1]["end"]
    assert episode["env_seconds"] == 0 and episode["end_reason"] == "budget"  # no step after the last round


def speed_run(path, episodes, setup=None):
    """A speed run's logs as the timed loop and PEAR leave them: per episode (uid, env, rounds, success, end reason)
    its round lines, each 101 tokens (2 s prefill, 8 s decode, 1 s simulator), its text and its end line."""
    (path / "sim").mkdir(parents=True)
    lines, turns = [], []
    for uid, env, rounds, success, end_reason in episodes:
        for n in range(rounds):
            start = 100.0 * n
            timing = {"queued_ts": 1.0, "scheduled_ts": 1.0, "first_token_ts": 3.0, "last_token_ts": 11.0}
            lines.append({"uid": uid, "env": env, "round": n, "env_seconds": 1.0, "start": start, "end": start + 10.5})
            lines[-1].update(timing, num_generation_tokens=101)
            turns.append({"uid": uid, "turn": n, "text": "a b c</think>```json{}```"})
        end = {"episode_start": 0.0, "episode_end": 100.0 * rounds, "env_seconds": 0.0}
        lines.append({"uid": uid, "env": env, **end, "success": success, "end_reason": end_reason})
    (path / "sim" / "speed_1.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n{cut off")
    (path / "sim" / "turns_1.jsonl").write_text("\n".join(map(json.dumps, turns)))
    (path / "speed.json").write_text(json.dumps(setup or SETUP))
    return path


SETUP = {"gpu": "generic", "gpu_name": "NVIDIA H200", "cpu_name": "AMD EPYC 9454 48-Core Processor", "tp": 1}
EPISODE_FILE = {"env": {"suite": ["libero_goal"], "task_id": "0-1", "trial_id": [0, 25]}}


def env(task, trial):
    return {"suite": "libero_goal", "task_id": task, "trial_id": trial}


def words(text):
    return len(text.split())


def test_speed_report(tmp_path):
    run = speed_run(
        tmp_path / "student",
        [
            ("a", env(0, 0), 2, True, "env"),
            ("b", env(0, 25), 4, False, "budget"),  # an episode that hit the budget
            ("c", env(1, 0), 1, True, "env"),
            ("a2", env(0, 0), 3, False, "env"),  # a requeued copy of the first: counted once, at its first completion
        ],
    )
    rows = speed_episodes(run, words)
    assert sorted(r["rounds"] for r in rows) == [1, 2, 4]
    first = next(r for r in rows if r["env"] == env(0, 0))
    assert first["success"] and first["seconds"] == 200 and first["tokens"] == 202 and first["decode_tokens"] == 200
    assert first["reasoning_tokens"] == 6 and first["answer_tokens"] == 196  # "a b c" per round, the rest answer
    result = speed_summary("student", rows, EPISODE_FILE, speed_setup(run))
    assert result["missing"] == 1 and result["episodes"] == 3 and result["success_rate"] == 0.6667
    assert result["end_reasons"] == {"env": 2, "budget": 1} and result["untimed_rounds"] == 0
    assert result["decode_tokens_per_second"] == pytest.approx(100 / 8)
    per_round = result["per_round"]
    assert (per_round["prefill_seconds"], per_round["decode_seconds"], per_round["env_seconds"]) == (2, 8, 1)
    assert per_round["queue_seconds"] == 0 and per_round["generation_seconds"] == 10.5 and per_round["tokens"] == 101
    assert result["per_episode"]["rounds"] == {"mean": 7 / 3, "median": 2, "p90": 4}
    assert result["per_episode"]["seconds"]["median"] == 200 and result["gpu_name"] == "NVIDIA H200"


def test_speed_report_keeps_an_untimed_round_out_of_the_phases(tmp_path):
    """A round without engine timing (request_timing missing) counts as untimed: the episode's phases and decode
    speed are left out of their means, its wall clock and tokens are not."""
    run = speed_run(tmp_path / "run", [("a", env(0, 0), 2, True, "env"), ("b", env(1, 0), 1, True, "env")])
    log = run / "sim" / "speed_1.jsonl"
    lines = [json.loads(line) for line in log.read_text().splitlines()[:-1]]
    for ts in ("queued_ts", "scheduled_ts", "first_token_ts", "last_token_ts", "num_generation_tokens"):
        lines[0].pop(ts)
    log.write_text("\n".join(map(json.dumps, lines)))
    rows = {r["env"]["task_id"]: r for r in speed_episodes(run, words)}
    assert rows[0]["untimed_rounds"] == 1 and rows[0]["decode_seconds"] is None and rows[0]["seconds"] == 200
    assert rows[0]["tokens"] == 101 + words("a b c</think>```json{}```")  # the untimed round's tokens from its text
    result = speed_summary("run", list(rows.values()), EPISODE_FILE, speed_setup(run))
    assert result["untimed_rounds"] == 1 and result["per_round"]["decode_seconds"] == 8  # episode b's only
    assert result["decode_tokens_per_second"] == pytest.approx(100 / 8)


def test_speed_report_compares_runs_on_the_same_gpu_only(tmp_path):
    """--vs: the ratios to another speed run, whose tensor parallelism may differ (each model's own) but not its GPU,
    profile or CPU; an episode outside the episode file is refused."""
    episodes = [("a", env(0, 0), 2, True, "env")]
    teacher = speed_run(tmp_path / "teacher", episodes, {**SETUP, "tp": 2})
    student = speed_run(tmp_path / "student", episodes)
    reference = speed_summary("teacher", speed_episodes(teacher, words), EPISODE_FILE, speed_setup(teacher))
    result = speed_summary("student", speed_episodes(student, words), EPISODE_FILE, speed_setup(student), reference)
    assert result["vs_reference"] == {"seconds_per_episode": 1.0, "decode_tokens_per_second": 1.0}
    other = speed_run(tmp_path / "a100", episodes, {"gpu": "generic", "gpu_name": "NVIDIA A100-SXM4-80GB", "tp": 1})
    with pytest.raises(AssertionError, match="another GPU, profile or CPU"):
        speed_summary("a100", speed_episodes(other, words), EPISODE_FILE, speed_setup(other), reference)
    # the same GPU on another machine type: Cannon's gpu_h200 machines are Intel, seas_gpu's AMD
    intel = speed_run(tmp_path / "intel", episodes, {**SETUP, "cpu_name": "Intel(R) Xeon(R) Platinum 8480+"})
    with pytest.raises(AssertionError, match="cpu_name"):
        speed_summary("intel", speed_episodes(intel, words), EPISODE_FILE, speed_setup(intel), reference)
    outside = speed_run(tmp_path / "outside", [("x", env(5, 0), 1, True, "env")])
    with pytest.raises(AssertionError, match="1 episodes outside the episode file"):
        speed_summary("outside", speed_episodes(outside, words), EPISODE_FILE, speed_setup(outside))
    (student / "sub").mkdir()
    (student / "sub" / "speed.json").write_text(json.dumps({"gpu": "generic", "gpu_name": "x", "tp": 1}))
    with pytest.raises(AssertionError, match="2 speed setups"):
        speed_setup(student)


def think_cap_module():
    modules = {"pear.agent_loop.agent_loop": ModuleType("pear.agent_loop.agent_loop")}
    modules["pear.agent_loop.agent_loop"].PearAgentLoop = FakePearAgentLoop
    with mock.patch.dict(sys.modules, modules):
        sys.modules.pop("opd.think_cap", None)
        return importlib.import_module("opd.think_cap")


class Output(SimpleNamespace):
    def model_copy(self, update):
        return Output(**{**vars(self), **update})


class CharTokenizer:
    """One token per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def capped(answers, cap=10, max_tokens=1000):
    """ThinkCap over a server that answers each request with the next of answers (cut at its max_tokens)."""
    speed, tokenizer, requests = think_cap_module(), CharTokenizer(), []

    async def generate(*, prompt_ids, sampling_params, **kwargs):
        text = answers[len(requests)][: sampling_params["max_tokens"]]
        requests.append((tokenizer.decode(prompt_ids), sampling_params["max_tokens"]))
        n = len(text)
        timing = {"queued_ts": 1.0 * len(requests), "last_token_ts": 10.0 * len(requests), "num_generation_tokens": n}
        return Output(
            token_ids=tokenizer.encode(text),
            log_probs=None,
            stop_reason="completed",
            num_preempted=0,
            extra_fields={"request_timing": timing},
        )

    server = speed.ThinkCap(SimpleNamespace(generate=generate), cap, tokenizer)
    output = asyncio.run(server.generate(prompt_ids=tokenizer.encode("P"), sampling_params={"max_tokens": max_tokens}))
    return speed, tokenizer.decode(output.token_ids), output.extra_fields["request_timing"], requests


def test_think_cap_leaves_a_turn_that_closes_its_reasoning_in_time():
    _, text, timing, requests = capped(["abc</think>{}"], cap=20)
    assert text == "abc</think>{}" and len(requests) == 1 and "think_capped" not in timing


def test_think_cap_closes_a_long_reasoning_and_asks_for_the_answer():
    speed, text, timing, requests = capped(["x" * 50, "{}"], cap=10)
    assert text == "x" * 10 + speed.THINK_CAP_TEXT + "{}"
    assert requests[0] == ("P", 10) and requests[1] == ("P" + "x" * 10 + speed.THINK_CAP_TEXT, 10)
    assert timing["think_capped"] and timing["queued_ts"] == 1.0 and timing["last_token_ts"] == 20.0
    assert timing["num_generation_tokens"] == 12  # both requests' generated tokens, not the appended ones


def test_think_cap_is_off_when_the_turn_may_not_exceed_it():
    _, text, _, requests = capped(["x" * 50], cap=10, max_tokens=8)
    assert text == "x" * 8 and requests == [("P", 8)]


def test_think_cap_is_off_without_the_setting():
    think_cap, server = think_cap_module(), object()
    with mock.patch.dict("os.environ", {"THINK_CAP": ""}):
        assert think_cap.think_capped(server, CharTokenizer()) is server
    with mock.patch.dict("os.environ", {"THINK_CAP": "16384"}):
        assert isinstance(think_cap.think_capped(server, CharTokenizer()), think_cap.ThinkCap)
