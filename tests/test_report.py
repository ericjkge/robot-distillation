"""Step 4's bookkeeping: the episodes an evaluation still has to run (opd.episodes) and its report (opd.report)."""

import json
from datetime import datetime

import pytest
from conftest import PEAR

from opd.episodes import expand, remaining
from opd.report import episodes, full_suite_rate, plot, summary

ENVS = PEAR / "pear" / "envs"


def test_expand_counts_pears_sets():
    sizes = {
        "libero/configs/libero_all.json": 2000,
        "libero_pro/configs/all.json": 10000,
        "libero_plus/configs/all.json": 10030,
    }
    for path, size in sizes.items():
        assert len(expand(json.loads((ENVS / path).read_text())["env"])) == size


def run_dir(path, results, times=(100.0, 110.0, 120.0)):
    """An evaluation run as PEAR leaves it: records, EPISODE_END lines and turn times, one episode per result."""
    (path / "val_dumps").mkdir(parents=True)
    (path / "sim").mkdir()
    records, ends, turns = [], [], []
    for trial, success in enumerate(results):
        env = {"suite": "libero_goal", "task_id": 0, "trial_id": trial}
        episode = {"env": env, "uid": f"e{trial}", "success": success}
        output = "plan a b</think>```json{}```<think>check c</think>```json{}```"
        records.append({"uid": f"r{trial}", "output": output, "extra_fields": {"episode": episode}})
        ends.append(f"WARNING:1970-01-01 00:02:10,000:EPISODE_END {{'uid': 'r{trial}', 'end_reason': 'env'}}")
        turns += [{"uid": f"e{trial}", "time": t} for t in times]
    (path / "val_dumps" / "eval_0.jsonl").write_text("\n".join(map(json.dumps, records)) + "\n{cut off")
    (path / "train.log").write_text("\n".join(ends))
    (path / "sim" / "turns_1.jsonl").write_text("\n".join(map(json.dumps, turns)))
    return path


def test_remaining_shards_and_resumes(tmp_path):
    episode_file = {"env": {"suite": ["libero_goal"], "task_id": "0", "trial_id": "0-3"}}
    run = run_dir(tmp_path / "run", [True, False])  # trials 0 and 1 recorded
    assert [e["trial_id"] for e in remaining(episode_file, run)] == [[2], [3]]
    assert [e["trial_id"] for e in remaining(episode_file, run, "1/2")] == [[3]]


def test_report(tmp_path):
    rows = episodes(run_dir(tmp_path / "a", [True, False, True, True]), count_tokens=lambda text: len(text.split()))
    row = rows[0]
    # from the first turn (100 s) to the end (the log's local time), plus one mean turn for the first generation
    end = datetime(1970, 1, 1, 0, 2, 10).timestamp()
    assert row["seconds"] == (end - 100) * 3 / 2
    assert row["reasoning_tokens"] == 5 and row["end_reason"] == "env"
    episode_file = {"env": {"suite": ["libero_goal"], "task_id": "0", "trial_id": "0-4"}}
    result = summary("a", rows, episode_file, reference=episodes(run_dir(tmp_path / "b", [False] * 4), lambda text: 1))
    assert (
        result["missing"] == 1 and result["success_rate"] == 0.75 and result["by_group"] == {"suite=libero_goal": 0.75}
    )
    assert result["vs_reference_in_se"] > 2
    plot(tmp_path / "plots", {"a": rows})
    assert len(list((tmp_path / "plots").glob("*.png"))) == 4


def test_libero_plus_full_suite_rate_weights_blocks_by_their_size():
    """Each block's rate counts by its share of PEAR's 10,030 episodes, whatever its share of the sample: on the full
    suite it is PEAR's plain mean; on a sample, the size-weighted mean of the blocks' rates; with a block missing,
    none."""
    plus = json.loads(ENVS.joinpath("libero_plus/configs/all.json").read_text())
    blank = dict.fromkeys(["end_reason", "seconds", "tokens", "reasoning_tokens"])
    full = [{"env": e, "success": e["task_id"] % 3 == 0, **blank} for e in expand(plus["env"])]
    result = summary("full", full, plus)
    assert result["missing"] == 0 and result["full_suite_rate"] == result["success_rate"]

    rows, expected = [], 0.0
    for i, block in enumerate(plus["env"]):
        sample = expand(block)[: 4 if i % 2 else 10]  # blocks sampled unevenly
        rows += [{"env": e, "success": k < 1 + i % 4, **blank} for k, e in enumerate(sample)]
        expected += len(expand(block)) * min(1 + i % 4, len(sample)) / len(sample) / 10030
    p, se = full_suite_rate(rows)
    assert p == pytest.approx(expected) and 0 < se < 0.1
    assert summary("plus", rows, plus)["full_suite_rate"] == round(p, 4)
    assert full_suite_rate([r for r in rows if r["env"]["category"] != "noise"]) is None


def test_report_refuses_episodes_outside_the_episode_file():
    """A run directory holds one evaluation: an episode of another set (another benchmark, initial state or variant)
    is refused, not averaged in."""
    episode_file = {"env": {"suite": ["libero_goal"], "task_id": "0", "trial_id": [0, 5]}}
    row = {"env": {"suite": "libero_goal", "task_id": 0, "trial_id": 0}, "success": True}
    for other in ({**row["env"], "trial_id": 1}, {**row["env"], "perturbation": "lan"}):
        with pytest.raises(AssertionError, match="1 episodes outside the episode file"):
            summary("mixed", [row, {**row, "env": other}], episode_file)
