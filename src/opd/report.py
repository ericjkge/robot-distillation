"""Step 4's report: per-episode success, time and tokens of evaluated models, their success rates as PEAR reports them,
and the main plots.

    python -m opd.report summary <run dir> --episodes <episode file> [--vs <run dir>] --tokenizer <model dir>
        writes <run dir>/episodes.jsonl (one row per episode) and prints one JSON line: the success rate (PEAR's mean
        over the episodes) with its binomial SE, per suite, perturbation or category, and the mean time and tokens per
        episode; with --vs, the difference in success rate from another run in SEs. For LIBERO-Plus, also the full
        suite's success rate estimated from the subset (full_suite_rate). It refuses a run with an episode outside the
        episode file and counts those of it not yet recorded (missing): report a score only when none is.
    python -m opd.report speed <run dir> --episodes <episode file> [--vs <run dir>] --tokenizer <model dir>
        a speed run's report (scripts/eval.sh SPEED=1, src/opd/speed.py): writes <run dir>/speed_episodes.jsonl and
        prints one JSON line: success, end reasons, tokens, seconds, rounds and reasoning tokens per episode (mean,
        median, 90th percentile), per round the tokens (reasoning, answer) and seconds (the request's wall clock;
        queue; prefill: scheduled to first token; decode: first to last token; simulator), and decode speed (tokens
        after the first over decode seconds); with --vs, the ratios to another speed run, which must have run on the
        same GPU and profile.
    python -m opd.report plot <out dir> <run dir> [<run dir> ...]
        success rate against mean time and against mean reasoning tokens per episode, one point per run, and each run's
        distributions of both, successes and failures apart (matplotlib).

A run directory is everything one model's evaluation wrote, in any layout below it (shards, requeued attempts): the
records (val_dumps/), train.log and sim/turns_*.jsonl. Time per episode runs from the model's first turn to the
episode's end (train.log's EPISODE_END), plus one mean turn for the first turn's generation, which no log marks the
start of. Tokens are the episode's generated text (every turn's reasoning and answer); reasoning tokens those inside
<think> ... </think>."""

import argparse
import ast
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from opd.episodes import expand, recorded, values

END = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}):EPISODE_END (\{.*\})")
THINK = re.compile(r"(?:^|<think>)(.*?)</think>", re.S)
PLUS_ALL = Path(__file__).resolve().parents[2] / "third_party/pear/pear/envs/libero_plus/configs/all.json"


def episodes(run_dir: Path, count_tokens) -> list[dict]:
    """One row per episode: its env, success, end reason, seconds, tokens and reasoning tokens."""
    ends, turns = {}, defaultdict(list)
    for log in run_dir.glob("**/train.log"):
        for match in END.finditer(log.read_text(errors="replace")):
            end = ast.literal_eval(match[2])
            ends[end["uid"]] = datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S,%f").timestamp(), end["end_reason"]
    for log in run_dir.glob("**/sim/turns_*.jsonl"):
        for turn in map(json.loads, log.read_text().splitlines()):
            turns[turn["uid"]].append(turn["time"])
    rows = {}
    for record in recorded(run_dir):
        episode = record["extra_fields"]["episode"]
        end, end_reason = ends.get(record["uid"], (None, None))
        first = min(turns.get(episode["uid"], [math.inf]))
        n = len(turns.get(episode["uid"], []))
        rows[json.dumps(episode["env"], sort_keys=True)] = {  # an episode recorded twice counts once
            "env": episode["env"],
            "success": bool(episode["success"]),
            "end_reason": end_reason,
            "seconds": (end - first) * n / max(n - 1, 1) if end and n else None,
            "tokens": count_tokens(record["output"]),
            "reasoning_tokens": count_tokens("\n".join(THINK.findall(record["output"]))),
        }
    return list(rows.values())


def rate(rows: list[dict]) -> tuple[float, float]:
    """PEAR's success rate (pear/eval/embodied.py: the mean over the episodes) and its binomial SE."""
    p = sum(row["success"] for row in rows) / len(rows)
    return p, math.sqrt(p * (1 - p) / len(rows))


def full_suite_rate(rows: list[dict]) -> tuple[float, float] | None:
    """LIBERO-Plus's success rate over PEAR's 10,030 episodes, estimated from a sample of each of its 28 blocks (suite
    x category, the rows of all.json): the blocks' rates weighted by their sizes, unbiased for a random sample within
    each block, and its SE. None unless every block is sampled."""
    sizes = {
        (e["suite"][0], e["category"][0]): len(values(e["task_id"])) for e in json.loads(PLUS_ALL.read_text())["env"]
    }
    blocks = defaultdict(list)
    for row in rows:
        blocks[row["env"]["suite"], row["env"]["category"]].append(row["success"])
    if set(blocks) != set(sizes):
        return None
    total = sum(sizes.values())
    rates = {block: sum(s) / len(s) for block, s in blocks.items()}
    p = sum(sizes[b] * rates[b] for b in blocks) / total
    se = math.sqrt(sum((sizes[b] / total) ** 2 * rates[b] * (1 - rates[b]) / len(blocks[b]) for b in blocks))
    return p, se


def mean(rows: list[dict], field: str) -> float | None:
    values = [row[field] for row in rows if row[field] is not None]
    return sum(values) / len(values) if values else None


def key(env: dict) -> tuple:
    return tuple(sorted((field, str(value)) for field, value in env.items()))


def missing(name: str, rows: list[dict], episode_file: dict) -> int:
    """The episodes of the episode file not yet recorded; an episode outside it is refused."""
    intended, done = {key(e) for e in expand(episode_file["env"])}, {key(row["env"]) for row in rows}
    assert done <= intended, f"{name}: {len(done - intended)} episodes outside the episode file"
    return len(intended - done)


def summary(name: str, rows: list[dict], episode_file: dict, reference: list[dict] | None = None) -> dict:
    """The run's scores over its episode file's episodes; missing: those not yet recorded."""
    groups = defaultdict(list)  # suite; LIBERO-Pro's perturbation, LIBERO-Plus's category
    for row in rows:
        for field, value in row["env"].items():
            if field not in ("task_id", "trial_id"):
                groups[f"{field}={value}"].append(row)
    p, se = rate(rows)
    out = {
        "run": name,
        "episodes": len(rows),
        "missing": missing(name, rows, episode_file),
        "success_rate": round(p, 4),
        "se": round(se, 4),
        "by_group": {group: round(rate(members)[0], 4) for group, members in sorted(groups.items())},
        **{f"mean_{field}": mean(rows, field) for field in ("seconds", "tokens", "reasoning_tokens")},
        "end_reasons": dict(Counter(row["end_reason"] for row in rows)),
    }
    if "category" in rows[0]["env"] and (estimate := full_suite_rate(rows)):
        out["full_suite_rate"], out["full_suite_se"] = round(estimate[0], 4), round(estimate[1], 4)
    if reference:
        q, se_q = rate(reference)
        out["vs_reference_in_se"] = round((p - q) / math.hypot(se, se_q), 2) if se or se_q else None
    return out


def jsonl(paths) -> list[dict]:
    """The lines of JSON-lines files; a line cut off by a preemption is skipped."""
    lines = []
    for path in paths:
        for line in path.read_text().splitlines():
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return lines


TIMESTAMPS = ("queued_ts", "scheduled_ts", "first_token_ts", "last_token_ts")
ROUND_FIELDS = ("tokens", "reasoning_tokens", "answer_tokens", "generation_seconds", "queue_seconds", "prefill_seconds")
ROUND_FIELDS += ("decode_seconds", "decode_tokens", "env_seconds")


def speed_round(line: dict, text: str | None, count_tokens) -> dict:
    """A round's tokens and seconds: the engine's for its tokens and phases (None when the request carried no
    timing; vLLM leaves an unset timestamp at 0), its text's (turns_*.jsonl) for the reasoning; the answer is the
    rest."""
    timed = all(line.get(ts) for ts in TIMESTAMPS)
    tokens = line.get("num_generation_tokens") or (count_tokens(text) if text is not None else None)
    reasoning = count_tokens("\n".join(THINK.findall(text))) if text is not None else None
    queued, scheduled, first, last = (line.get(ts) for ts in TIMESTAMPS)
    return {
        "tokens": tokens,
        "reasoning_tokens": reasoning,
        "answer_tokens": tokens - reasoning if tokens is not None and reasoning is not None else None,
        "generation_seconds": line["end"] - line["start"],  # the request's wall clock, as the agent loop waited for it
        "queue_seconds": scheduled - queued if timed else None,
        "prefill_seconds": first - scheduled if timed else None,
        "decode_seconds": last - first if timed else None,
        "decode_tokens": tokens - 1 if timed else None,
        "env_seconds": line["env_seconds"],
    }


def speed_episodes(run_dir: Path, count_tokens) -> list[dict]:
    """One row per episode of a speed run (src/opd/speed.py's lines in sim/): its env, success, end reason, seconds
    (wall clock, opening to end), rounds and its rounds' sums; a field is None if a round lacks it. A requeued
    episode counts once, at its first completion; the rounds of a run lost to a restart, which never ended, none."""
    lines = jsonl(sorted(run_dir.glob("**/sim/speed_*.jsonl")))
    texts = {(t["uid"], t["turn"]): t["text"] for t in jsonl(sorted(run_dir.glob("**/sim/turns_*.jsonl")))}
    rounds = defaultdict(dict)
    for line in lines:
        if "round" in line:
            rounds[line["uid"]][line["round"]] = line
    ends = {}
    for end in sorted((line for line in lines if "episode_end" in line), key=lambda line: line["episode_end"]):
        ends.setdefault(json.dumps(end["env"], sort_keys=True), end)
    rows = []
    for end in ends.values():
        uid = end["uid"]
        per_round = [speed_round(r, texts.get((uid, n)), count_tokens) for n, r in sorted(rounds[uid].items())]
        sums = {
            field: None if any(r[field] is None for r in per_round) else sum(r[field] for r in per_round)
            for field in ROUND_FIELDS
        }
        sums["env_seconds"] += end["env_seconds"]  # the last action's step, after the last round
        rows.append(
            {
                "env": end["env"],
                "success": bool(end["success"]),
                "end_reason": end["end_reason"],
                "seconds": end["episode_end"] - end["episode_start"],
                "rounds": len(per_round),
                "untimed_rounds": sum(r["decode_seconds"] is None for r in per_round),
                **sums,
            }
        )
    return rows


def spread(values: list[float]) -> dict:
    """Mean, median and 90th percentile (nearest rank) of per-episode values."""
    ordered = sorted(values)
    return {
        "mean": sum(ordered) / len(ordered),
        "median": (ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) / 2,
        "p90": ordered[math.ceil(0.9 * len(ordered)) - 1],
    }


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    return numerator / denominator if numerator is not None and denominator else None


def speed_summary(name: str, rows: list[dict], episode_file: dict, setup: dict, reference: dict | None = None) -> dict:
    """A speed run's summary (module docstring); setup: what its times depend on (scripts/eval.sh's speed.json). A
    per-round mean and the decode speed are over the episodes whose rounds all carry the field."""

    def per_round(field: str, over: str = "rounds") -> float | None:
        kept = [row for row in rows if row[field] is not None and row[over] is not None]
        return ratio(sum(row[field] for row in kept), sum(row[over] for row in kept))

    out = {
        "run": name,
        **setup,
        "episodes": len(rows),
        "missing": missing(name, rows, episode_file),
        "success_rate": round(rate(rows)[0], 4),
        "end_reasons": dict(Counter(row["end_reason"] for row in rows)),
        "untimed_rounds": sum(row["untimed_rounds"] for row in rows),
        "per_episode": {
            field: spread([row[field] for row in rows if row[field] is not None])
            for field in ("seconds", "tokens", "reasoning_tokens", "rounds")
            if any(row[field] is not None for row in rows)
        },
        "per_round": {field: per_round(field) for field in ROUND_FIELDS if field != "decode_tokens"},
        "decode_tokens_per_second": per_round("decode_tokens", over="decode_seconds"),
    }
    if reference:
        # the GPU, its profile and the CPU (the simulators') must match; the tensor parallelism is each model's own
        # (SPEED_TP); a run timed before speed.json named its CPU has none, and compares only with another such run
        differ = {
            k: (setup.get(k), reference.get(k))
            for k in ("gpu", "gpu_name", "cpu_name")
            if setup.get(k) != reference.get(k)
        }
        assert not differ, f"{name}: timed on another GPU, profile or CPU than the reference: {differ}"
        out["vs_reference"] = {
            "seconds_per_episode": ratio(
                out["per_episode"]["seconds"]["mean"], reference["per_episode"]["seconds"]["mean"]
            ),
            "decode_tokens_per_second": ratio(out["decode_tokens_per_second"], reference["decode_tokens_per_second"]),
        }
    return out


def speed_setup(run_dir: Path) -> dict:
    """What a speed run's times depend on (scripts/eval.sh's speed.json): every launch of the run must agree."""
    setups = {path.read_text() for path in run_dir.glob("**/speed.json")}
    assert len(setups) == 1, f"{run_dir}: {len(setups)} speed setups (speed.json), not one"
    return json.loads(setups.pop())


def plot(out: Path, runs: dict[str, list[dict]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    for field, label in (("seconds", "time per episode (s)"), ("reasoning_tokens", "reasoning tokens per episode")):
        fig, ax = plt.subplots(figsize=(5, 4))
        for name, rows in runs.items():
            p, se = rate(rows)
            ax.errorbar(mean(rows, field), p, yerr=se, fmt="o", capsize=3)
            ax.annotate(name, (mean(rows, field), p), textcoords="offset points", xytext=(5, 5))
        ax.set(xlabel=f"mean {label}", ylabel="success rate")
        fig.tight_layout()
        fig.savefig(out / f"success_vs_{field}.png", dpi=150)

        fig, ax = plt.subplots(figsize=(max(5, 1.5 * len(runs)), 4))
        for i, rows in enumerate(runs.values()):
            for offset, success, color in ((-0.2, True, "tab:green"), (0.2, False, "tab:red")):
                values = [r[field] for r in rows if r["success"] == success and r[field] is not None]
                if values:
                    for body in ax.violinplot(values, positions=[i + offset], widths=0.35, showmedians=True)["bodies"]:
                        body.set_facecolor(color)
        ax.set_xticks(range(len(runs)), list(runs))
        ax.set(ylabel=label, title="successes (green), failures (red)")
        fig.tight_layout()
        fig.savefig(out / f"distribution_{field}.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    summary_parser = commands.add_parser("summary")
    summary_parser.add_argument("run_dir", type=Path)
    summary_parser.add_argument("--episodes", type=Path, required=True, help="the episode file the run evaluated")
    summary_parser.add_argument("--vs", type=Path)
    # a model directory: the teacher and the students share a tokenizer
    summary_parser.add_argument("--tokenizer", required=True)
    speed_parser = commands.add_parser("speed")
    speed_parser.add_argument("run_dir", type=Path)
    speed_parser.add_argument("--episodes", type=Path, required=True, help="the episode file the run evaluated")
    speed_parser.add_argument("--vs", type=Path)
    speed_parser.add_argument("--tokenizer", required=True)
    plot_parser = commands.add_parser("plot")
    plot_parser.add_argument("out", type=Path)
    plot_parser.add_argument("run_dirs", type=Path, nargs="+")
    args = parser.parse_args()

    if args.command == "plot":
        runs = {d.name: list(map(json.loads, (d / "episodes.jsonl").read_text().splitlines())) for d in args.run_dirs}
        plot(args.out, runs)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        count = lambda text: len(tokenizer.encode(text))  # noqa: E731
        episode_file = json.loads(args.episodes.read_text())
        if args.command == "summary":
            rows = episodes(args.run_dir, count)
            reference = episodes(args.vs, count) if args.vs else None
            result = summary(args.run_dir.name, rows, episode_file, reference)
            out = "episodes.jsonl"
        else:
            setup = speed_setup(args.run_dir)
            reference = (
                speed_summary(args.vs.name, speed_episodes(args.vs, count), episode_file, speed_setup(args.vs))
                if args.vs
                else None
            )
            rows = speed_episodes(args.run_dir, count)
            result = speed_summary(args.run_dir.name, rows, episode_file, setup, reference)
            out = "speed_episodes.jsonl"
        (args.run_dir / out).write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(json.dumps(result))
