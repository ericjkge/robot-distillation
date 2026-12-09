"""Our evaluation is PEAR's: on the same episodes, scripts/eval.sh composes, key for key, the config of PEAR's own
recipe (examples/eval/eval_libero.sh, the protocol of the paper's Table 2: LIBERO's 2,000 episodes, one rollout each,
xhigh effort, a 256k-token budget; eval_libero_pro.sh for LIBERO-Pro, Table 3; eval_libero_plus.sh for LIBERO-Plus).
The only differences allowed are the hardware's (configs/hardware/generic.sh: kernels and caches, not the protocol),
the absolute paths of the same files, and this repository on the workers' path. By default it runs a fixed subset of
those episodes, the same for every model (configs/episodes/libero_every5.json, libero_pro_every20.json,
libero_plus_every20.json)."""

import ast
import importlib.util
import json
import os
import random
import stat
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from conftest import PEAR, ROOT
from omegaconf import OmegaConf
from test_configs import compose_step
from test_scripts import CLUSTER, MODELS

from opd.episodes import expand

TEACHER = {"MODEL_FILE": MODELS / "teacher.sh", "MODEL": "/models/teacher"}
STUDENT = {"MODEL_FILE": MODELS / "qwen3_5_9b.sh", "MODEL": "/models/student"}
# the stand-in interpreter for PEAR's recipe: it records the evaluation's launch only (the recipe also starts its
# progress panel with python -m)
STUB_PYTHON = """#!/usr/bin/env bash
if [ "$1" = -m ] && [ "$2" = pear.eval.embodied ]; then shift 2; printf '%s\\0' "$@" > "$OPD_CAPTURE"; exit 0; fi
if [ "$1" = -m ]; then exit 0; fi
exec {python} "$@"
"""
# what the hardware profile replaces (configs/hardware/generic.sh), and run-specific values
HARDWARE = {
    "actor_rollout_ref.actor.fsdp_config.offload_policy",
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload",
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload_step",
    "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size",
    "actor_rollout_ref.actor.fsdp_config.fsdp_size",
    "actor_rollout_ref.actor.fsdp_config.use_gpu_backend",
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu",
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu",
    "actor_rollout_ref.model.override_config.attn_implementation",
    "actor_rollout_ref.rollout.kernels",
    "actor_rollout_ref.rollout.custom.lmcache",
    "actor_rollout_ref.rollout.n_gpus_per_node",
    "actor_rollout_ref.rollout.tensor_model_parallel_size",
}
RUN_SPECIFIC = {"chat_template_file"}
# what decides the episodes, the prompts, the sampling and the score: identical, whatever the hardware
PROTOCOL = [
    "data.train_files",
    "data.val_files",
    "data.max_prompt_length",
    "data.max_response_length",
    "data.train_batch_size",
    "data.apply_chat_template_kwargs",
    "data.image_patch_size",
    "data.pixel_dtype",
    "actor_rollout_ref.rollout.n",
    "actor_rollout_ref.rollout.temperature",
    "actor_rollout_ref.rollout.top_p",
    "actor_rollout_ref.rollout.top_k",
    "actor_rollout_ref.rollout.max_model_len",
    "actor_rollout_ref.rollout.limit_images",
    "actor_rollout_ref.rollout.dtype",
    "actor_rollout_ref.rollout.fp32_modules",
    "actor_rollout_ref.rollout.engine_kwargs",
    "actor_rollout_ref.rollout.multi_turn",
    "actor_rollout_ref.rollout.agent",
    "trainer.total_training_steps",
    "trainer.total_epochs",
    "trainer.eval_step",
    "run_sizes",
]


def flatten(node, prefix=""):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            out.update(flatten(v, f"{prefix}{k}."))
        return out or {prefix[:-1]: {}}
    return {prefix[:-1]: node}


def absolute(value):
    """PEAR's recipe names its dataset and agent-loop config relative to its root, where it starts."""
    if isinstance(value, str) and value.startswith("pear/") and (PEAR / value).exists():
        return str(PEAR / value)
    return value


def comparable(config) -> dict:
    flat = flatten(OmegaConf.to_container(config, resolve=False))
    flat = {k: absolute(v) for k, v in flat.items()}
    flat.pop("ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH")  # ours adds src/ (opd)
    flat.pop("ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH")  # named by the launch's time
    return flat


def under(key: str, prefixes) -> bool:
    return any(key == p or key.startswith(p + ".") for p in prefixes)


@pytest.fixture
def pear_recipe(verl_env, tmp_path):
    """pear_recipe(recipe, **variables) -> the Hydra overrides PEAR's examples/eval/<recipe> passes its evaluation."""
    stub = tmp_path / "pear_env"
    (stub / "bin").mkdir(parents=True)
    real_python = subprocess.run(["bash", "-c", "command -v python3"], capture_output=True, text=True).stdout.strip()
    python = stub / "bin" / "python"
    python.write_text(STUB_PYTHON.format(python=real_python))
    python.chmod(python.stat().st_mode | stat.S_IEXEC)

    def run(recipe: str, **variables) -> list[str]:
        capture = tmp_path / "pear_capture"
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "WORK_DIR": str(tmp_path / "work"),
            "VERL_ENV": str(stub),
            "LOCAL_DIR": str(tmp_path / "local"),
            "RUN": str(tmp_path / "run"),
            "OPD_CAPTURE": str(capture),
            # PEAR's check knows its own patches only; ours (patches/verl) are scripts/verl.sh's to check
            "VERL_CHANGE_IN_PROGRESS": "1",
            **{k: str(v) for k, v in variables.items()},
        }
        script = PEAR / "examples" / "eval" / recipe
        result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, cwd=PEAR)
        assert result.returncode == 0, result.stderr + result.stdout
        return capture.read_bytes().decode().split("\0")[:-1]

    return run


LIBERO_ALL = PEAR / "pear" / "envs" / "libero" / "configs" / "libero_all.json"
PRO_ALL = PEAR / "pear" / "envs" / "libero_pro" / "configs" / "all.json"
EVERY5 = ROOT / "configs" / "episodes" / "libero_every5.json"
PRO_EVERY20 = ROOT / "configs" / "episodes" / "libero_pro_every20.json"
PLUS_ALL = PEAR / "pear" / "envs" / "libero_plus" / "configs" / "all.json"
PLUS_EVERY20 = ROOT / "configs" / "episodes" / "libero_plus_every20.json"
SPEED80 = ROOT / "configs" / "episodes" / "libero_speed80.json"
# each benchmark: PEAR's recipe and its full episode set, the recipe's default
BENCHES = {
    "libero": ("eval_libero.sh", LIBERO_ALL),
    "libero_pro": ("eval_libero_pro.sh", PRO_ALL),
    "libero_plus": ("eval_libero_plus.sh", PLUS_ALL),
}


def pear_config(pear_recipe, model: str, recipe: str = "eval_libero.sh"):
    args = pear_recipe(recipe, GPU="h100", MODEL=model, ROLLOUT_NNODES=1, EVAL_STEP=0)
    return compose_step("eval.sh", [a for a in args if not a.startswith("hydra.")])


def pear_episodes(path) -> list[dict]:
    """The episodes PEAR's dataset reads from an episode file (pear/agent_loop/dataset.py, its own range parsing), as
    the env args each row starts from; its verl base class and the datasets package are stubbed."""
    stubs = {
        "datasets": SimpleNamespace(Dataset=SimpleNamespace(from_list=list)),
        "verl.utils.dataset.rl_dataset": SimpleNamespace(RLHFDataset=object),
    }
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("pear_dataset", PEAR / "pear" / "agent_loop" / "dataset.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    dataset = object.__new__(module.EpisodeDataset)
    dataset.data_files, dataset.max_samples = [str(path)], -1
    dataset._read_files_and_tokenize()
    episode_file = json.loads(Path(path).read_text())
    for row in dataset.dataframe:
        assert row["extra_info"]["tool_selection"] == [episode_file["env_class"]]
        assert row["data_source"] == str(json.loads(row["extra_info"]["env"])[episode_file["data_source"]])
    return [json.loads(row["extra_info"]["env"]) for row in dataset.dataframe]


@pytest.mark.parametrize("bench", BENCHES)
@pytest.mark.parametrize("gpu", ["h100", "generic"])
def test_teacher_eval_is_pears_recipe(run_step, pear_recipe, gpu, bench):
    recipe, episodes = BENCHES[bench]
    _, ours = run_step("eval.sh", GPU=gpu, BENCH=bench, EPISODES=episodes, **TEACHER, **CLUSTER)
    ours = comparable(compose_step("eval.sh", ours))
    theirs = comparable(pear_config(pear_recipe, "/models/teacher", recipe))
    allowed = RUN_SPECIFIC | (HARDWARE if gpu == "generic" else {"actor_rollout_ref.rollout.n_gpus_per_node"})
    differ = sorted(k for k in set(ours) | set(theirs) if ours.get(k) != theirs.get(k) and not under(k, allowed))
    assert not differ, json.dumps({k: [ours.get(k), theirs.get(k)] for k in differ}, indent=1, default=str)
    for key in PROTOCOL:
        assert {k: v for k, v in ours.items() if under(k, [key])} == {
            k: v for k, v in theirs.items() if under(k, [key])
        }, key


def test_the_protocol_is_the_papers(run_step):
    _, args = run_step("eval.sh", GPU="generic", **TEACHER, **CLUSTER)
    config = compose_step("eval.sh", args)
    episodes = json.loads(LIBERO_ALL.read_text())
    assert episodes["env"] == {
        "suite": ["libero_goal", "libero_spatial", "libero_object", "libero_10"],
        "task_id": "0-9",
        "trial_id": "0-49",
    }  # 4 suites x 10 tasks x 50 initial states: the paper's 2,000 episodes
    assert episodes["data_source"] == "suite"  # the summary's per-suite scores, the columns of Table 2
    rollout = config.actor_rollout_ref.rollout
    assert rollout.n == 1 and config.trainer.total_training_steps == 1  # one rollout of each episode, one pass
    assert (rollout.temperature, rollout.top_p, rollout.top_k) == (1.0, 0.95, -1)
    assert config.data.max_response_length == 256000 and rollout.max_model_len == 4096 + 256000  # 256k (Table 1)
    assert config.data.apply_chat_template_kwargs.enable_thinking is True
    # no effort given: the teacher's chat template defaults to xhigh, the paper's setting unless stated otherwise
    assert "reasoning_effort" not in config.data.apply_chat_template_kwargs
    assert list(rollout.fp32_modules) == ["visual", "A_log"]
    assert rollout.engine_kwargs.vllm.hf_overrides.head_dtype == "float32"


@pytest.mark.parametrize("gpu", ["h100", "generic"])
def test_student_eval_differs_from_the_teachers_only_in_model(run_step, gpu):
    """A student is evaluated as the teacher is: the same protocol, with the teacher's chat template (so the same
    system prompt and effort) and its own tensor parallelism."""
    _, teacher = run_step("eval.sh", GPU=gpu, **TEACHER, **CLUSTER)
    _, student = run_step("eval.sh", GPU=gpu, **STUDENT, **CLUSTER)
    teacher, student = comparable(compose_step("eval.sh", teacher)), comparable(compose_step("eval.sh", student))
    differ = {k for k in set(teacher) | set(student) if teacher.get(k) != student.get(k)}
    assert differ == {
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.rollout.tensor_model_parallel_size",
        "chat_template_file",
    }, sorted(differ)
    assert student["chat_template_file"].endswith("Qwen3.8-27B-PEAR-LIBERO_only/chat_template.jinja")


def test_accuracy_runs_size_only_their_resources(run_step):
    """An accuracy run may fit its concurrency to its machines (episodes at once per replica, the data queue's storage
    units): that changes those keys alone, none of the protocol's."""
    _, default = run_step("eval.sh", GPU="generic", **STUDENT, **CLUSTER)
    _, sized = run_step(
        "eval.sh",
        ["transfer_queue.backend.SimpleStorage.num_data_storage_units=2"],
        GPU="generic",
        SESSIONS_PER_REPLICA=8,
        **STUDENT,
        **CLUSTER,
    )
    default, sized = comparable(compose_step("eval.sh", default)), comparable(compose_step("eval.sh", sized))
    differ = {k for k in set(default) | set(sized) if default.get(k) != sized.get(k)}
    assert differ == {
        "run_sizes.sessions_per_replica",
        "transfer_queue.backend.SimpleStorage.num_data_storage_units",
    }, sorted(differ)


def test_default_episodes_are_every_fifth_initial_state(run_step):
    """By default the evaluation runs every fifth of LIBERO's 50 initial states per task (0, 5, ..., 45): a fixed,
    evenly spread 400 of the paper's 2,000 episodes, in PEAR's own format, the same for every model."""
    _, args = run_step("eval.sh", GPU="generic", **STUDENT, **CLUSTER)
    config = compose_step("eval.sh", args)
    assert list(config.data.train_files) == list(config.data.val_files) == [str(EVERY5)]
    every5, full = json.loads(EVERY5.read_text()), json.loads(LIBERO_ALL.read_text())
    assert (every5["env_class"], every5["data_source"]) == (full["env_class"], full["data_source"])
    episodes = expand(every5["env"])
    keys = {json.dumps(e, sort_keys=True) for e in episodes}
    assert len(episodes) == len(keys) == 400
    assert keys <= {json.dumps(e, sort_keys=True) for e in expand(full["env"])}
    assert {(e["suite"], e["task_id"]) for e in episodes} == {(e["suite"], e["task_id"]) for e in expand(full["env"])}
    assert sorted({e["trial_id"] for e in episodes}) == list(range(0, 50, 5))


def test_libero_pro_default_episodes_are_every_twentieth_initial_state(run_step):
    """LIBERO-Pro by default runs every twentieth of the 50 initial states per task (0, 20, 40) under the four
    perturbations of the paper's Table 3 (not "none", LIBERO's own tasks): 480 of PEAR's 10,000 episodes, 120 per
    perturbation, 3 per task and perturbation, read alike by opd.episodes and PEAR's dataset."""
    _, args = run_step("eval.sh", GPU="generic", BENCH="libero_pro", **STUDENT, **CLUSTER)
    config = compose_step("eval.sh", args)
    assert list(config.data.train_files) == list(config.data.val_files) == [str(PRO_EVERY20)]
    every20, full = json.loads(PRO_EVERY20.read_text()), json.loads(PRO_ALL.read_text())
    assert (every20["env_class"], every20["data_source"]) == (full["env_class"], full["data_source"])
    episodes, all_episodes = expand(every20["env"]), expand(full["env"])
    assert pear_episodes(PRO_EVERY20) == episodes and pear_episodes(PRO_ALL) == all_episodes
    assert len(all_episodes) == 10000
    keys = [json.dumps(e, sort_keys=True) for e in episodes]
    intended = [
        json.dumps(e, sort_keys=True) for e in all_episodes if e["perturbation"] != "none" and e["trial_id"] % 20 == 0
    ]
    assert len(keys) == len(set(keys)) == 480 and set(keys) == set(intended)
    assert Counter(e["perturbation"] for e in episodes) == dict.fromkeys(["lan", "object", "swap", "task"], 120)
    per_task = Counter((e["suite"], e["perturbation"], e["task_id"]) for e in episodes)
    assert len(per_task) == 160 and set(per_task.values()) == {3}


def test_libero_plus_default_episodes_are_a_random_twentieth_of_each_block(run_step):
    """LIBERO-Plus by default runs, in each of PEAR's 28 blocks (suite x category, the rows of all.json), a simple
    random sample of round(N/20) of its N episodes, seeded by the block's name: 503 of PEAR's 10,030, 12 to 22 per
    block. The bulk score, sum over blocks of N/10,030 x the block's success rate, estimates the full suite's without
    bias (each block's weight within 3% of the plain mean's). Read alike by opd.episodes and PEAR's dataset."""
    _, args = run_step("eval.sh", GPU="generic", BENCH="libero_plus", **STUDENT, **CLUSTER)
    config = compose_step("eval.sh", args)
    assert list(config.data.train_files) == list(config.data.val_files) == [str(PLUS_EVERY20)]
    every20, full = json.loads(PLUS_EVERY20.read_text()), json.loads(PLUS_ALL.read_text())
    assert (every20["env_class"], every20["data_source"]) == (full["env_class"], full["data_source"])
    assert len(every20["env"]) == len(full["env"]) == 28
    for ours, theirs in zip(every20["env"], full["env"], strict=True):
        (suite,), (category,) = theirs["suite"], theirs["category"]
        block = expand(theirs)
        tasks = [e["task_id"] for e in block]
        sample = sorted(random.Random(f"{suite}/{category}").sample(tasks, (len(tasks) + 10) // 20))
        assert ours == {**theirs, "task_id": sample}, (suite, category)
    episodes, all_episodes = expand(every20["env"]), expand(full["env"])
    assert pear_episodes(PLUS_EVERY20) == episodes and pear_episodes(PLUS_ALL) == all_episodes
    assert len(all_episodes) == 10030 and len(episodes) == 503
    keys = {json.dumps(e, sort_keys=True) for e in episodes}
    assert len(keys) == 503 and keys <= {json.dumps(e, sort_keys=True) for e in all_episodes}


@pytest.mark.parametrize("bench", BENCHES)
def test_the_subset_changes_only_the_episodes(run_step, bench):
    """The default run and a run on the benchmark's full set compose the same config but for the episode file."""
    _, subset = run_step("eval.sh", GPU="generic", BENCH=bench, **STUDENT, **CLUSTER)
    _, full = run_step("eval.sh", GPU="generic", BENCH=bench, EPISODES=BENCHES[bench][1], **STUDENT, **CLUSTER)
    subset, full = comparable(compose_step("eval.sh", subset)), comparable(compose_step("eval.sh", full))
    differ = {k for k in set(subset) | set(full) if subset.get(k) != full.get(k)}
    assert differ == {"data.train_files", "data.val_files"}, sorted(differ)


def test_speed_episodes_are_every_task_at_initial_states_0_and_25():
    """The speed run's 80 episodes: each of LIBERO's 40 tasks at initial states 0 and 25, inside the accuracy run's 400
    (so the same episodes' success is known) and PEAR's 2,000, read alike by opd.episodes and PEAR's dataset."""
    speed, every5, full = (json.loads(path.read_text()) for path in (SPEED80, EVERY5, LIBERO_ALL))
    assert (speed["env_class"], speed["data_source"]) == (full["env_class"], full["data_source"])
    episodes = expand(speed["env"])
    assert pear_episodes(SPEED80) == episodes
    keys = {json.dumps(e, sort_keys=True) for e in episodes}
    assert len(episodes) == len(keys) == 80
    assert keys <= {json.dumps(e, sort_keys=True) for e in expand(every5["env"])}
    assert keys <= {json.dumps(e, sort_keys=True) for e in expand(full["env"])}
    per_task = Counter((e["suite"], e["task_id"]) for e in episodes)
    assert len(per_task) == 40 and set(per_task.values()) == {2}
    assert {e["trial_id"] for e in episodes} == {0, 25}


@pytest.mark.parametrize("gpu", ["generic", "h100"])
@pytest.mark.parametrize(("model", "tp"), [(TEACHER, 2), (STUDENT, 1)])
def test_speed_run_differs_from_accuracy_run_only_in_its_timing_setup(run_step, gpu, model, tp):
    """SPEED=1 is the accuracy run's protocol key for key, but for its episodes (the 80), one session per replica,
    the model's own tensor parallelism (teacher 2, student 1, whatever the GPU profile), LMCache off, the request
    timing (patch 0047) and the timed agent loop; vLLM's prefix cache stays on and nothing decodes speculatively."""
    _, accuracy = run_step("eval.sh", GPU=gpu, **model, **CLUSTER)
    _, speed = run_step("eval.sh", GPU=gpu, SPEED=1, **model, **CLUSTER)
    accuracy, speed = comparable(compose_step("eval.sh", accuracy)), comparable(compose_step("eval.sh", speed))
    differ = {k for k in set(accuracy) | set(speed) if accuracy.get(k) != speed.get(k)}
    timing = {
        "data.train_files",
        "data.val_files",
        "run_sizes.sessions_per_replica",
        "run_sizes.seqs_per_agent_worker",
        "actor_rollout_ref.rollout.tensor_model_parallel_size",
        "actor_rollout_ref.rollout.custom.request_timing",
        "actor_rollout_ref.rollout.agent.agent_loop_config_path",
    }
    lmcache = {
        k for k in differ if k.startswith("actor_rollout_ref.rollout.custom.lmcache")
    }  # on in PEAR's H100 recipe
    assert differ - lmcache <= timing, sorted(differ - lmcache - timing)
    assert speed["data.train_files"] == speed["data.val_files"] == [str(SPEED80)]
    assert speed["run_sizes.sessions_per_replica"] == 1
    assert speed["actor_rollout_ref.rollout.tensor_model_parallel_size"] == tp
    assert speed["actor_rollout_ref.rollout.custom.request_timing"] is True
    assert speed["actor_rollout_ref.rollout.custom.lmcache.enable"] is False
    assert speed["actor_rollout_ref.rollout.enable_prefix_caching"] is True
    assert speed["actor_rollout_ref.rollout.engine_kwargs.vllm.disable_log_stats"] is False  # vLLM fills its timings
    assert speed["actor_rollout_ref.rollout.agent.agent_loop_config_path"] == str(
        ROOT / "configs/agent_loop_speed.yaml"
    )
    assert (
        speed["actor_rollout_ref.model.mtp.enable"] is False
        and speed["actor_rollout_ref.model.mtp.enable_rollout"] is False
    )
    assert not [k for k in speed if k.startswith("actor_rollout_ref.rollout.engine_kwargs") and "speculative" in k]
    # the accuracy run carries no timing and PEAR's agent loop
    assert "actor_rollout_ref.rollout.custom.request_timing" not in accuracy
    assert accuracy["actor_rollout_ref.rollout.agent.agent_loop_config_path"] == str(
        PEAR / "pear/agent_loop/config.yaml"
    )


def pear_sizes(config):
    """PEAR's RunConfig._set_sizes on a composed config (pear/trainer/config.py, read from the checkout: its module
    imports PEAR's engine), which sets the agent loop's processes and a replica's decoding slots."""
    source = (PEAR / "pear" / "trainer" / "config.py").read_text()
    (node,) = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "RunConfig"]
    namespace = {"DictConfig": object, "OmegaConf": OmegaConf}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "config.py", "exec"), namespace)
    namespace["RunConfig"](config)._set_sizes()
    return config


@pytest.mark.parametrize(("model", "gpus"), [(TEACHER, 2), (STUDENT, 1)])
def test_speed_run_on_one_replica_has_one_agent_loop_process(run_step, model, gpus):
    """A speed run's single replica (the student on 1 GPU, the TP2 teacher on 2) gets one agent-loop process for its
    one session; PEAR's default of 8 decoding slots per process gave 0 below 4 replicas, and the run crashed at its
    first episode."""
    _, args = run_step("eval.sh", GPU="generic", SPEED=1, ROLLOUT_NNODES=1, NODE_GPUS=gpus, **model)
    config = pear_sizes(compose_step("eval.sh", args))
    assert config.actor_rollout_ref.rollout.agent.num_workers == 1
    assert config.trainer.v1.sampler.max_inflight_sessions == 1
    assert config.actor_rollout_ref.rollout.max_num_seqs == 2  # PEAR's two sequences per session, unchanged


def test_speed_agent_loop_is_pears_under_its_own_name():
    """The timed loop replaces PEAR's under the name the rows default to (rollout.agent.default_agent_loop)."""
    pears, ours = (
        OmegaConf.load(p) for p in (PEAR / "pear/agent_loop/config.yaml", ROOT / "configs/agent_loop_speed.yaml")
    )
    assert [e.name for e in ours] == [e.name for e in pears] == ["pear_agent"]
    assert pears[0]._target_ == "pear.agent_loop.agent_loop.PearAgentLoop"
    assert ours[0]._target_ == "opd.speed.TimedPearAgentLoop"
