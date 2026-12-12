"""The step scripts: the Hydra overrides each one composes, for every step, hardware profile and benchmark."""

import json
import subprocess
import urllib.request
from pathlib import Path

import pytest
from conftest import PEAR, ROOT

MODELS = ROOT / "configs" / "models"
STUDENT = {"MODEL_FILE": MODELS / "qwen3_5_9b.sh", "MODEL": "/models/student"}
CLUSTER = {"ROLLOUT_NNODES": 1, "NODE_GPUS": 4}
DISTILL = {**STUDENT, **CLUSTER, "TRAINER_NNODES": 1, "TEACHER_NNODES": 1, "TEACHER": "/models/teacher"}
STEPS = {
    "eval.sh": {**STUDENT, **CLUSTER},
    "collect.sh": {"MODEL": "/models/teacher", **CLUSTER},
    "distill.sh": DISTILL,
}
GPUS = ["generic", "h100", "gb300"]


def key(arg: str) -> str:
    return arg.split("=", 1)[0].lstrip("+")


def value(args: list[str], name: str) -> str:
    (match,) = [arg.split("=", 1)[1] for arg in args if key(arg) == name]
    return match


def bash(snippet: str, **variables) -> str:
    env = {"PATH": "/usr/bin:/bin", "WORK_DIR": "/work", **variables}
    result = subprocess.run(
        ["bash", "-c", f"source {ROOT}/scripts/common.sh\n{snippet}"], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_merge_args_keeps_the_last_value_of_each_key():
    out = bash("A=(a=1 +b=2 c.d=3 c.e=4 a=5 c={x:1} +b=6)\nmerge_args A\nprintf '%s\\n' \"${A[@]}\"")
    assert out.split() == ["a=5", "c={x:1}", "+b=6"]


@pytest.mark.parametrize("gpu", GPUS)
@pytest.mark.parametrize("step", STEPS)
def test_overrides_are_unique(run_step, step, gpu):
    module, args = run_step(step, GPU=gpu, **STEPS[step])
    assert module == f"opd.{step.removesuffix('.sh')}"
    assert value(args, "step") == step.removesuffix(".sh")  # the step's overlay
    keys = [key(arg) for arg in args]
    assert len(keys) == len(set(keys)), "Hydra refuses two values for one key"


@pytest.mark.parametrize("step", STEPS)
def test_generic_hardware_turns_off_pears_tuned_kernels(run_step, step):
    _, args = run_step(step, GPU="generic", **STEPS[step])
    assert value(args, "actor_rollout_ref.rollout.kernels") == "null"
    assert value(args, "actor_rollout_ref.actor.fsdp_config.use_gpu_backend") == "false"
    assert value(args, "actor_rollout_ref.model.override_config.attn_implementation") == "flash_attention_2"
    assert value(args, "actor_rollout_ref.rollout.custom.lmcache") == "{enable: false}"
    assert value(args, "actor_rollout_ref.rollout.n_gpus_per_node") == "4"
    assert value(args, "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size") == "4"


def test_sequence_parallelism_spans_the_trainers_gpus(run_step):
    _, args = run_step("distill.sh", GPU="generic", **{**STEPS["distill.sh"], "TRAINER_GPUS": "1"})
    assert value(args, "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size") == "1"


def test_h100_keeps_pears_recipe(run_step):
    _, args = run_step("eval.sh", GPU="h100", **STEPS["eval.sh"])
    assert "flash_attention_3" in value(args, "actor_rollout_ref.model.override_config.attn_implementation")
    assert "enable: true" in value(args, "actor_rollout_ref.rollout.custom.lmcache")
    assert value(args, "actor_rollout_ref.rollout.n_gpus_per_node") == "8"


def test_students_use_the_teachers_chat_template(run_step, tmp_path):
    _, student = run_step("eval.sh", **STEPS["eval.sh"])
    expected = tmp_path / "work" / "models" / "Qwen3.8-27B-PEAR-LIBERO_only" / "chat_template.jinja"
    assert value(student, "chat_template_file") == str(expected)
    _, teacher = run_step("eval.sh", **{**STEPS["eval.sh"], "MODEL_FILE": MODELS / "teacher.sh"})
    assert "chat_template_file" not in map(key, teacher)


def test_collect_runs_the_teacher_at_xhigh_unless_overridden(run_step):
    _, args = run_step("collect.sh", **STEPS["collect.sh"])
    assert value(args, "data.apply_chat_template_kwargs.reasoning_effort") == "xhigh"
    _, args = run_step("collect.sh", ["+data.apply_chat_template_kwargs.reasoning_effort=low"], **STEPS["collect.sh"])
    assert value(args, "data.apply_chat_template_kwargs.reasoning_effort") == "low"


def test_collect_swaps_in_the_first_of_k_loop_only_with_first_k(run_step):
    _, args = run_step("collect.sh", **STEPS["collect.sh"])
    assert value(args, "actor_rollout_ref.rollout.agent.agent_loop_config_path").endswith("pear/agent_loop/config.yaml")
    assert "ray_kwargs.ray_init.runtime_env.env_vars.OPD_FIRST_K" not in map(key, args)
    assert "opd.vllm_abort" not in value(args, "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES")
    _, args = run_step("collect.sh", FIRST_K=2, **STEPS["collect.sh"])
    path = Path(value(args, "actor_rollout_ref.rollout.agent.agent_loop_config_path"))
    assert path == ROOT / "configs" / "agent_loop" / "first_k.yaml" and path.is_file()
    assert value(args, "ray_kwargs.ray_init.runtime_env.env_vars.OPD_FIRST_K") == "'2'"
    # the abort fix, in every process, after PEAR's modules
    modules = value(args, "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES").strip("'").split(",")
    assert modules[0] == "pear.rollout.server" and modules[-1] == "opd.vllm_abort"


def test_user_overrides_replace_the_hardware_profile(run_step):
    _, args = run_step("eval.sh", ["actor_rollout_ref.rollout.kernels=custom"], **STEPS["eval.sh"])
    assert value(args, "actor_rollout_ref.rollout.kernels") == "custom"


@pytest.mark.parametrize(
    ("bench", "episodes"),
    [
        ("libero", ROOT / "configs" / "episodes" / "libero_every5.json"),
        ("libero_pro", ROOT / "configs" / "episodes" / "libero_pro_every20.json"),
        ("libero_plus", ROOT / "configs" / "episodes" / "libero_plus_every20.json"),
    ],
)
def test_benchmarks_use_their_own_episodes_tools_and_simulator(run_step, bench, episodes, tmp_path):
    _, args = run_step("eval.sh", BENCH=bench, **STEPS["eval.sh"])
    configs = PEAR / "pear" / "envs" / bench / "configs"
    assert value(args, "data.train_files") == f"[{episodes}]"
    assert value(args, "actor_rollout_ref.rollout.multi_turn.tool_config_path") == str(configs / "tool_config.yaml")
    env = "ray_kwargs.ray_init.runtime_env.env_vars"
    assert value(args, f"{env}.LIBERO_PYTHON") == str(tmp_path / "work" / "envs" / bench / "bin" / "python")
    assert (f"{env}.MAGICK_HOME" in map(key, args)) == (bench == "libero_plus")


@pytest.mark.parametrize("step", STEPS)
def test_every_referenced_repository_file_exists(run_step, step):
    _, args = run_step(step, **STEPS[step])
    paths = [
        part
        for arg in args
        for part in arg.split("=", 1)[1].strip("[]'").split(",")
        if part.startswith(str(PEAR)) and "sitecustomize" not in part
    ]
    assert paths
    missing = [path for path in paths if not Path(path).exists()]
    assert not missing


def test_distill_sizes_the_trainer_and_the_teacher(run_step):
    _, args = run_step("distill.sh", TRAINER_GPUS=2, TEACHER_GPUS=1, ROLLOUT_GPUS=1, **DISTILL)
    assert value(args, "trainer.n_gpus_per_node") == "2"
    assert value(args, "distillation.n_gpus_per_node") == "1"
    assert value(args, "actor_rollout_ref.rollout.n_gpus_per_node") == "1"
    assert value(args, "distillation.teacher_models.teacher_model.model_path") == "/models/teacher"
    assert value(args, "trainer.total_training_steps") == "200"
    assert "actor_rollout_ref.actor.ppo_max_token_len_per_gpu" in map(key, args)  # the model's training arguments


def test_sft(run_step, tmp_path):
    module, args = run_step(
        "sft.sh", ["trainer.total_epochs=1"], MODEL="/models/student", EPISODES_DIR=tmp_path / "ep", NGPUS=2
    )
    assert module == "opd.sft"
    assert value(args, "data.train_files") == str(tmp_path / "ep")
    assert value(args, "model.path") == "/models/student"
    assert value(args, "trainer.total_epochs") == "1"
    # each episode split across the 2 GPUs
    assert value(args, "engine.ulysses_sequence_parallel_size") == "2"
    assert value(args, "data.max_token_len_per_gpu") == "81920"


@pytest.mark.parametrize("missing", ["MODEL", "RUN", "ROLLOUT_NNODES"])
def test_a_missing_setting_stops_the_step(verl_env, tmp_path, missing):
    env = {"PATH": "/usr/bin:/bin", "WORK_DIR": str(tmp_path), "VERL_ENV": str(verl_env), "RUN": str(tmp_path / "r")}
    env.update({k: str(v) for k, v in STEPS["eval.sh"].items()})
    env.pop(missing)
    result = subprocess.run(["bash", str(ROOT / "scripts" / "eval.sh")], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert missing in result.stderr


def test_an_unknown_benchmark_stops_the_evaluation(verl_env, tmp_path):
    env = {"PATH": "/usr/bin:/bin", "WORK_DIR": str(tmp_path), "VERL_ENV": str(verl_env), "RUN": str(tmp_path / "r")}
    env.update({k: str(v) for k, v in STEPS["eval.sh"].items()}, BENCH="libero-plus")
    result = subprocess.run(["bash", str(ROOT / "scripts" / "eval.sh")], env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "BENCH=libero-plus" in result.stderr


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"BENCH": "libero_pro"}, "SPEED=1 times LIBERO"),
        ({"SESSIONS_PER_REPLICA": "4"}, "one session per replica"),
        ({"MODEL_FILE": str(MODELS / "teacher.sh"), "SPEED_TP": ""}, "SPEED_TP"),
    ],
)
def test_a_speed_run_refuses_another_setup(verl_env, tmp_path, setting, message):
    """A speed run times LIBERO's 80, one session per replica, on its model file's tensor parallelism: anything else
    stops it before it starts."""
    env = {"PATH": "/usr/bin:/bin", "WORK_DIR": str(tmp_path), "VERL_ENV": str(verl_env), "RUN": str(tmp_path / "r")}
    env.update({k: str(v) for k, v in STEPS["eval.sh"].items()}, SPEED="1", **setting)
    if setting.get("SPEED_TP") == "":  # a model file without SPEED_TP: a copy of the teacher's without that line
        file = tmp_path / "model.sh"
        file.write_text(
            "\n".join(line for line in (MODELS / "teacher.sh").read_text().splitlines() if "SPEED_TP" not in line)
        )
        env["MODEL_FILE"] = str(file)
    result = subprocess.run(["bash", str(ROOT / "scripts" / "eval.sh")], env=env, capture_output=True, text=True)
    assert result.returncode != 0 and message in result.stderr, result.stderr


def test_a_speed_run_records_what_its_times_depend_on(run_step, tmp_path):
    """speed.json: the GPU profile, the GPU's and the CPU's names and the tensor parallelism, which opd.report speed
    compares."""
    run_step("eval.sh", SPEED=1, **STEPS["eval.sh"])
    setup = json.loads((tmp_path / "run" / "speed.json").read_text())
    assert setup["gpu"] == "generic" and setup["tp"] == 1 and setup["gpu_name"] and setup["cpu_name"]


@pytest.mark.parametrize("speed", ["0", "1"])
def test_a_capped_run_caps_through_its_agent_loop(run_step, tmp_path, speed):
    """THINK_CAP reaches the workers; an accuracy run uses PEAR's loop with the cap, a speed run its timed loop."""
    _, args = run_step("eval.sh", SPEED=speed, THINK_CAP=16384, **STEPS["eval.sh"])
    assert value(args, "ray_kwargs.ray_init.runtime_env.env_vars.THINK_CAP") == "'16384'"
    loop = "agent_loop_speed.yaml" if speed == "1" else "agent_loop_capped.yaml"
    assert value(args, "actor_rollout_ref.rollout.agent.agent_loop_config_path") == str(ROOT / "configs" / loop)
    assert json.loads((tmp_path / "run" / "think_cap.json").read_text()) == {"think_cap": 16384}


@pytest.mark.parametrize("model_file", sorted(MODELS.glob("*.sh")), ids=lambda path: path.stem)
def test_model_files_name_one_pinned_revision(model_file):
    # PEAR's download script reads these two assignments with sed: each must appear once, the revision a commit
    text = model_file.read_text().splitlines()
    repos = [line.split("=", 1)[1] for line in text if line.startswith("MODEL_REPO=")]
    revisions = [line.split("=", 1)[1] for line in text if line.startswith("MODEL_REVISION=")]
    assert len(repos) == 1 and len(revisions) == 1
    assert len(revisions[0]) == 40 and int(revisions[0], 16) >= 0


@pytest.mark.network
@pytest.mark.parametrize("model_file", sorted(MODELS.glob("*.sh")), ids=lambda path: path.stem)
def test_pinned_revisions_exist_on_the_hub(model_file):
    lines = model_file.read_text().splitlines()
    repo = next(line.split("=", 1)[1] for line in lines if line.startswith("MODEL_REPO="))
    revision = next(line.split("=", 1)[1] for line in lines if line.startswith("MODEL_REVISION="))
    request = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{revision}/config.json", method="HEAD")
    assert urllib.request.urlopen(request, timeout=60).status == 200


def test_pear_is_pinned():
    # the submodule's commit is the one the configs and the recipes were written against
    result = subprocess.run(["git", "-C", str(PEAR), "rev-parse", "HEAD"], capture_output=True, text=True)
    assert result.stdout.strip() == "faff47472fe2a4f66ed6503e9a711fa239ced223"
