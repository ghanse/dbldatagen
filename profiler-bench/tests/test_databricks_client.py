"""Databricks bundle launcher argument encoding."""

from __future__ import annotations

import re
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from profiler_bench.databricks import client


def _jobs() -> str:
    return (Path(client.__file__).resolve().parents[3] / "resources" / "jobs.yml").read_text()


def _task(jobs: str, key: str) -> str:
    """Returns one task's YAML text, from its `task_key` up to the next task entry."""
    match = re.search(rf"task_key: {key}\n(.*?)(?=\n        -|\n\n|\Z)", jobs, re.DOTALL)
    assert match is not None, key
    return match.group(1)


def _inputs_ref(task: str) -> str:
    match = re.search(r'inputs: "?\{\{([^}]+)\}\}"?', task)
    assert match is not None
    return match.group(1)


def _parameters(task: str) -> set[str]:
    return {line.strip().removeprefix("- ") for line in task.splitlines() if line.strip().startswith("- --")}


def _int(task: str, name: str) -> int:
    match = re.search(rf"{name}: (\d+)", task)
    assert match is not None, name
    return int(match.group(1))


def test_arguments_accept_feature_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "profiler-bench-databricks",
            "benchmark",
            "--baseline-features",
            "numeric_fidelity",
            "--candidate-features",
            "identifier_statistics,numeric_fidelity",
        ],
    )
    args = client._arguments()
    assert args.baseline_features == "numeric_fidelity"
    assert args.candidate_features == "identifier_statistics,numeric_fidelity"


def test_main_rejects_non_contiguous_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["profiler-bench-databricks", "benchmark", "--seeds", "5,6"],
    )
    with pytest.raises(ValueError, match=r"contiguous 0\.\.n-1"):
        client.main()


def test_start_quotes_comma_separated_parameter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[str] = []

    def run(command: list[str], **_: object) -> CompletedProcess[str]:
        captured.extend(command)
        return CompletedProcess(command, 0, stdout="Run URL: https://example.test/jobs/1/runs/42\n", stderr="")

    monkeypatch.setattr(client.subprocess, "run", run)
    assert client.start(tmp_path, 2, "benchmark", {"tier": "s", "seeds": "0,1,2,3,4"}) == 42
    assert captured[captured.index("--params") + 1] == 'tier=s,"seeds=0,1,2,3,4"'
    assert captured[captured.index("-t") + 1] == "lane-2"


def test_deploy_targets_one_lane_with_its_own_source_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(client, "_run", lambda command, **_: commands.append(command))

    client.deploy(tmp_path, 3, "smoke-1", {"harness_wheel": "/w.whl"})

    assert [command[2] for command in commands] == ["validate", "deploy"]
    for command in commands:
        assert command[command.index("-t") + 1] == "lane-3"
        assert "deploy_id=smoke-1" in command
        assert "harness_wheel=/w.whl" in command


def test_wheel_paths_are_content_addressed(tmp_path: Path) -> None:
    first, second, copy = tmp_path / "a" / "w-1.whl", tmp_path / "b" / "w-1.whl", tmp_path / "c" / "w-1.whl"
    for path, content in ((first, b"one"), (second, b"two"), (copy, b"one")):
        path.parent.mkdir()
        path.write_bytes(content)

    assert client.wheel_path(first) != client.wheel_path(second)
    assert client.wheel_path(first) == client.wheel_path(copy)
    assert client.wheel_path(first).endswith(f"/wheels/sha256/{client._sha256(first)}/w-1.whl")


def test_upload_never_overwrites(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wheel = tmp_path / "w-1.whl"
    wheel.write_bytes(b"one")
    commands: list[list[str]] = []
    monkeypatch.setattr(client, "_run", lambda command, **_: commands.append(command))

    assert client._upload(wheel) == client.wheel_path(wheel)
    assert [command[2] for command in commands] == ["mkdir", "cp"]
    assert commands[1][4] == f"dbfs:{client.wheel_path(wheel)}"
    assert all("--overwrite" not in command for command in commands)


def test_bundle_defines_isolated_target_per_lane() -> None:
    root = Path(client.__file__).resolve().parents[3]
    bundle = (root / "databricks.yml").read_text()
    jobs = (root / "resources" / "jobs.yml").read_text()

    for lane in range(1, client.DEFAULT_LANES + 1):
        assert re.search(rf"^  {client.bundle_target(lane)}:", bundle, re.MULTILINE)
    assert "root_path:" not in bundle
    assert "file_path: ${workspace.root_path}/files/${var.deploy_id}" in bundle
    assert re.findall(r"^    (\w+):$", jobs, re.MULTILINE) == ["profiler_lane", "benchmark", "tests", "tests_fast"]
    assert re.findall(r"name: (\S+)$", jobs, re.MULTILINE) == [
        "profiler-bench-${bundle.target}",
        "dbldatagen-profiler-benchmark-${bundle.target}",
        "dbldatagen-profiler-tests-${bundle.target}",
        "dbldatagen-profiler-tests-fast-${bundle.target}",
    ]
    assert "/Workspace" not in jobs


def test_existing_experiment_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        client.subprocess,
        "run",
        lambda *_args, **_kwargs: CompletedProcess([], 0, stdout="run.json\n", stderr=""),
    )

    with pytest.raises(FileExistsError, match="already exists"):
        client.ensure_new_experiment("smoke")


def test_missing_experiment_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        client.subprocess,
        "run",
        lambda *_args, **_kwargs: CompletedProcess([], 1, stdout="", stderr="not found"),
    )

    client.ensure_new_experiment("new-run")


def test_missing_volume_directory_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        client.subprocess,
        "run",
        lambda *_args, **_kwargs: CompletedProcess([], 1, stdout="", stderr="Error: no such directory: /Volumes/run"),
    )

    client.ensure_new_experiment("new-run")


def test_experiment_check_propagates_cli_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        client.subprocess,
        "run",
        lambda *_args, **_kwargs: CompletedProcess([], 1, stdout="", stderr="authentication failed"),
    )

    with pytest.raises(RuntimeError, match="authentication failed"):
        client.ensure_new_experiment("new-run")


def test_select_lane_picks_first_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "busy_lanes", lambda: {1, 3})

    assert client.select_lane(None) == 2


def test_select_lane_refuses_busy_explicit_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "busy_lanes", lambda: {2})

    with pytest.raises(RuntimeError, match="lane 2 is busy"):
        client.select_lane(2)


def test_select_lane_refuses_when_all_are_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "busy_lanes", lambda: {1, 2, 3})

    with pytest.raises(RuntimeError, match="all benchmark lanes are busy"):
        client.select_lane(None)


def test_busy_lanes_scopes_active_runs_to_lane_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            [
                {
                    "job_id": 11,
                    "settings": {"name": "dbldatagen-profiler-benchmark-lane-1"},
                },
                {
                    "job_id": 22,
                    "settings": {"name": "[dev gregory_hansen] dbldatagen-profiler-tests-fast-lane-2"},
                },
                {"job_id": 33, "settings": {"name": "dbldatagen-profiler-tests-lane-3-gh-workspace-001-lanes"}},
                {"job_id": 99, "settings": {"name": "unrelated-active-job"}},
            ],
            [{"job_id": 22}, {"job_id": 33}, {"job_id": 99}],
        ]
    )
    monkeypatch.setattr(client, "_run", lambda *_args, **_kwargs: next(responses))

    assert client.busy_lanes() == {2}


def test_fidelity_for_each_reads_initialize_task_values() -> None:
    jobs = _jobs()
    light, heavy = _task(jobs, "fidelity"), _task(jobs, "fidelity_heavy")
    initialize = _task(jobs, "initialize")

    assert _inputs_ref(light) == "tasks.initialize.values.fidelity_cells"
    assert _inputs_ref(heavy) == "tasks.initialize.values.fidelity_heavy_cells"
    assert "--suite={{job.parameters.suite}}" in initialize
    assert "--seeds={{job.parameters.seeds}}" in initialize
    assert "--datasets={{job.parameters.datasets}}" in initialize
    assert (_int(light, "concurrency"), _int(light, "timeout_seconds")) == (24, 3600)
    assert (_int(heavy, "concurrency"), _int(heavy, "timeout_seconds")) == (8, 7200)
    assert "depends_on: [{task_key: initialize}]" in light and "depends_on: [{task_key: initialize}]" in heavy


def test_speed_and_evaluate_run_after_failed_fidelity_cells() -> None:
    jobs = _jobs()

    assert "depends_on: [{task_key: fidelity}, {task_key: fidelity_heavy}]" in _task(jobs, "speed_first")
    for key in ("speed_first", "speed_second", "evaluate"):
        assert "run_if: ALL_DONE" in _task(jobs, key)
    benchmark = jobs[jobs.index("    benchmark:") : jobs.index("    tests:")]
    assert _int(benchmark, "timeout_seconds") == client.BENCHMARK_TIMEOUT_S


def test_bench_evaluate_and_fidelity_shards_run_in_parallel() -> None:
    jobs = _jobs()
    shards = ("pytest_bench_evaluate", "pytest_bench_fidelity_privacy", "pytest_bench_fidelity")

    assert "task_key: pytest_bench\n" not in jobs
    for key in shards:
        assert "depends_on" not in _task(jobs, key)
        assert _int(_task(jobs, key), "timeout_seconds") == 5400
    assert _parameters(_task(jobs, shards[0])) >= {"--pytest-targets=tests/evaluate"}
    assert _parameters(_task(jobs, shards[1])) >= {"--pytest-targets=tests/fidelity/test_fidelity_privacy.py"}
    assert _parameters(_task(jobs, shards[2])) >= {
        "--pytest-targets=tests/fidelity",
        "--pytest-ignore=tests/fidelity/test_fidelity_privacy.py",
    }
    downstream = _task(jobs, "pytest_bench_runner_fast_unit")
    assert all(f"{{task_key: {key}}}" in downstream for key in shards)


def test_poll_accepts_success_with_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS_WITH_FAILURES"}
    monkeypatch.setattr(client, "_run", lambda *_args, **_kwargs: {"state": state})

    assert client.poll(1, 60)["state"] == state


def test_poll_rejects_failed_run(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"life_cycle_state": "TERMINATED", "result_state": "FAILED"}
    monkeypatch.setattr(client, "_run", lambda *_args, **_kwargs: {"state": state})

    with pytest.raises(RuntimeError, match="failed"):
        client.poll(1, 60)
