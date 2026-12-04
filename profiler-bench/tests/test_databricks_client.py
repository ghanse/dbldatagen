"""Databricks bundle launcher argument encoding."""

from __future__ import annotations

import re
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from profiler_bench.databricks import client


def test_arguments_accept_feature_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "profiler-bench-databricks",
            "benchmark",
            "--baseline-features",
            "numeric_fidelity",
            "--candidate-features",
            "string_fidelity,numeric_fidelity",
        ],
    )
    args = client._arguments()
    assert args.baseline_features == "numeric_fidelity"
    assert args.candidate_features == "string_fidelity,numeric_fidelity"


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
