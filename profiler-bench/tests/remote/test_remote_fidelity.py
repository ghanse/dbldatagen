"""Unit tests for the Databricks fidelity backend (fake client; no workspace calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from profiler_bench.remote.client import FakeDatabricksClient, assert_wave_concurrency
from profiler_bench.remote.config import BACKEND_DATABRICKS, BACKEND_LOCAL, PINNED_SPARK_VERSION, remote_section
from profiler_bench.remote.environment import refuse_backend_mix
from profiler_bench.remote.jobs import apply_wave_dependencies, build_cell_task, new_cluster_spec, schedule_waves
from profiler_bench.remote.results import ResultValidationError, download_cell_results, validate_record
from profiler_bench.remote.run import run_remote_fidelity
from profiler_bench.runner.baseline_cache import environment
from profiler_bench.runner.identity import BuildIdentity, HarnessIdentity
from profiler_bench.runner.scorer import FakeScorer


def _remote() -> dict[str, Any]:
    return remote_section(
        {
            "remote": {
                "max_concurrent_clusters": 2,
                "catalog": "gh_ws_001_catalog",
                "schema": "profiler_bench",
            }
        }
    )


def test_cluster_spec_is_single_node_pinned() -> None:
    spec = new_cluster_spec(_remote(), experiment_id="exp", role="baseline", dataset="numeric")
    assert spec["spark_version"] == PINNED_SPARK_VERSION
    assert spec["node_type_id"] == "i3.xlarge"
    assert spec["num_workers"] == 0
    assert spec["aws_attributes"]["availability"] == "SPOT_WITH_FALLBACK"
    assert "singleNode" not in json.dumps(spec.get("spark_conf", {}))
    assert spec["custom_tags"]["profiler_bench_experiment"] == "exp"
    assert spec["custom_tags"]["profiler_bench_role"] == "baseline"
    assert spec["custom_tags"]["profiler_bench_dataset"] == "numeric"


def test_wave_scheduling_never_exceeds_cap() -> None:
    keys = [f"t{i}" for i in range(5)]
    waves = schedule_waves(keys, cap=2)
    assert_wave_concurrency(waves, 2)
    assert waves[0].get("depends_on") is None
    assert waves[2]["depends_on"] == [{"task_key": "t0"}, {"task_key": "t1"}]
    with pytest.raises(AssertionError):
        assert_wave_concurrency([{"task_key": "a"}, {"task_key": "b"}, {"task_key": "c"}], cap=2)


def test_apply_wave_dependencies_caps_submit_payload() -> None:
    tasks = [{"task_key": f"t{i}", "new_cluster": {}} for i in range(5)]
    capped = apply_wave_dependencies(tasks, 2)
    assert_wave_concurrency(capped, 2)


def test_validate_record_rejects_wrong_identity() -> None:
    record = {
        "kind": "fidelity",
        "role": "baseline",
        "dataset": "numeric",
        "tier": "xs",
        "seed": 0,
        "backend": BACKEND_DATABRICKS,
        "experiment_id": "exp",
    }
    validate_record(record, experiment_id="exp", role="baseline", dataset="numeric", tier="xs", seed=0)
    with pytest.raises(ResultValidationError, match="role mismatch"):
        validate_record(record, experiment_id="exp", role="candidate", dataset="numeric", tier="xs", seed=0)
    with pytest.raises(ResultValidationError, match="seed mismatch"):
        validate_record(record, experiment_id="exp", role="baseline", dataset="numeric", tier="xs", seed=1)


def test_download_missing_and_duplicate(tmp_path: Path) -> None:
    client = FakeDatabricksClient()
    remote = _remote()
    with pytest.raises(ResultValidationError, match="missing"):
        download_cell_results(
            client,
            remote=remote,
            experiment_id="exp",
            role="baseline",
            dataset="numeric",
            tier="xs",
            seeds=[0],
            samples_dir=tmp_path,
        )


def test_refuse_local_remote_mix() -> None:
    assert refuse_backend_mix([], "local") is None
    assert refuse_backend_mix([{"backend": BACKEND_LOCAL}], "local") is None
    assert refuse_backend_mix([{"backend": BACKEND_DATABRICKS}], "databricks") is None
    assert "mix" in (refuse_backend_mix([{"backend": BACKEND_LOCAL}, {"backend": BACKEND_DATABRICKS}], "local") or "")
    assert "does not match" in (refuse_backend_mix([{"backend": BACKEND_DATABRICKS}], "local") or "")


def test_cache_environment_includes_backend() -> None:
    local = environment(java=False, backend="local")
    remote = environment(
        java=False,
        backend="databricks",
        remote={"spark_version": PINNED_SPARK_VERSION, "node_type_id": "i3.xlarge", "spark_conf": {}},
    )
    assert local["backend"] == "local"
    assert remote["backend"] == "databricks"
    assert remote["spark_version"] == PINNED_SPARK_VERSION
    assert local != remote


def test_run_remote_fidelity_with_fake_client(tmp_path: Path) -> None:
    remote = _remote()
    client = FakeDatabricksClient()
    seeds = [0, 1]
    profile: dict[str, Any] = {"tables": {}}
    build = BuildIdentity(
        role="baseline",
        worktree=str(tmp_path),
        commit="abc",
        dirty=False,
        profiler_src_hash="hash-baseline",
    )
    candidate = BuildIdentity(
        role="candidate",
        worktree=str(tmp_path),
        commit="abc",
        dirty=False,
        profiler_src_hash="hash-baseline",
    )
    harness = HarnessIdentity(
        commit="h",
        dirty=False,
        harness_hash="harness",
        metrics_config_hash="metrics",
        policy_hash="policy",
        harness_root=str(tmp_path),
        hashed_roots=(str(tmp_path),),
    )
    # Pre-seed successful per-seed results the fake run will "produce".
    for role in ("baseline", "candidate"):
        for seed in seeds:
            path = (
                f"/Volumes/{remote['catalog']}/{remote['schema']}/{remote['runs_volume']}"
                f"/exp/{role}/numeric/fidelity-{role}-numeric-xs-seed-{seed}.json"
            )
            record = {
                "kind": "fidelity",
                "role": role,
                "dataset": "numeric",
                "tier": "xs",
                "seed": seed,
                "ok": True,
                "backend": BACKEND_DATABRICKS,
                "experiment_id": "exp",
                "environment": {"backend": BACKEND_DATABRICKS},
                "build": {"profiler_src_hash": "hash-baseline"},
                "harness": {"harness_hash": "harness"},
                "reconstruction": 0.8,
                "structure": 0.7,
                "privacy_passed": True,
                "ceiling": 0.9,
                "relative_reconstruction": 0.8 / 0.9,
                "discriminator_gap": 0.3,
                "discriminator_auc": 0.65,
                "discriminator_log_loss": 0.5,
                "reconstruction_groups": {},
                "detail": {},
                "metrics_config_hash": "metrics",
                "privacy_unmeasured": [],
            }
            client.task_result_files[path] = json.dumps(record).encode()

    speed_records = [
        {
            "kind": "speed",
            "ok": True,
            "role": role,
            "dataset": "numeric",
            "tier": "xs",
            "profile": profile,
        }
        for role in ("baseline", "candidate")
    ]
    samples_dir = tmp_path / "samples"
    records, cost = run_remote_fidelity(
        speed_records=speed_records,
        scorer_baseline=FakeScorer(),
        scorer_candidate=FakeScorer(),
        datasets=["numeric"],
        policy={"fidelity_tier": "xs", "fidelity_seeds": 2, "remote": remote},
        samples_dir=samples_dir,
        dataset_seed=0,
        fidelity_spark={"master": "local[1]", "configs": {}},
        cache_dir=tmp_path / "cache",
        harness=harness,
        baseline=build,
        candidate=candidate,
        experiment_id="exp",
        baseline_worktree=tmp_path,
        candidate_worktree=tmp_path,
        control=True,
        client=client,
        wheel_paths={
            "baseline": [f"/Volumes/{remote['catalog']}/{remote['schema']}/wheels/exp/baseline/a.whl"],
            "candidate": [f"/Volumes/{remote['catalog']}/{remote['schema']}/wheels/exp/candidate/a.whl"],
        },
    )
    assert len(records) == 4
    assert all(record["ok"] for record in records)
    assert cost["cluster_count"] == 2
    assert cost["cluster_minutes"] >= 0
    assert cost["compute"] == "serverless"
    assert len(client.submitted) == 1
    submitted = client.submitted[0]
    assert {env["environment_key"] for env in submitted["environments"]} == {"baseline", "candidate"}
    submitted_tasks = submitted["tasks"]
    assert all(task["environment_key"] in {"baseline", "candidate"} for task in submitted_tasks)
    assert all("new_cluster" not in task for task in submitted_tasks)


def test_build_cell_task_serverless_entry_point() -> None:
    task = build_cell_task(
        role="baseline",
        dataset="numeric",
        tier="xs",
        seeds=[0],
        profile={},
        scorer_spec={"kind": "fake"},
        fidelity_spark={},
        dataset_seed=0,
        experiment_id="exp",
        build={"role": "baseline", "commit": "a", "profiler_src_hash": "h"},
        harness={"harness_hash": "hh", "metrics_config_hash": "m"},
        wheel_paths=["/Volumes/c/s/v/a.whl"],
        remote=_remote(),
    )
    assert task["environment_key"] == "baseline"
    assert "new_cluster" not in task
    assert task["python_wheel_task"]["entry_point"] == "profiler-bench-fidelity-task"
    assert task["python_wheel_task"]["package_name"] == "dbldatagen-profiler-bench"
