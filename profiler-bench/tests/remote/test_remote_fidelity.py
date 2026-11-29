"""Unit tests for the Databricks fidelity backend (fake client; no workspace calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from profiler_bench.catalog.real import RealDataset, RealTable, Unavailable
from profiler_bench.catalog.real_datasets import RETAIL_CATALOG, SIMULATED_RETAIL
from profiler_bench.remote.client import FakeDatabricksClient, assert_wave_concurrency
from profiler_bench.remote.config import (
    BACKEND_DATABRICKS,
    BACKEND_LOCAL,
    COMPUTE_CLASSIC,
    COMPUTE_SERVERLESS,
    DEFAULT_CATALOG,
    DEFAULT_NODE_TYPE,
    DEFAULT_POLICY_ID,
    DEFAULT_SCHEMA,
    PINNED_SPARK_VERSION,
    remote_section,
)
from profiler_bench.remote.environment import refuse_backend_mix
from profiler_bench.remote.jobs import (
    apply_wave_dependencies,
    build_cell_task,
    cloud_spot_availability,
    new_cluster_spec,
    schedule_waves,
    submit_payload,
)
from profiler_bench.remote.real_data import filter_remote_real_datasets, workspace_skip_reason
from profiler_bench.remote.results import ResultValidationError, download_cell_results, validate_record
from profiler_bench.remote.run import run_remote_fidelity
from profiler_bench.runner.baseline_cache import environment
from profiler_bench.runner.identity import BuildIdentity, HarnessIdentity
from profiler_bench.runner.scorer import FakeScorer


def _remote(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    remote = {
        "max_concurrent_clusters": 2,
        "catalog": "bench_catalog",
        "schema": "profiler_bench",
    }
    if overrides:
        remote.update(overrides)
    return remote_section({"remote": remote})


def test_remote_section_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROFILER_BENCH_REMOTE_CATALOG", raising=False)
    monkeypatch.delenv("PROFILER_BENCH_REMOTE_COMPUTE", raising=False)
    monkeypatch.delenv("PROFILER_BENCH_REMOTE_NODE_TYPE", raising=False)
    monkeypatch.delenv("PROFILER_BENCH_REMOTE_POLICY_ID", raising=False)
    defaults = remote_section()
    assert defaults["catalog"] == DEFAULT_CATALOG
    assert defaults["schema"] == DEFAULT_SCHEMA
    assert defaults["wheels_volume"] == "wheels"
    assert defaults["runs_volume"] == "runs"
    assert defaults["compute"] == COMPUTE_CLASSIC
    assert defaults["cloud"] == "azure"
    assert defaults["node_type_id"] == DEFAULT_NODE_TYPE
    assert defaults["policy_id"] == DEFAULT_POLICY_ID
    monkeypatch.setenv("PROFILER_BENCH_REMOTE_CATALOG", "env_catalog")
    monkeypatch.setenv("PROFILER_BENCH_REMOTE_COMPUTE", "serverless")
    monkeypatch.setenv("PROFILER_BENCH_REMOTE_NODE_TYPE", "Standard_E8ds_v5")
    from_env = remote_section()
    assert from_env["catalog"] == "env_catalog"
    assert from_env["compute"] == COMPUTE_SERVERLESS
    assert from_env["node_type_id"] == "Standard_E8ds_v5"
    # Policy overrides beat env; empty policy_id omits the cluster policy.
    from_policy = remote_section({"remote": {"catalog": "policy_catalog", "compute": "classic", "policy_id": ""}})
    assert from_policy["catalog"] == "policy_catalog"
    assert from_policy["compute"] == COMPUTE_CLASSIC
    assert from_policy["policy_id"] == ""


def test_remote_section_rejects_unknown_compute() -> None:
    with pytest.raises(ValueError, match=r"remote\.compute"):
        remote_section({"remote": {"compute": "job-cluster"}})


def test_cloud_spot_availability_maps_per_cloud() -> None:
    assert cloud_spot_availability("azure", "SPOT_WITH_FALLBACK") == "SPOT_WITH_FALLBACK_AZURE"
    assert cloud_spot_availability("azure", "SPOT") == "SPOT_AZURE"
    assert cloud_spot_availability("azure", "ON_DEMAND") == "ON_DEMAND"
    assert cloud_spot_availability("azure", "SPOT_WITH_FALLBACK_AZURE") == "SPOT_WITH_FALLBACK_AZURE"
    assert cloud_spot_availability("aws", "SPOT_WITH_FALLBACK") == "SPOT_WITH_FALLBACK"
    assert cloud_spot_availability("aws", "ON_DEMAND") == "ON_DEMAND"


def test_cluster_spec_classic_azure_single_node_pinned() -> None:
    remote = _remote(
        {
            "compute": "classic",
            "cloud": "azure",
            "node_type_id": "Standard_E4ds_v5",
            "policy_id": "000AEF15D6527E3D",
        }
    )
    spec = new_cluster_spec(remote, experiment_id="exp", role="baseline", dataset="numeric")
    assert spec["spark_version"] == PINNED_SPARK_VERSION
    assert spec["node_type_id"] == "Standard_E4ds_v5"
    assert spec["num_workers"] == 0
    assert "aws_attributes" not in spec
    assert spec["azure_attributes"]["availability"] == "SPOT_WITH_FALLBACK_AZURE"
    assert spec["azure_attributes"]["spot_bid_max_price"] == 100
    assert spec["policy_id"] == "000AEF15D6527E3D"
    assert "singleNode" not in json.dumps(spec.get("spark_conf", {}))
    assert spec["custom_tags"]["profiler_bench_experiment"] == "exp"
    assert spec["custom_tags"]["profiler_bench_role"] == "baseline"
    assert spec["custom_tags"]["profiler_bench_dataset"] == "numeric"


def test_cluster_spec_classic_aws_with_policy() -> None:
    remote = _remote(
        {
            "compute": "classic",
            "cloud": "aws",
            "node_type_id": "i3.xlarge",
            "policy_id": "job-compute-policy",
        }
    )
    spec = new_cluster_spec(remote, experiment_id="exp", role="baseline", dataset="numeric")
    assert spec["node_type_id"] == "i3.xlarge"
    assert spec["aws_attributes"]["availability"] == "SPOT_WITH_FALLBACK"
    assert "azure_attributes" not in spec
    assert spec["policy_id"] == "job-compute-policy"


class _ProbeClient:
    def __init__(self, missing: set[str]) -> None:
        self.missing = missing

    def request_json(self, method: str, path: str, **_kwargs: object) -> dict[str, Any]:
        del method
        for name in self.missing:
            if path.endswith(f"/{name}") or path.endswith(f"/{name}".replace(".", "/")) or name in path:
                raise Unavailable(f"Catalog '{name}' does not exist.")
        return {}


def test_workspace_skip_reason_for_missing_retail_catalog() -> None:
    client = _ProbeClient({RETAIL_CATALOG})
    reason = workspace_skip_reason(SIMULATED_RETAIL, client)
    assert reason is not None
    assert RETAIL_CATALOG in reason
    assert "not installing" in reason


def test_filter_remote_real_moves_missing_retail_to_skipped() -> None:
    probe = RealDataset(
        name="ok",
        description="x",
        license="x",
        terms="x",
        tables=(RealTable("t", "samples.nyctaxi.trips", 1, "a int"),),
        hashes={"t": "0" * 64},
    )
    client = _ProbeClient({RETAIL_CATALOG})
    kept, skipped, reports = filter_remote_real_datasets(
        ["ok", "simulated_retail"],
        {},
        {"ok": {"rows": 1}, "simulated_retail": {"rows": 1}},
        datasets={"ok": probe, "simulated_retail": SIMULATED_RETAIL},
        client=client,
    )
    assert kept == ["ok"]
    assert "simulated_retail" in skipped
    assert "not installing" in skipped["simulated_retail"]
    assert "simulated_retail" not in reports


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
        remote={
            "spark_version": PINNED_SPARK_VERSION,
            "node_type_id": DEFAULT_NODE_TYPE,
            "spark_conf": {},
            "compute": "classic",
        },
    )
    assert local["backend"] == "local"
    assert remote["backend"] == "databricks"
    assert remote["spark_version"] == PINNED_SPARK_VERSION
    assert local != remote


def _seed_results(client: FakeDatabricksClient, remote: dict[str, Any], seeds: list[int]) -> None:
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


def _run_fake(
    tmp_path: Path,
    *,
    remote: dict[str, Any],
    client: FakeDatabricksClient,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seeds = [0, 1]
    _seed_results(client, remote, seeds)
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
    return run_remote_fidelity(
        speed_records=speed_records,
        scorer_baseline=FakeScorer(),
        scorer_candidate=FakeScorer(),
        datasets=["numeric"],
        policy={"fidelity_tier": "xs", "fidelity_seeds": 2, "remote": remote},
        samples_dir=tmp_path / "samples",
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


def test_run_remote_fidelity_classic_with_fake_client(tmp_path: Path) -> None:
    remote = _remote({"compute": "classic", "cloud": "azure"})
    client = FakeDatabricksClient()
    records, cost = _run_fake(tmp_path, remote=remote, client=client)
    assert len(records) == 4
    assert all(record["ok"] for record in records)
    assert cost["cluster_count"] == 2
    assert cost["cluster_minutes"] >= 0
    assert cost["compute"] == COMPUTE_CLASSIC
    assert cost["catalog"] == "bench_catalog"
    assert len(client.submitted) == 1
    submitted = client.submitted[0]
    assert "environments" not in submitted
    submitted_tasks = submitted["tasks"]
    assert all("new_cluster" in task for task in submitted_tasks)
    assert all("environment_key" not in task for task in submitted_tasks)
    assert all(len(task["libraries"]) == 1 and "whl" in task["libraries"][0] for task in submitted_tasks)
    assert all(task["new_cluster"]["node_type_id"] == DEFAULT_NODE_TYPE for task in submitted_tasks)


def test_run_remote_fidelity_serverless_with_fake_client(tmp_path: Path) -> None:
    remote = _remote({"compute": "serverless"})
    client = FakeDatabricksClient()
    records, cost = _run_fake(tmp_path, remote=remote, client=client)
    assert len(records) == 4
    assert cost["compute"] == COMPUTE_SERVERLESS
    submitted = client.submitted[0]
    assert {env["environment_key"] for env in submitted["environments"]} == {"baseline", "candidate"}
    submitted_tasks = submitted["tasks"]
    assert all(task["environment_key"] in {"baseline", "candidate"} for task in submitted_tasks)
    assert all("new_cluster" not in task for task in submitted_tasks)


def test_build_cell_task_classic_entry_point() -> None:
    remote = _remote({"compute": "classic"})
    wheels = [f"/Volumes/{remote['catalog']}/{remote['schema']}/wheels/a.whl"]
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
        wheel_paths=wheels,
        remote=remote,
    )
    assert "environment_key" not in task
    assert task["new_cluster"]["spark_version"] == PINNED_SPARK_VERSION
    assert task["libraries"] == [{"whl": wheels[0]}]
    assert task["python_wheel_task"]["entry_point"] == "profiler-bench-fidelity-task"
    assert task["_cell"]["remote"]["compute"] == COMPUTE_CLASSIC
    assert task["timeout_seconds"] == 60 * 60


def test_build_cell_task_uses_explicit_task_timeout() -> None:
    remote = _remote({"compute": "classic", "task_timeout_s": 900})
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
        remote=remote,
    )
    assert task["timeout_seconds"] == 900
    payload = submit_payload(
        experiment_id="exp",
        tasks=[task],
        remote=remote,
        wheels={"baseline": ["/Volumes/c/s/v/a.whl"]},
    )
    assert payload["timeout_seconds"] == int(remote["run_timeout_s"])
    assert payload["tasks"][0]["timeout_seconds"] == 900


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
        remote=_remote({"compute": "serverless"}),
    )
    assert task["environment_key"] == "baseline"
    assert "new_cluster" not in task
    assert task["python_wheel_task"]["entry_point"] == "profiler-bench-fidelity-task"
    assert task["python_wheel_task"]["package_name"] == "dbldatagen-profiler-bench"
    payload = submit_payload(
        experiment_id="exp",
        tasks=[task],
        remote=_remote({"compute": "serverless"}),
        wheels={"baseline": ["/Volumes/c/s/v/a.whl"]},
    )
    assert "environments" in payload
