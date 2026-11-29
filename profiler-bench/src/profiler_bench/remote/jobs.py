"""Build multi-task job submit payloads with classic or serverless cells and concurrency waves."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from profiler_bench.remote.config import (
    COMPUTE_CLASSIC,
    COMPUTE_SERVERLESS,
    DEFAULT_ENVIRONMENT_VERSION,
    DEFAULT_TASK_TIMEOUT_S,
    PINNED_SPARK_VERSION,
    runs_root,
)


def environment_spec(
    *,
    wheel_paths: Sequence[str],
    environment_version: str = DEFAULT_ENVIRONMENT_VERSION,
) -> dict[str, Any]:
    """Returns one jobs environment that installs the role's wheels on serverless compute."""
    return {
        "client": str(environment_version),
        "dependencies": list(wheel_paths),
    }


def cell_task_key(role: str, dataset: str) -> str:
    """Returns a Databricks-safe task key for one fidelity cell."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in f"{role}__{dataset}")
    return safe[:100]


def build_cell_task(
    *,
    role: str,
    dataset: str,
    tier: str,
    seeds: Sequence[int],
    profile: Mapping[str, Any],
    scorer_spec: Mapping[str, Any],
    fidelity_spark: Mapping[str, Any],
    dataset_seed: int,
    experiment_id: str,
    build: Mapping[str, Any],
    harness: Mapping[str, Any],
    wheel_paths: Sequence[str],
    remote: Mapping[str, Any],
    depends_on: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Returns one jobs task that scores every seed for `(role, dataset)`.

    Classic compute uses a single-node `new_cluster` plus wheel libraries. Serverless uses a
    per-role jobs environment (`environment_key`) that installs the wheels.
    """
    compute = str(remote.get("compute", COMPUTE_CLASSIC)).lower()
    result_dir = f"{runs_root(dict(remote), experiment_id)}/{role}/{dataset}"
    cell = {
        "experiment_id": experiment_id,
        "role": role,
        "dataset": dataset,
        "tier": tier,
        "seeds": list(seeds),
        "dataset_seed": dataset_seed,
        "profile": dict(profile),
        "scorer": dict(scorer_spec),
        "fidelity_spark": dict(fidelity_spark),
        "build": dict(build),
        "harness": dict(harness),
        "result_dir": result_dir,
        "remote": {
            "compute": compute,
            "environment_version": str(remote.get("environment_version", DEFAULT_ENVIRONMENT_VERSION)),
            "spark_version": str(remote.get("spark_version", PINNED_SPARK_VERSION)),
            "node_type_id": str(remote.get("node_type_id", "serverless" if compute == COMPUTE_SERVERLESS else "")),
            "catalog": remote["catalog"],
            "schema": remote["schema"],
            "cloud": remote.get("cloud"),
        },
    }
    cell_path = f"{result_dir}/cell.json"
    task: dict[str, Any] = {
        "task_key": cell_task_key(role, dataset),
        "python_wheel_task": {
            "package_name": "dbldatagen-profiler-bench",
            "entry_point": "profiler-bench-fidelity-task",
            "parameters": ["--cell-json", cell_path],
        },
        "timeout_seconds": int(float(remote.get("task_timeout_s", DEFAULT_TASK_TIMEOUT_S))),
        "_cell": cell,
        "_cell_path": cell_path,
    }
    if compute == COMPUTE_SERVERLESS:
        task["environment_key"] = role
    else:
        task["new_cluster"] = new_cluster_spec(remote, experiment_id=experiment_id, role=role, dataset=dataset)
        task["libraries"] = [{"whl": path} for path in wheel_paths]
    if depends_on:
        task["depends_on"] = [{"task_key": key} for key in depends_on]
    return task


def schedule_waves(task_keys: Sequence[str], cap: int) -> list[dict[str, Any]]:
    """Returns task stubs with `depends_on` so no wave exceeds `cap` concurrent tasks."""
    if cap < 1:
        raise ValueError("max_concurrent_clusters must be >= 1")
    keys = list(task_keys)
    out: list[dict[str, Any]] = []
    previous: list[str] = []
    for index in range(0, len(keys), cap):
        wave = keys[index : index + cap]
        for key in wave:
            task: dict[str, Any] = {"task_key": key}
            if previous:
                task["depends_on"] = [{"task_key": dep} for dep in previous]
            out.append(task)
        previous = wave
    return out


def apply_wave_dependencies(tasks: Sequence[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Returns a copy of `tasks` with wave `depends_on` edges enforcing `cap`."""
    order = [task["task_key"] for task in tasks]
    deps = {item["task_key"]: item.get("depends_on") for item in schedule_waves(order, cap)}
    out: list[dict[str, Any]] = []
    for task in tasks:
        copied = {key: value for key, value in task.items() if not key.startswith("_")}
        depends = deps.get(task["task_key"])
        if depends:
            copied["depends_on"] = depends
        else:
            copied.pop("depends_on", None)
        out.append(copied)
    return out


def submit_payload(
    *,
    experiment_id: str,
    tasks: Sequence[dict[str, Any]],
    remote: Mapping[str, Any],
    wheels: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Returns a jobs/runs/submit body for one experiment's fidelity cells."""
    compute = str(remote.get("compute", COMPUTE_CLASSIC)).lower()
    capped = apply_wave_dependencies(tasks, int(remote["max_concurrent_clusters"]))
    payload: dict[str, Any] = {
        "run_name": f"profiler-bench-fidelity-{experiment_id}"[:100],
        "tasks": capped,
        "timeout_seconds": int(float(remote.get("run_timeout_s", 6 * 60 * 60))),
        "format": "MULTI_TASK",
        # Include a timestamp so a failed experiment can be resubmitted under the same id.
        "idempotency_token": f"profiler-bench-{experiment_id}-{int(time.time())}"[:64],
    }
    if compute == COMPUTE_SERVERLESS:
        version = str(remote.get("environment_version", DEFAULT_ENVIRONMENT_VERSION))
        roles = sorted({str(task["environment_key"]) for task in capped if task.get("environment_key")})
        payload["environments"] = [
            {
                "environment_key": role,
                "spec": environment_spec(wheel_paths=wheels[role], environment_version=version),
            }
            for role in roles
        ]
    return payload


def cluster_minutes_from_run(run: Mapping[str, Any]) -> float:
    """Estimates total cluster-/task-minutes from a jobs/runs/get payload."""
    tasks = list(run.get("tasks") or [])
    if not tasks:
        start, end = int(run.get("start_time") or 0), int(run.get("end_time") or 0)
        return max(0.0, (end - start) / 60_000.0) if end > start else 0.0
    total_ms = 0.0
    for task in tasks:
        start, end = int(task.get("start_time") or 0), int(task.get("end_time") or 0)
        if end > start:
            total_ms += end - start
        else:
            total_ms += float(task.get("execution_duration") or 0) + float(task.get("setup_duration") or 0)
    return total_ms / 60_000.0


def cloud_spot_availability(cloud: str, availability: str | None = None) -> str:
    """Returns the cloud-specific spot/on-demand availability enum for classic clusters.

    Azure Job Compute expects ``SPOT_WITH_FALLBACK_AZURE``; AWS keeps ``SPOT_WITH_FALLBACK``.
    Explicit ``ON_DEMAND`` (or an already-qualified Azure value) is left unchanged.
    """
    cloud_name = cloud.lower()
    raw = str(availability or "SPOT_WITH_FALLBACK")
    if raw == "ON_DEMAND" or raw.endswith("_AZURE") or raw.endswith("_GCP"):
        return raw
    if cloud_name == "azure":
        if raw == "SPOT_WITH_FALLBACK":
            return "SPOT_WITH_FALLBACK_AZURE"
        if raw == "SPOT":
            return "SPOT_AZURE"
        return raw
    return raw


def new_cluster_spec(
    remote: Mapping[str, Any],
    *,
    experiment_id: str,
    role: str,
    dataset: str,
) -> dict[str, Any]:
    """Returns a classic single-node job cluster spec (pinned DBR, configurable node type)."""
    spark_version = str(remote.get("spark_version", PINNED_SPARK_VERSION))
    node_type = str(remote["node_type_id"])
    cloud = str(remote.get("cloud", "azure")).lower()
    availability = cloud_spot_availability(cloud, str(remote.get("availability", "SPOT_WITH_FALLBACK")))
    spec: dict[str, Any] = {
        "spark_version": spark_version,
        "spark_conf": {"spark.sql.session.timeZone": "UTC"},
        "node_type_id": node_type,
        "driver_node_type_id": node_type,
        "custom_tags": {
            "profiler_bench_experiment": experiment_id,
            "profiler_bench_role": role,
            "profiler_bench_dataset": dataset,
            "profiler_bench_single_node": "true",
        },
        "enable_elastic_disk": True,
        "data_security_mode": "SINGLE_USER",
        "runtime_engine": "STANDARD",
        "num_workers": 0,
        # Job (automated) clusters reject autotermination_minutes; omit it.
    }
    if cloud == "aws":
        spec["aws_attributes"] = {
            "availability": availability,
            "first_on_demand": 1,
            "spot_bid_price_percent": 100,
        }
    else:
        # Azure (default) and other non-AWS clouds use azure_attributes for spot/on-demand.
        # Job Compute policy pins spot_bid_max_price to 100 (not -1).
        azure: dict[str, Any] = {
            "availability": availability,
            "first_on_demand": 1,
        }
        if availability != "ON_DEMAND":
            azure["spot_bid_max_price"] = int(remote.get("spot_bid_max_price", 100))
        spec["azure_attributes"] = azure
    policy_id = str(remote.get("policy_id") or "").strip()
    if policy_id:
        spec["policy_id"] = policy_id
    return spec
