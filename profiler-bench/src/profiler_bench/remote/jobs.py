"""Build multi-task job submit payloads with per-cell clusters and concurrency waves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from profiler_bench.remote.config import PINNED_SPARK_VERSION, runs_root


def new_cluster_spec(
    remote: Mapping[str, Any],
    *,
    experiment_id: str,
    role: str,
    dataset: str,
) -> dict[str, Any]:
    """Returns a single-node job cluster spec pinned to the remote policy defaults.

    Job Compute forbids `spark.databricks.cluster.profile=singleNode`, so single-node is
    expressed as `num_workers=0` plus tags. Autotermination is omitted: job clusters end with the run.
    """
    spark_version = str(remote.get("spark_version", PINNED_SPARK_VERSION))
    node_type = str(remote["node_type_id"])
    return {
        "spark_version": spark_version,
        "spark_conf": {"spark.sql.session.timeZone": "UTC"},
        "aws_attributes": {
            "availability": str(remote["availability"]),
            "first_on_demand": 1,
            "spot_bid_price_percent": 100,
        },
        "node_type_id": node_type,
        "driver_node_type_id": node_type,
        "custom_tags": {
            "profiler_bench_experiment": experiment_id,
            "profiler_bench_role": role,
            "profiler_bench_dataset": dataset,
            "profiler_bench_single_node": "true",
        },
        "enable_elastic_disk": True,
        "policy_id": str(remote["policy_id"]),
        "data_security_mode": "SINGLE_USER",
        "runtime_engine": "STANDARD",
        "num_workers": 0,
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
    """Returns one jobs task that scores every seed for `(role, dataset)`."""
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
            "spark_version": remote["spark_version"],
            "node_type_id": remote["node_type_id"],
            "catalog": remote["catalog"],
            "schema": remote["schema"],
        },
    }
    cell_path = f"{result_dir}/cell.json"
    task: dict[str, Any] = {
        "task_key": cell_task_key(role, dataset),
        "new_cluster": new_cluster_spec(remote, experiment_id=experiment_id, role=role, dataset=dataset),
        "libraries": [{"whl": path} for path in wheel_paths],
        "python_wheel_task": {
            "package_name": "dbldatagen-profiler-bench",
            "entry_point": "profiler-bench-fidelity-task",
            "parameters": ["--cell-json", cell_path],
        },
        "timeout_seconds": int(float(remote.get("run_timeout_s", 6 * 60 * 60))),
        "_cell": cell,
        "_cell_path": cell_path,
    }
    if depends_on:
        task["depends_on"] = [{"task_key": key} for key in depends_on]
    return task


def schedule_waves(task_keys: Sequence[str], cap: int) -> list[dict[str, Any]]:
    """Returns task stubs with `depends_on` so no wave exceeds `cap` concurrent clusters."""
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
) -> dict[str, Any]:
    """Returns a jobs/runs/submit body for one experiment's fidelity cells."""
    capped = apply_wave_dependencies(tasks, int(remote["max_concurrent_clusters"]))
    return {
        "run_name": f"profiler-bench-fidelity-{experiment_id}"[:100],
        "tasks": capped,
        "timeout_seconds": int(float(remote.get("run_timeout_s", 6 * 60 * 60))),
        "format": "MULTI_TASK",
        "idempotency_token": f"profiler-bench-{experiment_id}"[:64],
    }


def cluster_minutes_from_run(run: Mapping[str, Any]) -> float:
    """Estimates total cluster-minutes from a jobs/runs/get payload."""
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
