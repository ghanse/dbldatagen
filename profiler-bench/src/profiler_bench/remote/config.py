"""Configurable remote fidelity defaults (no workspace-specific hosts or catalogs).

Profile: ``PROFILER_BENCH_DATABRICKS_PROFILE`` (falls back to ``DATABRICKS_CONFIG_PROFILE``,
then ``DEFAULT``). Catalog / schema / volume names come from ``policy["remote"]`` or env,
with the documented defaults below. Compute is ``classic`` (single-node job cluster per
cell; pinned DBR; configurable node type; Azure classic default ``Standard_E4ds_v5``) or
``serverless`` (jobs environments; tasks record the actual Spark version they ran).
"""

from __future__ import annotations

import os
from typing import Any


BACKEND_LOCAL = "local"
BACKEND_DATABRICKS = "databricks"
FIDELITY_BACKENDS = (BACKEND_LOCAL, BACKEND_DATABRICKS)

COMPUTE_CLASSIC = "classic"
COMPUTE_SERVERLESS = "serverless"
COMPUTE_MODES = (COMPUTE_CLASSIC, COMPUTE_SERVERLESS)

# Exact DBR 18 LTS key as reported by clusters/spark-versions on the Azure target workspace.
PINNED_SPARK_VERSION = "18.x-scala2.13"
# Human-readable label for the pin above (Spark 4.1.0 / Scala 2.13), recorded in run.json.
PINNED_SPARK_VERSION_LABEL = "18 LTS (Scala 2.13, Spark 4.1.0)"
# Azure classic default; override via policy.remote.node_type_id (e.g. i3.xlarge on AWS).
DEFAULT_NODE_TYPE = "Standard_E4ds_v5"
DEFAULT_CLOUD = "azure"
DEFAULT_AVAILABILITY = "SPOT_WITH_FALLBACK"
DEFAULT_AUTOTERMINATION_MINUTES = 30
DEFAULT_MAX_CONCURRENT_CLUSTERS = 24
DEFAULT_ENVIRONMENT_VERSION = "4"
DEFAULT_COMPUTE = COMPUTE_CLASSIC

# Documented default catalog for the Azure target workspace; override via policy/env.
DEFAULT_CATALOG = "gh_workspace_001"
DEFAULT_SCHEMA = "profiler_bench"
WHEELS_VOLUME = "wheels"
RUNS_VOLUME = "runs"
# Azure Job Compute policy id (optional; omit via empty PROFILER_BENCH_REMOTE_POLICY_ID).
DEFAULT_POLICY_ID = "000AEF15D6527E3D"

PROFILE_ENV = "PROFILER_BENCH_DATABRICKS_PROFILE"
CATALOG_ENV = "PROFILER_BENCH_REMOTE_CATALOG"
SCHEMA_ENV = "PROFILER_BENCH_REMOTE_SCHEMA"
WHEELS_VOLUME_ENV = "PROFILER_BENCH_REMOTE_WHEELS_VOLUME"
RUNS_VOLUME_ENV = "PROFILER_BENCH_REMOTE_RUNS_VOLUME"
COMPUTE_ENV = "PROFILER_BENCH_REMOTE_COMPUTE"
NODE_TYPE_ENV = "PROFILER_BENCH_REMOTE_NODE_TYPE"
CLOUD_ENV = "PROFILER_BENCH_REMOTE_CLOUD"
POLICY_ID_ENV = "PROFILER_BENCH_REMOTE_POLICY_ID"

DEFAULT_POLL_SECONDS = 15.0
DEFAULT_RUN_TIMEOUT_S = 6 * 60 * 60
# Per-task Jobs timeout: fail a hung cell fast instead of waiting for the run-level cap.
DEFAULT_TASK_TIMEOUT_S = 60 * 60

# Remote real datasets use the full export with the same 3-way split; no local 50k subset.
REMOTE_REAL_SUBSET_CAP: int | None = None
REMOTE_REAL_SUBSET_METHOD = "none"


def _pick(overrides: dict[str, Any], key: str, env: str, default: str) -> str:
    if key in overrides and overrides[key] is not None and str(overrides[key]) != "":
        return str(overrides[key])
    value = os.environ.get(env)
    if value:
        return value
    return default


def remote_section(policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Returns effective remote settings, overlaying `policy["remote"]` and env on defaults."""
    overrides = dict((policy or {}).get("remote") or {})
    compute = _pick(overrides, "compute", COMPUTE_ENV, DEFAULT_COMPUTE).lower()
    if compute not in COMPUTE_MODES:
        raise ValueError(f"remote.compute must be one of {COMPUTE_MODES}, got {compute!r}")
    cloud = _pick(overrides, "cloud", CLOUD_ENV, DEFAULT_CLOUD).lower()
    # Empty policy_id in policy or env intentionally omits the cluster policy.
    if "policy_id" in overrides and overrides["policy_id"] is not None:
        policy_id = str(overrides["policy_id"])
    elif POLICY_ID_ENV in os.environ:
        policy_id = os.environ[POLICY_ID_ENV]
    else:
        policy_id = DEFAULT_POLICY_ID
    return {
        "max_concurrent_clusters": int(overrides.get("max_concurrent_clusters", DEFAULT_MAX_CONCURRENT_CLUSTERS)),
        "spark_version": str(overrides.get("spark_version", PINNED_SPARK_VERSION)),
        "environment_version": str(overrides.get("environment_version", DEFAULT_ENVIRONMENT_VERSION)),
        "node_type_id": _pick(overrides, "node_type_id", NODE_TYPE_ENV, DEFAULT_NODE_TYPE),
        "policy_id": policy_id,
        "cloud": cloud,
        "availability": str(overrides.get("availability", DEFAULT_AVAILABILITY)),
        "autotermination_minutes": int(overrides.get("autotermination_minutes", DEFAULT_AUTOTERMINATION_MINUTES)),
        "catalog": _pick(overrides, "catalog", CATALOG_ENV, DEFAULT_CATALOG),
        "schema": _pick(overrides, "schema", SCHEMA_ENV, DEFAULT_SCHEMA),
        "wheels_volume": _pick(overrides, "wheels_volume", WHEELS_VOLUME_ENV, WHEELS_VOLUME),
        "runs_volume": _pick(overrides, "runs_volume", RUNS_VOLUME_ENV, RUNS_VOLUME),
        "result_retention_days": int(overrides.get("result_retention_days", 14)),
        "poll_seconds": float(overrides.get("poll_seconds", DEFAULT_POLL_SECONDS)),
        "run_timeout_s": float(overrides.get("run_timeout_s", DEFAULT_RUN_TIMEOUT_S)),
        "task_timeout_s": float(overrides.get("task_timeout_s", DEFAULT_TASK_TIMEOUT_S)),
        "compute": compute,
    }


def volume_path(catalog: str, schema: str, volume: str, *parts: str) -> str:
    """Returns a Unity Catalog volume path (`/Volumes/<catalog>/<schema>/<volume>/...`)."""
    base = f"/Volumes/{catalog}/{schema}/{volume}"
    if not parts:
        return base
    return base + "/" + "/".join(part.strip("/") for part in parts)


def wheels_root(remote: dict[str, Any], experiment_id: str, role: str) -> str:
    """Returns the volume directory for one role's wheels."""
    return volume_path(remote["catalog"], remote["schema"], remote["wheels_volume"], experiment_id, role)


def runs_root(remote: dict[str, Any], experiment_id: str) -> str:
    """Returns the volume directory for one experiment's fidelity results."""
    return volume_path(remote["catalog"], remote["schema"], remote["runs_volume"], experiment_id)
