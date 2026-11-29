"""Pinned remote fidelity defaults for the FEVM workspace."""

from __future__ import annotations

from typing import Any


BACKEND_LOCAL = "local"
BACKEND_DATABRICKS = "databricks"
FIDELITY_BACKENDS = (BACKEND_LOCAL, BACKEND_DATABRICKS)

# Exact DBR 18 LTS key from the workspace spark-versions API (Scala 2.13 / Spark 4.1.0).
PINNED_SPARK_VERSION = "18.x-scala2.13"
DEFAULT_NODE_TYPE = "i3.xlarge"
DEFAULT_POLICY_ID = "0002B6975ADD0D72"  # Job Compute
DEFAULT_AVAILABILITY = "SPOT_WITH_FALLBACK"
DEFAULT_AUTOTERMINATION_MINUTES = 30
DEFAULT_MAX_CONCURRENT_CLUSTERS = 24
DEFAULT_ENVIRONMENT_VERSION = "4"

DEFAULT_CATALOG = "gh_ws_001_catalog"
DEFAULT_SCHEMA = "profiler_bench"
WHEELS_VOLUME = "wheels"
RUNS_VOLUME = "runs"

PROFILE_ENV = "PROFILER_BENCH_DATABRICKS_PROFILE"
DEFAULT_POLL_SECONDS = 15.0
DEFAULT_RUN_TIMEOUT_S = 6 * 60 * 60

# Remote real datasets use the full export with the same 3-way split; no local 50k subset.
REMOTE_REAL_SUBSET_CAP: int | None = None
REMOTE_REAL_SUBSET_METHOD = "none"


def remote_section(policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Returns effective remote settings, overlaying `policy["remote"]` on the pinned defaults."""
    overrides = dict((policy or {}).get("remote") or {})
    return {
        "max_concurrent_clusters": int(overrides.get("max_concurrent_clusters", DEFAULT_MAX_CONCURRENT_CLUSTERS)),
        "spark_version": str(overrides.get("spark_version", PINNED_SPARK_VERSION)),
        "environment_version": str(overrides.get("environment_version", DEFAULT_ENVIRONMENT_VERSION)),
        "node_type_id": str(overrides.get("node_type_id", DEFAULT_NODE_TYPE)),
        "policy_id": str(overrides.get("policy_id", DEFAULT_POLICY_ID)),
        "availability": str(overrides.get("availability", DEFAULT_AVAILABILITY)),
        "autotermination_minutes": int(overrides.get("autotermination_minutes", DEFAULT_AUTOTERMINATION_MINUTES)),
        "catalog": str(overrides.get("catalog", DEFAULT_CATALOG)),
        "schema": str(overrides.get("schema", DEFAULT_SCHEMA)),
        "wheels_volume": str(overrides.get("wheels_volume", WHEELS_VOLUME)),
        "runs_volume": str(overrides.get("runs_volume", RUNS_VOLUME)),
        "result_retention_days": int(overrides.get("result_retention_days", 14)),
        "poll_seconds": float(overrides.get("poll_seconds", DEFAULT_POLL_SECONDS)),
        "run_timeout_s": float(overrides.get("run_timeout_s", DEFAULT_RUN_TIMEOUT_S)),
        "compute": str(overrides.get("compute", "serverless")),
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
