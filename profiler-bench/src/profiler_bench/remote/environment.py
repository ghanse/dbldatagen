"""Environment identity for local vs Databricks fidelity samples."""

from __future__ import annotations

import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from profiler_bench.remote.config import BACKEND_DATABRICKS, BACKEND_LOCAL, PINNED_SPARK_VERSION


ENVIRONMENT_PACKAGES = ("pyspark", "numpy", "pandas", "scikit-learn", "pyarrow")


def package_versions() -> dict[str, str]:
    """Returns installed versions of the fidelity-relevant libraries."""
    versions: dict[str, str] = {}
    for package in ENVIRONMENT_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "missing"
    return versions


def local_fidelity_environment() -> dict[str, Any]:
    """Returns the environment fingerprint stored on local fidelity samples and cache keys."""
    return {
        "backend": BACKEND_LOCAL,
        "python": platform.python_version(),
        **package_versions(),
    }


def remote_fidelity_environment(
    *,
    spark_version: str = PINNED_SPARK_VERSION,
    node_type_id: str,
    spark_conf: dict[str, Any] | None = None,
    reported: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Returns the environment fingerprint for a Databricks fidelity cell.

    `reported` carries versions collected on the cluster (Spark/Scala/Java/Python/libs).
    """
    env: dict[str, Any] = {
        "backend": BACKEND_DATABRICKS,
        "spark_version": spark_version,
        "node_type_id": node_type_id,
        "spark_conf": dict(spark_conf or {"spark.sql.session.timeZone": "UTC"}),
    }
    if reported:
        env.update({key: reported[key] for key in sorted(reported)})
    return env


def environment_backend(environment: dict[str, Any] | None) -> str:
    """Returns the backend label from an environment mapping."""
    if not environment:
        return BACKEND_LOCAL
    return str(environment.get("backend", BACKEND_LOCAL))


def refuse_backend_mix(records: list[dict[str, Any]], expected_backend: str) -> str | None:
    """Returns an error reason when fidelity records mix backends or disagree with `expected_backend`."""
    backends: set[str] = set()
    for record in records:
        env = record.get("environment")
        backend = str(record.get("backend") or environment_backend(env if isinstance(env, dict) else None))
        backends.add(backend)
    if not backends:
        return None
    if len(backends) > 1:
        return f"fidelity backend mix: {sorted(backends)}"
    actual = next(iter(backends))
    if actual != expected_backend:
        return f"fidelity backend {actual!r} does not match run backend {expected_backend!r}"
    return None
