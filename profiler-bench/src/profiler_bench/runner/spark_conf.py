"""Fixed local SparkSession configuration for speed and fidelity workers."""

from __future__ import annotations

import os
import re
from typing import Any

from pyspark.sql import SparkSession


DEFAULT_FIDELITY_DRIVER_MEMORY = "8g"
DEFAULT_FIDELITY_MASTER = "local[2]"
EXPERIMENT_FIDELITY_MASTER = "local[4]"
LOOPBACK = "127.0.0.1"
DATABRICKS_CLUSTER_ID = "spark.databricks.clusterUsageTags.clusterId"
LOOPBACK_CONFIGS = {"spark.driver.bindAddress": LOOPBACK, "spark.driver.host": LOOPBACK}


def build_spark(policy: dict[str, Any], *, app_name: str = "profiler-bench-rsi") -> SparkSession:
    """Returns a local SparkSession with the policy's fixed configuration."""
    spark_policy = policy.get("spark", {})
    master = str(spark_policy.get("master", "local[2]"))
    configs = dict(spark_policy.get("configs", {}))
    return _session(master=master, configs=configs, app_name=app_name)


def fidelity_spark_config(
    *,
    driver_memory: str = DEFAULT_FIDELITY_DRIVER_MEMORY,
    master: str = DEFAULT_FIDELITY_MASTER,
) -> dict[str, Any]:
    """Returns the fixed Spark config used by fidelity workers (not speed timing).

    The driver binds and advertises loopback. Task results above `spark.task.maxDirectResultSize` are fetched
    from the block manager at its advertised address; by default that is the first non-loopback interface (for
    example a VPN tunnel), and when that address goes away mid-run every such fetch fails with `TaskResultLost`.
    """
    return {
        "master": master,
        "configs": {
            **LOOPBACK_CONFIGS,
            "spark.driver.memory": driver_memory,
            "spark.sql.shuffle.partitions": str(local_shuffle_partitions(master)),
            "spark.sql.session.timeZone": "UTC",
            "spark.ui.enabled": "false",
        },
    }


def build_fidelity_spark(
    fidelity_spark: dict[str, Any],
    *,
    app_name: str = "profiler-bench-fidelity",
) -> SparkSession:
    """Returns a local SparkSession with the recorded fidelity configuration."""
    master = str(fidelity_spark.get("master", DEFAULT_FIDELITY_MASTER))
    configs = dict(fidelity_spark.get("configs", {}))
    return _session(master=master, configs=configs, app_name=app_name)


def active_spark() -> SparkSession:
    """Returns the active SparkSession, or a new local one whose driver binds and advertises loopback.

    An active local session must already be on loopback. The driver address settings cannot be changed after
    startup, so a local session bound elsewhere raises `RuntimeError`. Non-local sessions are returned as they are.
    """
    active = SparkSession.getActiveSession()
    if active is not None:
        require_loopback(active)
        return active
    builder = SparkSession.builder
    for key, value in LOOPBACK_CONFIGS.items():
        builder = builder.config(key, value)
    return builder.getOrCreate()


def require_loopback(session: SparkSession) -> None:
    """Raises `RuntimeError` when a local `session` binds or advertises a non-loopback driver address.

    Databricks runtimes are exempt: single-node clusters report a `local[...]` master but are not on loopback.
    """
    if "DATABRICKS_RUNTIME_VERSION" in os.environ or session.conf.get(DATABRICKS_CLUSTER_ID, None):
        return
    master = session.conf.get("spark.master", None) or ""
    if re.fullmatch(r"local(\[.*\])?", master.strip()) is None:
        return
    host = session.conf.get("spark.driver.host", None)
    bind = session.conf.get("spark.driver.bindAddress", None) or host
    if host != LOOPBACK or bind != LOOPBACK:
        raise RuntimeError(
            f"active local SparkSession uses driver host {host!r} and bind address {bind!r}; "
            f"stop it and start one with {LOOPBACK_CONFIGS}"
        )


def local_shuffle_partitions(master: str) -> int:
    """Returns a shuffle partition count sized for a local[*]/local[N] master."""
    match = re.fullmatch(r"local\[(\d+)\]", master.strip())
    if match is not None:
        return max(1, int(match.group(1)))
    return 2


def _session(*, master: str, configs: dict[str, Any], app_name: str) -> SparkSession:
    builder = SparkSession.builder.master(master).appName(app_name)
    for key, value in configs.items():
        builder = builder.config(str(key), str(value))
    return builder.getOrCreate()
