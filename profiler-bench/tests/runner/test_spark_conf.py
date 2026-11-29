"""P1.6k: every local Spark driver binds and advertises loopback."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from pyspark.sql import SparkSession

from profiler_bench.runner import spark_conf
from profiler_bench.runner.policy import DEFAULT_POLICY, load_policy
from profiler_bench.runner.spark_conf import LOOPBACK_CONFIGS, active_spark, fidelity_spark_config


TWICE_DEFAULT_MAX_DIRECT_RESULT_SIZE = 2 * 1024 * 1024
LOOPBACK = {"spark.driver.bindAddress": "127.0.0.1", "spark.driver.host": "127.0.0.1"}


def test_fidelity_config_pins_loopback() -> None:
    assert LOOPBACK_CONFIGS == LOOPBACK
    assert LOOPBACK.items() <= fidelity_spark_config()["configs"].items()


@pytest.mark.parametrize("policy_path", [DEFAULT_POLICY, DEFAULT_POLICY.with_name("data_volume.json")])
def test_speed_policy_pins_loopback(policy_path: Path) -> None:
    assert LOOPBACK.items() <= load_policy(policy_path)["spark"]["configs"].items()


def test_collect_above_max_direct_result_size(spark: SparkSession) -> None:
    assert spark.conf.get("spark.driver.host") == "127.0.0.1"
    assert spark.sparkContext.getConf().get("spark.task.maxDirectResultSize") is None
    rows = (
        spark.range(1, numPartitions=1)
        .selectExpr(f"repeat('x', {TWICE_DEFAULT_MAX_DIRECT_RESULT_SIZE}) AS s")
        .collect()
    )
    assert len(rows[0]["s"]) == TWICE_DEFAULT_MAX_DIRECT_RESULT_SIZE


class _Conf:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values

    def get(self, key: str, default: str | None = None) -> str | None:
        return self.values.get(key, default)


class _Session:
    def __init__(self, values: dict[str, str]) -> None:
        self.conf = _Conf(values)


def _activate(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> _Session:
    session = _Session(values)
    monkeypatch.delenv("DATABRICKS_RUNTIME_VERSION", raising=False)
    monkeypatch.setattr(spark_conf.SparkSession, "getActiveSession", staticmethod(lambda: session))
    return session


@pytest.mark.parametrize(
    "values",
    [
        {"spark.master": "local[4]", "spark.driver.host": "10.8.0.5"},
        {"spark.master": "local", "spark.driver.host": "127.0.0.1", "spark.driver.bindAddress": "0.0.0.0"},
        {"spark.master": "local[*]"},
    ],
)
def test_active_spark_rejects_non_loopback_local_session(
    monkeypatch: pytest.MonkeyPatch, values: dict[str, str]
) -> None:
    _activate(monkeypatch, values)
    with pytest.raises(RuntimeError, match="active local SparkSession"):
        active_spark()


@pytest.mark.parametrize(
    "values",
    [
        {"spark.master": "local[2]", "spark.driver.host": "127.0.0.1"},
        {"spark.master": "spark://10.0.0.1:7077", "spark.driver.host": "10.0.0.1"},
        {"spark.driver.host": "10.0.0.1"},
    ],
)
def test_active_spark_returns_loopback_or_non_local_session(
    monkeypatch: pytest.MonkeyPatch, values: dict[str, str]
) -> None:
    session = _activate(monkeypatch, values)
    assert active_spark() is cast(SparkSession, session)
    assert session.conf.values == values


def test_active_spark_accepts_the_test_session(spark: SparkSession) -> None:
    assert active_spark() is spark


SINGLE_NODE = {"spark.master": "local[*, 4]", "spark.driver.host": "10.1.2.3"}


def test_active_spark_rejects_single_node_master_off_databricks(monkeypatch: pytest.MonkeyPatch) -> None:
    _activate(monkeypatch, SINGLE_NODE)
    with pytest.raises(RuntimeError, match="active local SparkSession"):
        active_spark()


def test_active_spark_exempts_databricks_runtime_env(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _activate(monkeypatch, SINGLE_NODE)
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "15.4")
    assert active_spark() is cast(SparkSession, session)


def test_active_spark_exempts_databricks_cluster_conf(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _activate(monkeypatch, {**SINGLE_NODE, "spark.databricks.clusterUsageTags.clusterId": "0101-abc"})
    assert active_spark() is cast(SparkSession, session)
