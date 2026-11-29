"""P1.6k: every local Spark driver binds and advertises loopback."""

from __future__ import annotations

from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from profiler_bench.runner.policy import DEFAULT_POLICY, load_policy
from profiler_bench.runner.spark_conf import LOOPBACK_CONFIGS, fidelity_spark_config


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
