"""Spark fixtures for engine tests."""

from collections.abc import Iterator

import pytest
from pyspark.sql import SparkSession


def pytest_configure(config: pytest.Config) -> None:
    """Registers the Spark marker."""
    config.addinivalue_line("markers", "spark: requires a local Spark session")


@pytest.fixture(scope="session")
def spark() -> Iterator[SparkSession]:
    """Provides the active Spark session, or a local session that is stopped afterwards."""
    active = SparkSession.getActiveSession()
    if active is not None:
        active.conf.set("spark.sql.session.timeZone", "UTC")
        yield active
        return
    session = (
        SparkSession.builder.master("local[2]")
        .appName("dbldatagen_profiler_test")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()
