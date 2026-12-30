"""Independent REAL-data audit of composition support and closed numeric fields."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pyspark.sql import SparkSession

from dbldatagen_profiler.engines.spark import profile_tables
from profiler_bench.fidelity.privacy import _unexpected_profile_strings
from profiler_bench.fidelity.text_composition import composition_violations


def test_guard_counts_real_source_values_and_rejects_forged_support(spark: SparkSession) -> None:
    frame = spark.createDataFrame([("Abcd there, 1234567890 please!",)] * 20, ["comment"])
    profile = profile_tables({"t": frame}, features={"text_composition"})
    table = profile.tables[0]
    assert table.columns[0].string is not None and table.columns[0].string.composition is not None
    assert composition_violations(table, frame, 10) == {}
    assert _unexpected_profile_strings(profile, {"t": frame}) == {}
    # The profile claims twenty supporting values, but the REAL data has only one matching row.
    changed = spark.createDataFrame([("Abcd there, 1234567890 please!",)] + [("",)] * 19, ["comment"])
    assert composition_violations(table, changed, 10)
    # Plenty of tokens from one source value still fail the source-value threshold.
    repeated = spark.createDataFrame([("Abcd " * 1000,)] + [("",)] * 19, ["comment"])
    assert composition_violations(table, repeated, 10)


@pytest.mark.parametrize("key,value", [("secret", 42), ("secret", "literal words"), ("letters", "literal words")])
def test_guard_rejects_unknown_numeric_keys_and_strings(key: str, value: object, spark: SparkSession) -> None:
    frame = spark.createDataFrame([("Hello there, call 1234567890 please!",)] * 20, ["comment"])
    profile = profile_tables({"t": frame}, features={"text_composition"})
    data = deepcopy(profile.model_dump(mode="json"))
    data["tables"][0]["columns"][0]["string"]["composition"][key] = value
    assert _unexpected_profile_strings(profile, {"t": frame}, data=data)
