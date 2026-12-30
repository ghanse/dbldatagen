"""Independent REAL-data audit of composition support and closed numeric fields."""

from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from copy import deepcopy

import pytest
from pyspark import cloudpickle
from pyspark.sql import SparkSession

from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.model import ColumnProfile, LogicalType, PrivacyPolicy, ValueTreatment
from profiler_bench.fidelity.privacy import _unexpected_profile_strings
from profiler_bench.fidelity.text_composition import _measurement_function, composition_violations, measurements


def test_executor_measurement_function_needs_no_benchmark_package_data(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = cloudpickle.dumps(_measurement_function(("letters", "digits", "value_length")))
    original_import = builtins.__import__

    def no_benchmark_import(
        name: str,
        global_vars: Mapping[str, object] | None = None,
        local_vars: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> object:
        if name.startswith("profiler_bench"):
            raise AssertionError(f"executor imported benchmark package: {name}")
        return original_import(name, global_vars, local_vars, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", no_benchmark_import)
    restored = cloudpickle.loads(payload)
    assert restored("Ab3") == measurements("Ab3")[:2] + measurements("Ab3")[5:6]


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


def test_guard_checks_boundary_cells_and_accepts_folded_tails(spark: SparkSession) -> None:
    frame = spark.createDataFrame([("abcd efgh",)] * 19 + [("9" * 3000,)], ["comment"])
    table = profile_tables({"t": frame}, features={"text_composition"}).tables[0]
    assert table.columns[0].string is not None and table.columns[0].string.composition is not None
    assert composition_violations(table, frame, 10) == {}
    for name, upper in [("digits", 1.0), ("word_length", 4096.0), ("value_length", 4096.0)]:
        forged = table.model_copy(deep=True)
        histogram = getattr(forged.columns[0].string.composition, name)
        histogram[-1].upper = upper
        histogram[-1].upper_support = histogram[-1].support
        assert composition_violations(forged, frame, 10), name


def test_guard_rejects_suppressed_and_nested_composition(spark: SparkSession) -> None:
    frame = spark.createDataFrame([("Hello there, call 1234567890 please!",)] * 20, ["comment"])
    table = profile_tables({"t": frame}, features={"text_composition"}).tables[0]
    assert composition_violations(table, frame, 10, privacy=PrivacyPolicy(extremes=ValueTreatment.SUPPRESSED))
    child = table.columns[0].model_copy(update={"value_count": 20})
    parent = ColumnProfile(
        name="payload",
        logical_type=LogicalType.STRUCT,
        source_type="struct<comment:string>",
        nullable=False,
        null_fraction=0,
        children=[child],
    )
    nested = table.model_copy(update={"columns": [parent]})
    assert composition_violations(nested, frame, 10)
