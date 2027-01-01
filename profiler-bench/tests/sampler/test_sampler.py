from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.model import (
    ColumnProfile,
    EngineInfo,
    LogicalType,
    Profile,
    TableProfile,
    load_profile,
)
from profiler_bench.catalog import DATASETS, load
from profiler_bench.sampler import core, sample
from profiler_bench.sampler.regex import generate_regex
from profiler_bench.sampler.report import ReportBuilder


EXAMPLES = Path(__file__).parents[3] / "profiler" / "spec" / "examples"


def test_shipped_profiles_preserve_rows_schema_keys_and_relationships(spark: SparkSession) -> None:
    profile = load_profile((EXAMPLES / "two_tables_fk.json").read_text())
    result = sample(profile, spark, seed=17, scale=0.1)

    assert {name: frame.count() for name, frame in result.tables.items()} == {"customers": 100, "orders": 500}
    customers = result.tables["customers"]
    orders = result.tables["orders"]
    assert customers.schema == T.StructType(
        [
            T.StructField("customer_id", T.LongType(), False),
            T.StructField(
                "address",
                T.StructType([T.StructField("city", T.StringType(), True), T.StructField("zip", T.StringType(), True)]),
                True,
            ),
        ]
    )
    assert customers.select("customer_id").distinct().count() == 100
    assert orders.join(customers, "customer_id", "left_anti").count() == 0
    assert orders.filter("shipped_on < to_date(ordered_at)").count() == 0


def test_same_seed_is_deterministic_and_partition_independent(spark: SparkSession) -> None:
    profile = load_profile((EXAMPLES / "single_table.json").read_text())
    first = sample(profile, spark, seed=4, scale=0.02).tables["customers"]
    second = sample(profile, spark, seed=4, scale=0.02).tables["customers"]

    assert first.orderBy("customer_id").collect() == second.repartition(7).orderBy("customer_id").collect()


def test_marginals_nulls_cardinality_and_report(spark: SparkSession) -> None:
    profile = load_profile((EXAMPLES / "single_table.json").read_text())
    result = sample(profile, spark, seed=9, scale=0.1)
    frame = result.tables["customers"]
    stats = frame.agg(
        F.avg("balance").alias("mean"),
        F.sum(F.col("email").isNull().cast("int")).alias("nulls"),
        F.countDistinct("tier").alias("tiers"),
    ).first()

    assert stats is not None
    assert -1000 <= stats.mean <= 50000
    assert stats.nulls / 1000 == pytest.approx(profile.tables[0].columns[1].null_fraction, abs=0.015)
    assert stats.tiers <= 4
    balance = result.report.columns["customers.balance"]
    assert "numeric.histogram" in balance.used
    assert "numeric.quantiles" in balance.ignored
    assert "check_constraints.expression" in balance.used


def test_supported_regex_subset_fullmatches() -> None:
    patterns = [
        r"[A-Z]{3}-\d{2,4}",
        r"(cat|dog)s?",
        r"\w+\s[0-9]*",
        r"ab+c.*",
        r"[^0-9]{2}",
    ]
    rng = np.random.default_rng(10)

    for pattern in patterns:
        assert all(re.fullmatch(pattern, generate_regex(pattern, rng, max_length=24)) for _ in range(50))


def test_profiler_to_sampler_catalog_smoke(spark: SparkSession) -> None:
    source = load("numeric", "xs", seed=3, spark=spark)
    profile = profile_tables(source)
    reconstructed = sample(profile, spark, seed=3)

    assert reconstructed.tables.keys() == source.keys()
    for name, source_frame in source.items():
        assert reconstructed.tables[name].schema == source_frame.schema
        assert reconstructed.tables[name].count() == source_frame.count()


@pytest.mark.parametrize("epsilon", [1.0, 4.0])
@pytest.mark.parametrize("name", sorted(DATASETS))
def test_dp_profiles_sample_on_every_xs_dataset(name: str, epsilon: float, spark: SparkSession) -> None:
    # Runner tests deliberately reload role-specific profiler modules. Resolve both symbols together so this test
    # also proves the sampler gate is order-independent when it follows the runner gate.
    from dbldatagen_profiler.engines.spark import profile_tables as current_profile_tables  # noqa: PLC0415
    from dbldatagen_profiler.model import PrivacyPolicy as CurrentPrivacyPolicy  # noqa: PLC0415
    from profiler_bench.fidelity import privacy as privacy_guard  # noqa: PLC0415

    source = load(name, "xs", seed=0, spark=spark)
    profile = current_profile_tables(
        source,
        privacy=CurrentPrivacyPolicy(mode="dp", epsilon=epsilon, delta=1e-6),
        dp_key=f"{name}:{epsilon}".encode().ljust(32, b"0"),
    )
    reconstructed = sample(profile, spark, seed=0)
    assert privacy_guard._dp_accounting_check(profile).passed
    assert reconstructed.tables.keys() == source.keys()
    assert all(
        reconstructed.tables[table].count() == profile_table.row_count
        for table, profile_table in zip(source, profile.tables, strict=True)
    )


def test_every_logical_type_constructs(spark: SparkSession) -> None:
    def column(name: str, kind: LogicalType, **values) -> ColumnProfile:
        return ColumnProfile(
            name=name,
            logical_type=kind,
            source_type=values.pop("source_type", kind.value),
            nullable=kind == LogicalType.NULL,
            null_fraction=1.0 if kind == LogicalType.NULL else 0.0,
            **values,
        )

    primitives = [
        column(kind.value, kind)
        for kind in LogicalType
        if kind not in {LogicalType.DECIMAL, LogicalType.STRUCT, LogicalType.ARRAY, LogicalType.MAP}
    ]
    columns = [
        *primitives,
        column("decimal", LogicalType.DECIMAL, precision=12, scale=2),
        column("struct", LogicalType.STRUCT, children=[column("x", LogicalType.INT32)]),
        column("array", LogicalType.ARRAY, children=[column("element", LogicalType.STRING)]),
        column(
            "map",
            LogicalType.MAP,
            children=[column("key", LogicalType.STRING), column("value", LogicalType.INT64)],
        ),
    ]
    profile = Profile(
        spec_version="0.1.0",
        created_at=datetime.now(timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        tables=[TableProfile(name="types", row_count=3, columns=columns)],
    )

    frame = sample(profile, spark, seed=1).tables["types"]

    assert frame.count() == 3
    assert frame.schema.names == [item.name for item in columns]


def test_repetition_reconstructs_frequency_of_frequencies(spark: SparkSession) -> None:
    column = ColumnProfile.model_validate(
        {
            "name": "account",
            "logical_type": "string",
            "source_type": "string",
            "nullable": False,
            "null_fraction": 0.0,
            "distinct_count": {"value": 20, "exact": True},
            "string": {"patterns": [{"regex": "[A-Z]{4}", "coverage": 1.0}]},
            "repetition": [
                {"min": 1, "max": 1, "distinct_count": 10},
                {"min": 2, "max": 4, "distinct_count": 10},
            ],
        }
    )
    profile = Profile(
        spec_version="0.5.0",
        created_at=datetime.now(timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        tables=[TableProfile(name="accounts", row_count=40, columns=[column])],
    )

    result = sample(profile, spark, seed=7)
    frequencies = result.tables["accounts"].groupBy("account").count()
    fof = {
        row["bucket"]: row["count"]
        for row in frequencies.select(F.when(F.col("count") == 1, "single").otherwise("repeated").alias("bucket"))
        .groupBy("bucket")
        .count()
        .collect()
    }

    assert fof == {"single": 10, "repeated": 10}
    assert set(frequencies.select("count").rdd.flatMap(lambda row: row).collect()) <= {1, 2, 3, 4}
    assert "repetition" in result.report.columns["accounts.account"].used


def test_repetition_top_up_preserves_string_pattern_and_length() -> None:
    column = ColumnProfile.model_validate(
        {
            "name": "account",
            "logical_type": "string",
            "source_type": "string",
            "nullable": False,
            "null_fraction": 0.0,
            "distinct_count": {"value": 600, "exact": True},
            "string": {
                "patterns": [{"regex": "[A-Z]{2}", "coverage": 1.0}],
                "length": {"min": 2, "max": 2, "mean": 2.0, "stddev": 0.0},
            },
            "repetition": [{"min": 1, "max": 1, "distinct_count": 600}],
        }
    )

    for seed in range(25):
        values = core._distinct_repetition_values(
            column, 600, np.random.default_rng(seed), ReportBuilder(), "accounts.account"
        )
        assert len(values) == 600
        assert len(set(values)) == 600
        assert all(re.fullmatch(r"[A-Z]{2}", value) for value in values)


def test_repetition_integer_with_partial_extrema_never_has_an_empty_pool(spark: SparkSession) -> None:
    column = ColumnProfile.model_validate(
        {
            "name": "value",
            "logical_type": "int8",
            "source_type": "tinyint",
            "nullable": False,
            "null_fraction": 0.0,
            "distinct_count": {"value": 10, "exact": True},
            "numeric": {"min": 1},
            "repetition": [{"min": 1, "max": 1, "distinct_count": 10}],
        }
    )
    request = Profile(
        spec_version="0.6.0",
        created_at=datetime.now(timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        tables=[TableProfile(name="tiny", row_count=10, columns=[column])],
    )

    result = sample(request, spark, seed=3)
    values = [row.value for row in result.tables["tiny"].collect()]

    assert set(values) == set(range(1, 11))
    assert "repetition.integer_sequence" in result.report.columns["tiny.value"].approximated


def test_repetition_integer_without_stats_uses_type_range(spark: SparkSession) -> None:
    column = ColumnProfile.model_validate(
        {
            "name": "value",
            "logical_type": "int8",
            "source_type": "tinyint",
            "nullable": False,
            "null_fraction": 0.0,
            "distinct_count": {"value": 100, "exact": True},
            "repetition": [{"min": 1, "max": 1, "distinct_count": 100}],
        }
    )
    request = Profile(
        spec_version="0.6.0",
        created_at=datetime.now(timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        tables=[TableProfile(name="tiny", row_count=100, columns=[column])],
    )

    result = sample(request, spark, seed=5)
    values = [row.value for row in result.tables["tiny"].collect()]

    assert len(set(values)) == 100
    assert min(values) >= -128
    assert max(values) <= 127
    assert "repetition.integer_sequence" in result.report.columns["tiny.value"].approximated


def test_repetition_caps_tinyint_distinct_values_without_overflow(spark: SparkSession) -> None:
    column = ColumnProfile.model_validate(
        {
            "name": "value",
            "logical_type": "int8",
            "source_type": "tinyint",
            "nullable": False,
            "null_fraction": 0.0,
            "distinct_count": {"value": 300, "exact": True},
            "numeric": {"min": -128, "max": 127},
            "repetition": [{"min": 1, "max": None, "distinct_count": 300}],
        }
    )
    request = Profile(
        spec_version="0.6.0",
        created_at=datetime.now(timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        tables=[TableProfile(name="tiny", row_count=600, columns=[column])],
    )

    result = sample(request, spark, seed=11)
    values = [row.value for row in result.tables["tiny"].collect()]

    assert len(values) == 600
    assert len(set(values)) == 256
    assert min(values) == -128
    assert max(values) == 127
    assert "repetition.distinct_count" in result.report.columns["tiny.value"].approximated


def test_numeric_atoms_and_repetition_are_composed(spark: SparkSession) -> None:
    column = ColumnProfile.model_validate(
        {
            "name": "account",
            "logical_type": "int32",
            "source_type": "int",
            "nullable": False,
            "null_fraction": 0.0,
            "distinct_count": {"value": 20, "exact": True},
            "numeric": {
                "histogram": {"edges": [0, 1, 1], "counts": [20, 20]},
                "top_values": [{"value": 0, "frequency": 0.5}, {"value": 1, "frequency": 0.5}],
            },
            "repetition": [
                {"min": 1, "max": 1, "distinct_count": 10},
                {"min": 2, "max": 4, "distinct_count": 10},
            ],
        }
    )
    request = Profile(
        spec_version="0.6.0",
        created_at=datetime.now(timezone.utc),
        engine=EngineInfo(name="test", version="1"),
        tables=[TableProfile(name="accounts", row_count=40, columns=[column])],
    )

    result = sample(request, spark, seed=9)
    frequencies = result.tables["accounts"].groupBy("account").count()
    report = result.report.columns["accounts.account"]

    assert frequencies.count() == 2
    assert "repetition.distinct_count" in report.approximated
    assert {"numeric.top_values", "repetition"} <= set(report.used)
