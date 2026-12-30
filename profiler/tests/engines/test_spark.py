"""Tests for the baseline PySpark profiling engine."""

import math
import random
import time
from collections.abc import Callable
from datetime import date, datetime, timezone
from decimal import Decimal
from itertools import pairwise

import jsonschema
import pytest
from pyspark.sql import Column, DataFrame, Row, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from dbldatagen_profiler.engines.spark import engine as spark_engine
from dbldatagen_profiler.engines.spark import profile_dataframe, profile_tables
from dbldatagen_profiler.engines.spark.engine import _histogram, _logical_type, _numeric_stats, _pearson_pairs
from dbldatagen_profiler.features import FEATURE_GROUPS, normalize_features
from dbldatagen_profiler.model import (
    LogicalType,
    PrivacyPolicy,
    Profile,
    Sensitivity,
    TableProfile,
    ValueTreatment,
    dump_profile,
    load_profile,
    profile_json_schema,
)
from dbldatagen_profiler.pii import PiiAction, PiiPolicy, PiiRule


pytestmark = [pytest.mark.spark, pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")]


def _wide_varied_frame(spark: SparkSession) -> DataFrame:
    expressions = []
    for index in range(9):
        null = "id % 13 = 0"
        expressions.extend(
            [
                f"IF({null}, NULL, {'4611686018427387904' if index % 2 == 0 else '-4611686018427387904'} "
                f"+ id * 10000000000000000 + {index})::BIGINT AS long{index}_id",
                f"IF({null}, NULL, "
                f"{'12345678901234567890.1234567890' if index % 2 == 0 else '-12345678901234567890.1234567890'} "
                f"+ id * 10000000000000000 + {index})::DECIMAL(38,10) AS decimal{index}_id",
                f"IF({null}, NULL, ({index + 1}) * 1e9 + SIN(id + {index}) * 1e9 + id / 7.0)::DOUBLE "
                f"AS double{index}_id",
                f"IF({null}, NULL, DATE_ADD(DATE '2000-01-01', CAST((id + {index}) % 365 AS INT))) AS date{index}_id",
                f"IF({null}, NULL, TIMESTAMP_MICROS(946684800000000 + (id + {index}) * 1000001)) "
                f"AS timestamp{index}_id",
                f"IF({null}, NULL, CONCAT('s', (id + {index}) % 17, "
                f"REPEAT('x', CAST((id + {index}) % 7 AS INT)))) AS string{index}_id",
                f"IF({null}, NULL, CAST((id + {index}) % 4 AS INT)) AS category{index}_id",
            ]
        )
    # Pin the test topology so floating aggregate merge order is comparable
    # across local Spark and large multi-node Databricks clusters.
    return spark.range(100, numPartitions=2).selectExpr(*expressions)


def _exact_aggregate_statistics(table: TableProfile) -> dict[str, object]:
    result: dict[str, object] = {"row_count": table.row_count, "columns": []}
    columns = result["columns"]
    assert isinstance(columns, list)
    for column in table.columns:
        exact: dict[str, object] = {
            "name": column.name,
            "null_count": round(table.row_count * column.null_fraction),
            "null_fraction": column.null_fraction,
            "distinct_count": column.distinct_count,
        }
        if column.numeric is not None:
            exact["numeric"] = {
                "min": column.numeric.min,
                "max": column.numeric.max,
                "quantiles": column.numeric.quantiles,
                "histogram": column.numeric.histogram,
            }
        if column.temporal is not None:
            exact["temporal"] = column.temporal
        if column.string is not None and column.string.length is not None:
            exact["string_length"] = {
                "min": column.string.length.min,
                "max": column.string.length.max,
            }
        columns.append(exact)
    return result


def _assert_averages_close(actual: TableProfile, expected: TableProfile) -> None:
    for actual_column, expected_column in zip(actual.columns, expected.columns, strict=True):
        actual_values: list[float | None] = []
        expected_values: list[float | None] = []
        if actual_column.numeric is not None and expected_column.numeric is not None:
            actual_values.extend((actual_column.numeric.mean, actual_column.numeric.stddev))
            expected_values.extend((expected_column.numeric.mean, expected_column.numeric.stddev))
        for name in ("string", "collection_length"):
            actual_stats = getattr(actual_column, name)
            expected_stats = getattr(expected_column, name)
            if name == "string":
                actual_stats = actual_stats.length if actual_stats is not None else None
                expected_stats = expected_stats.length if expected_stats is not None else None
            if actual_stats is not None and expected_stats is not None:
                actual_values.extend((actual_stats.mean, actual_stats.stddev))
                expected_values.extend((expected_stats.mean, expected_stats.stddev))
        if actual_column.boolean is not None and expected_column.boolean is not None:
            actual_values.append(actual_column.boolean.true_fraction)
            expected_values.append(expected_column.boolean.true_fraction)
        for actual_value, expected_value in zip(actual_values, expected_values, strict=True):
            if actual_value is None or expected_value is None:
                assert actual_value is expected_value
            else:
                assert actual_value == pytest.approx(expected_value, rel=1e-12, abs=0.0)


def test_wide_profile_statistics_are_invariant_across_aggregate_chunk_sizes(spark: SparkSession) -> None:
    frame = _wide_varied_frame(spark)

    profiles = [
        spark_engine._profile_table("wide", frame, PrivacyPolicy(), None, None, aggregate_columns_per_chunk=chunk_size)
        for chunk_size in (1, 7, 25, len(frame.columns))
    ]

    expected = profiles[-1]
    assert all(_exact_aggregate_statistics(profile) == _exact_aggregate_statistics(expected) for profile in profiles)
    for profile in profiles[:-1]:
        _assert_averages_close(profile, expected)


def test_default_chunks_produce_byte_identical_profiles_across_runs(spark: SparkSession) -> None:
    frame = _wide_varied_frame(spark)

    profiles = [profile_dataframe("wide", frame, detect_pii=False) for _ in range(2)]
    normalized = [
        profile.model_copy(update={"created_at": datetime(2000, 1, 1, tzinfo=timezone.utc)}) for profile in profiles
    ]

    assert normalized[0].model_dump_json() == normalized[1].model_dump_json()


def test_repartitioned_input_produces_byte_identical_profiles_across_runs(spark: SparkSession) -> None:
    frame = (
        spark.range(60_000)
        .selectExpr(
            "(4611686018427387904 + (id * 2654435761) % 1000000007 * 1000)::BIGINT AS amount",
            "((id * 40503) % 1000003 / 7.0)::DECIMAL(18,4) AS price",
            "SIN(id) * 1e9 AS score",
            "TIMESTAMP_MICROS(946684800000000 + (id * 7919) % 100000 * 1000001) AS seen_at",
            "REPEAT('x', CAST(id % 9 AS INT)) AS label",
            "id % 3 = 0 AS flagged",
            "SEQUENCE(0, CAST(id % 5 AS INT)) AS items",
        )
        .repartition(8)
    )

    profiles = [
        profile_dataframe("repartitioned", frame, detect_pii=False).model_copy(
            update={"created_at": datetime(2000, 1, 1, tzinfo=timezone.utc)}
        )
        for _ in range(2)
    ]

    assert profiles[0].tables[0].columns[0].numeric is not None
    assert profiles[0].tables[0].columns[0].numeric.quantiles is not None
    assert profiles[0].model_dump_json() == profiles[1].model_dump_json()


def _row_orders(frame: DataFrame, column: str) -> list[DataFrame]:
    return [
        frame,
        frame.repartition(16),
        frame.orderBy(F.desc(column)).coalesce(3),
        frame.repartition(5).orderBy(column),
    ]


def test_profiles_do_not_depend_on_input_row_order(spark: SparkSession) -> None:
    frame = spark.range(20_000).selectExpr(
        "SIN(id) * 1e9 AS score",
        "((id * 40503) % 1000003 / 7.0)::DECIMAL(18,4) AS price",
        "REPEAT('x', CAST(id % 9 AS INT)) AS label",
        "id % 3 = 0 AS flagged",
        "TRANSFORM(SEQUENCE(0, CAST(id % 5 AS INT)), x -> COS(id + x) * 1e6) AS readings",
        "MAP('a', SIN(id) * 1e3) AS tags",
        "NAMED_STRUCT('weight', TAN(id) * 1e3) AS detail",
    )

    profiles = [
        profile_dataframe("ordered", variant, detect_pii=False)
        .model_copy(update={"created_at": datetime(2000, 1, 1, tzinfo=timezone.utc)})
        .model_dump_json()
        for variant in _row_orders(frame, "score")
    ]

    assert all(profile == profiles[0] for profile in profiles)


def test_nested_moments_do_not_depend_on_exploded_row_order(spark: SparkSession) -> None:
    exploded = (
        spark.range(20_000)
        .selectExpr("TRANSFORM(SEQUENCE(0, CAST(id % 5 AS INT)), x -> SIN(id * 7 + x) * 1e6) AS readings")
        .select(F.explode("readings").alias(spark_engine._VALUE))
    )
    field = T.StructField("element", T.DoubleType(), False)

    profiles = [
        spark_engine._profile_nested_fields(variant, [(field, variant[spark_engine._VALUE])], PrivacyPolicy(), True)
        for variant in _row_orders(exploded, spark_engine._VALUE)
    ]

    assert profiles[0][0].numeric is not None
    assert profiles[0][0].numeric.stddev is not None
    assert all(profile == profiles[0] for profile in profiles)


def test_order_sensitive_aggregates_coalesce_to_one_partition_up_to_the_value_threshold(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = spark.range(100).selectExpr("id AS dense", "IF(id < 40, id, NULL) AS sparse").repartition(4)

    def groups(dense: int, sparse: int) -> list[tuple[int, list[Column], list[Column]]]:
        return [
            (support, *spark_engine._order_sensitive_expressions(frame[name], T.LongType(), index))
            for index, (name, support) in enumerate((("dense", dense), ("sparse", sparse)))
        ]

    calls: list[tuple[bool, list[str]]] = []
    collect = spark_engine._collect_aggregate

    def recording_collect(df: DataFrame, expressions: list[Column]) -> dict[str, object]:
        result = collect(df, expressions)
        calls.append((df is not frame, sorted(result)))
        return result

    monkeypatch.setattr(spark_engine, "_collect_aggregate", recording_collect)

    split = spark_engine._collect_order_sensitive_aggregates(frame, groups(100, 40), max_deterministic_values=40)
    single = spark_engine._collect_order_sensitive_aggregates(frame, groups(100, 40))
    spark_engine._collect_order_sensitive_aggregates(frame, groups(1_000_001, 1_000_000))

    assert spark_engine._DETERMINISTIC_MAX_VALUES == 1_000_000
    assert calls == [
        (True, ["c1_mean", "c1_quantiles", "c1_stddev"]),
        (False, ["c0_mean", "c0_quantiles", "c0_stddev"]),
        (True, ["c0_mean", "c0_quantiles", "c0_stddev", "c1_mean", "c1_quantiles", "c1_stddev"]),
        (True, ["c1_mean", "c1_quantiles", "c1_stddev"]),
        (False, ["c0_mean", "c0_quantiles", "c0_stddev"]),
    ]
    assert split.keys() == single.keys()
    for key, value in split.items():
        assert value == (single[key] if key.endswith("_quantiles") else pytest.approx(single[key], rel=1e-12))


def test_chunked_aggregate_merge_order_follows_schema(spark: SparkSession) -> None:
    frame = spark.range(20).selectExpr("id AS z", "id + 1 AS a", "id + 2 AS m")

    values = spark_engine._collect_column_aggregates(frame, columns_per_chunk=1)

    prefixes = [key.split("_", 1)[0] for key in values]
    assert prefixes[0] == ""
    assert list(dict.fromkeys(prefixes[1:])) == ["c0", "c1", "c2"]


@pytest.mark.parametrize(
    ("spark_type", "logical_type"),
    [
        (T.NullType(), LogicalType.NULL),
        (T.BooleanType(), LogicalType.BOOLEAN),
        (T.ByteType(), LogicalType.INT8),
        (T.ShortType(), LogicalType.INT16),
        (T.IntegerType(), LogicalType.INT32),
        (T.LongType(), LogicalType.INT64),
        (T.FloatType(), LogicalType.FLOAT32),
        (T.DoubleType(), LogicalType.FLOAT64),
        (T.DecimalType(10, 2), LogicalType.DECIMAL),
        (T.StringType(), LogicalType.STRING),
        (T.CharType(4), LogicalType.STRING),
        (T.VarcharType(4), LogicalType.STRING),
        (T.BinaryType(), LogicalType.BINARY),
        (T.DateType(), LogicalType.DATE),
        (T.TimeType(), LogicalType.TIME),
        (T.TimestampType(), LogicalType.TIMESTAMP),
        (T.TimestampNTZType(), LogicalType.TIMESTAMP_NTZ),
        (T.CalendarIntervalType(), LogicalType.INTERVAL),
        (T.DayTimeIntervalType(), LogicalType.INTERVAL),
        (T.YearMonthIntervalType(), LogicalType.INTERVAL),
        (T.StructType([T.StructField("x", T.IntegerType())]), LogicalType.STRUCT),
        (T.ArrayType(T.IntegerType()), LogicalType.ARRAY),
        (T.MapType(T.StringType(), T.IntegerType()), LogicalType.MAP),
        (T.VariantType(), LogicalType.VARIANT),
        (T.GeometryType(4326), LogicalType.VARIANT),
        (T.GeographyType(4326), LogicalType.VARIANT),
    ],
)
def test_maps_spark_types(spark_type: T.DataType, logical_type: LogicalType) -> None:
    assert _logical_type(spark_type) == logical_type


def test_maps_every_type_family_and_validates_schema(spark: SparkSession) -> None:
    schema = T.StructType(
        [
            T.StructField("void", T.NullType()),
            T.StructField("boolean", T.BooleanType()),
            T.StructField("byte", T.ByteType()),
            T.StructField("short", T.ShortType()),
            T.StructField("integer", T.IntegerType()),
            T.StructField("long", T.LongType()),
            T.StructField("float", T.FloatType()),
            T.StructField("double", T.DoubleType()),
            T.StructField("decimal", T.DecimalType(10, 2)),
            T.StructField("string", T.StringType()),
            T.StructField("binary", T.BinaryType()),
            T.StructField("date", T.DateType()),
            T.StructField("timestamp", T.TimestampType()),
            T.StructField("interval", T.DayTimeIntervalType()),
            T.StructField("struct", T.StructType([T.StructField("x", T.IntegerType())])),
            T.StructField("array", T.ArrayType(T.StringType())),
            T.StructField("map", T.MapType(T.StringType(), T.LongType())),
        ]
    )
    row = (
        None,
        True,
        1,
        2,
        3,
        4,
        1.5,
        2.5,
        Decimal("3.25"),
        "abc",
        b"x",
        date(2026, 1, 2),
        datetime(2026, 1, 2, 3, 4, 5),
        None,
        Row(x=1),
        ["a", None],
        {"a": 1},
    )
    profile = profile_dataframe("types", spark.createDataFrame([row], schema))
    assert [column.logical_type.value for column in profile.tables[0].columns] == [
        "null",
        "boolean",
        "int8",
        "int16",
        "int32",
        "int64",
        "float32",
        "float64",
        "decimal",
        "string",
        "binary",
        "date",
        "timestamp",
        "interval",
        "struct",
        "array",
        "map",
    ]
    jsonschema.validate(profile.model_dump(mode="json", exclude_none=True), profile_json_schema())


def test_profiles_flat_statistics(spark: SparkSession) -> None:
    schema = "number long, text string, moment timestamp, flag boolean, all_null int, constant double"
    rows = [
        (1, "a", datetime(2026, 1, 1, tzinfo=timezone.utc), True, None, 2.0),
        (2, "abcd", datetime(2026, 1, 3, tzinfo=timezone.utc), False, None, 2.0),
        (None, None, None, None, None, None),
    ]
    table = profile_dataframe("stats", spark.createDataFrame(rows, schema)).tables[0]
    columns = {column.name: column for column in table.columns}
    number = columns["number"]
    text = columns["text"]
    moment = columns["moment"]
    flag = columns["flag"]
    assert number.distinct_count is not None and number.numeric is not None
    assert text.string is not None and text.string.length is not None
    assert moment.temporal is not None and flag.boolean is not None
    assert columns["all_null"].numeric is not None and columns["constant"].numeric is not None
    assert table.row_count == 3
    assert number.null_fraction == pytest.approx(1 / 3)
    assert number.distinct_count.value == 2
    assert number.numeric.min == "1"
    assert number.numeric.max == "2"
    assert number.numeric.mean == pytest.approx(1.5)
    assert number.numeric.stddev == pytest.approx(2**-0.5)
    assert number.numeric.quantiles is None
    assert text.string.length.model_dump(exclude_none=True) == {"min": 1, "max": 4, "mean": 2.5}
    assert moment.temporal.min == "2026-01-01T00:00:00Z"
    assert moment.temporal.quantiles is None
    assert flag.boolean.true_fraction == 0.5
    assert columns["all_null"].numeric.model_dump(exclude_none=True) == {}
    assert columns["constant"].numeric.stddev == 0.0


def test_profiles_pearson_dependencies_for_numeric_and_temporal_pairs(spark: SparkSession) -> None:
    rows = [
        (
            float(value),
            value * 2.0 + (value % 3),
            date(2026, 1, value),
            datetime(2026, 1, value, tzinfo=timezone.utc),
        )
        for value in range(1, 21)
        for _ in range(2)
    ]
    table = profile_dataframe(
        "dependencies",
        spark.createDataFrame(rows, "x double, y double, day date, moment timestamp"),
        detect_pii=False,
    ).tables[0]

    assert table.dependencies is not None
    actual = {(dependency.columns, dependency.method.value): dependency.value for dependency in table.dependencies}
    assert actual[(("x", "y"), "pearson")] == pytest.approx(0.9968, rel=1e-3)
    assert (("day", "moment"), "pearson") not in actual


def test_pearson_dependencies_require_privacy_min_value_count_finite_pairs(spark: SparkSession) -> None:
    frame = spark.createDataFrame(
        [(1.0, 2.0), (2.0, 4.0), (float("inf"), 6.0), (float("nan"), 8.0), (None, 10.0)],
        "x double, y double",
    )

    table = profile_dataframe("private", frame, detect_pii=False).tables[0]

    assert table.dependencies is None
    assert "dependencies" not in table.model_dump(mode="json", exclude_none=True)


def test_pearson_dependencies_honor_custom_privacy_support(spark: SparkSession) -> None:
    frame = spark.createDataFrame([(float(x), float(x * x)) for x in range(3) for _ in range(2)], "x double, y double")

    table = profile_dataframe("supported", frame, privacy=PrivacyPolicy(min_value_count=3), detect_pii=False).tables[0]

    assert table.dependencies is not None
    assert table.dependencies[0].columns == ("x", "y")


def test_pearson_dependencies_use_a_separate_aggregate(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    collect = spark_engine._collect_aggregate

    def recording_collect(df: DataFrame, expressions: list[Column]) -> dict[str, object]:
        calls.append([str(expression) for expression in expressions])
        return collect(df, expressions)

    monkeypatch.setattr(spark_engine, "_collect_aggregate", recording_collect)
    frame = spark.createDataFrame([(float(x), float(x * x)) for x in range(20) for _ in range(2)], "x double, y double")

    profile_dataframe("separate", frame, detect_pii=False)

    assert len(calls) == 2
    assert all("p0_" not in expression for expression in calls[0])
    assert sum("p0_" in expression for expression in calls[1]) == 2


def test_pearson_dependencies_skip_near_deterministic_and_key_like_pairs(spark: SparkSession) -> None:
    rows = [(value, index, value * 3, value * 6) for index, value in enumerate(list(range(10)) * 2)]
    frame = spark.createDataFrame(rows, "order_id long, unique_key long, exact long, exact_copy long")

    table = profile_dataframe("guarded", frame, detect_pii=False).tables[0]

    assert table.dependencies is None


def test_pearson_pair_selection_is_deterministic_and_bounded_for_wide_tables(spark: SparkSession) -> None:
    frame = spark.createDataFrame(
        [tuple(float(value + row % 3) for value in range(200)) for row in range(10)],
        ", ".join(f"c{index:03d} double" for index in range(200)),
    )

    pairs = _pearson_pairs(frame)

    assert len(pairs) == 64
    assert [(left, right) for left, right, _, _ in pairs[:3]] == [
        ("c000", "c001"),
        ("c001", "c002"),
        ("c002", "c003"),
    ]
    assert (pairs[-1][0], pairs[-1][1]) == ("c063", "c064")


def test_profiles_empty_table(spark: SparkSession) -> None:
    table = profile_dataframe("empty", spark.createDataFrame([], "value long")).tables[0]
    assert table.row_count == 0
    assert table.columns[0].null_fraction == 0.0
    assert table.columns[0].distinct_count is not None
    assert table.columns[0].distinct_count.value == 0


def test_string_top_values_are_exact_k_safe_and_deterministic(spark: SparkSession) -> None:
    values = ["blue"] * 20 + ["red"] * 20 + ["rare"] + [None]
    frame = spark.createDataFrame([(value,) for value in values], "category string").repartition(3)

    first = profile_dataframe("t", frame)
    second = profile_dataframe("t", frame)
    stats = first.tables[0].columns[0].string

    assert stats is not None and stats.top_values is not None
    assert [item.value for item in stats.top_values] == ["blue", "red"]
    assert [item.frequency for item in stats.top_values] == pytest.approx([20 / 41, 20 / 41])
    assert first.tables[0].columns[0].semantic is None
    assert first.tables[0].columns[0].model_dump() == second.tables[0].columns[0].model_dump()


def test_string_top_values_honor_custom_k_cap_and_tie_order(spark: SparkSession) -> None:
    values = [f"value-{index:02d}" for index in range(32) for _ in range(3)]
    frame = spark.createDataFrame([(value,) for value in values], "category string")

    stats = profile_dataframe("t", frame, privacy=PrivacyPolicy(min_value_count=3)).tables[0].columns[0].string

    assert stats is not None and stats.top_values is not None
    assert [item.value for item in stats.top_values] == [f"value-{index:02d}" for index in range(32)]
    assert all(item.frequency == pytest.approx(3 / 96) for item in stats.top_values)


@pytest.mark.parametrize(("distinct", "published"), [(100, 100), (101, 0)])
def test_default_top_values_cap_is_100_and_gates_eligibility(
    spark: SparkSession, distinct: int, published: int
) -> None:
    frame = spark.createDataFrame([(f"v{index:03d}",) for index in range(distinct) for _ in range(10)], "code string")

    stats = profile_dataframe("t", frame, privacy=PrivacyPolicy(min_value_count=10)).tables[0].columns[0].string

    assert stats is not None
    assert len(stats.top_values or []) == published


@pytest.mark.parametrize("fold", [True, False])
@pytest.mark.parametrize(("distinct", "published"), [(5, 5), (6, 0)])
def test_custom_top_values_cap_applies_to_folded_grouped_and_nested_counts(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch, fold: bool, distinct: int, published: int
) -> None:
    _patch_value_count_fold(monkeypatch, fold)
    rows = [(f"v{index}", (f"n{index}",)) for index in range(distinct) for _ in range(10)]
    frame = spark.createDataFrame(rows, "code string, payload struct<code:string>")

    profile = profile_dataframe("t", frame, privacy=PrivacyPolicy(min_value_count=10), max_top_values=5)
    code, payload = profile.tables[0].columns
    (nested,) = payload.children or []

    assert code.string is not None and nested.string is not None
    assert len(code.string.top_values or []) == published
    assert len(nested.string.top_values or []) == published


def test_top_values_cap_must_be_positive(spark: SparkSession) -> None:
    frame = spark.createDataFrame([("a",)], "code string")

    with pytest.raises(ValueError, match="max_top_values"):
        profile_dataframe("t", frame, max_top_values=0)


def _normalized_profile_json(profile: Profile) -> str:
    return profile.model_copy(update={"created_at": datetime(2000, 1, 1, tzinfo=timezone.utc)}).model_dump_json()


def _spark_job_count(spark: SparkSession, run: Callable[[], object]) -> int:
    group = f"profiler-string-jobs-{time.time_ns()}"
    spark.sparkContext.setJobGroup(group, group)
    run()
    return len(spark.sparkContext.statusTracker().getJobIdsForGroup(group))


def _patch_value_count_fold(monkeypatch: pytest.MonkeyPatch, fold: bool) -> None:
    spark_engine._FOLD_VALUE_COUNTS_CACHE.clear()
    monkeypatch.setattr(spark_engine, "_fold_value_counts", lambda _session, fold=fold: fold)


def test_older_spark_session_keeps_value_count_fallback(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    spark_engine._FOLD_VALUE_COUNTS_CACHE.clear()
    monkeypatch.setattr(spark_engine, "_session_version_tuple", lambda _session: (3, 5, 0))

    assert spark_engine._fold_value_counts(spark) is False


def test_folded_string_top_values_match_groupby_output(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    frame = spark.createDataFrame(
        [(("gold", ["vip", "vip"]),)] * 90 + [(("silver", ["new", "new"]),)] * 10,
        "payload struct<tier:string,tags:array<string>>",
    ).cache()
    frame.count()

    _patch_value_count_fold(monkeypatch, False)
    groupby_profile = profile_dataframe("categorical", frame)
    _patch_value_count_fold(monkeypatch, True)
    folded_profile = profile_dataframe("categorical", frame)

    assert _normalized_profile_json(folded_profile) == _normalized_profile_json(groupby_profile)
    frame.unpersist()


def test_folded_string_counts_remove_retail_spark_jobs(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    frames = [
        spark.createDataFrame([("consumer", "US", "AMER")] * 100, "segment string, country string, region string"),
        spark.createDataFrame([("books", "media")] * 100, "category string, department string"),
        spark.createDataFrame([("delivered",)] * 100, "status string"),
    ]
    for frame in frames:
        frame.cache().count()

    def count_jobs(*, fold: bool) -> int:
        _patch_value_count_fold(monkeypatch, fold)
        return _spark_job_count(
            spark,
            lambda: [profile_dataframe(f"retail_{index}", frame) for index, frame in enumerate(frames)],
        )

    with_groupby = count_jobs(fold=False)
    folded = count_jobs(fold=True)

    # Each table's grouped fallback string value counts resolve to three Spark jobs with local[2]/two shuffle
    # partitions; folded counts add no jobs. Top values cover every value, so no shape counts run in either mode.
    assert (with_groupby, folded) == (24, 15)
    for frame in frames:
        frame.unpersist()


def test_qualifying_quasi_identifier_emits_top_values(spark: SparkSession) -> None:
    frame = spark.createDataFrame([("Boston",)] * 10 + [("New York",)] * 10, "city string")

    column = profile_dataframe("t", frame).tables[0].columns[0]

    assert column.semantic is not None and column.semantic.sensitivity == Sensitivity.QUASI_IDENTIFIER
    assert column.string is not None and [item.value for item in column.string.top_values or []] == [
        "Boston",
        "New York",
    ]


def test_high_distinct_long_tail_does_not_emit_top_values(spark: SparkSession) -> None:
    values = ["common"] * 100 + [f"rare-{index}" for index in range(65)]
    frame = spark.createDataFrame([(value,) for value in values], "unknown string")

    column = profile_dataframe("t", frame).tables[0].columns[0]

    assert column.string is not None and column.string.top_values is None


@pytest.mark.parametrize(("common", "emitted"), [(90, True), (89, False)], ids=["at-90-percent", "below-boundary"])
def test_top_values_require_90_percent_coverage(spark: SparkSession, common: int, emitted: bool) -> None:
    values = ["common"] * common + [f"rare-{index}" for index in range(100 - common)]
    frame = spark.createDataFrame([(value,) for value in values], "unknown string")

    top_values = profile_dataframe("t", frame).tables[0].columns[0].string

    assert top_values is not None
    assert (top_values.top_values is not None) is emitted


def test_high_dimensional_k_safe_constants_pass_default_linkage_checks(spark: SparkSession) -> None:
    schema = ", ".join(f"c{index} string" for index in range(17))
    frame = spark.createDataFrame([tuple(f"value-{index}" for index in range(17))] * 10, schema)

    columns = profile_dataframe("t", frame).tables[0].columns

    assert all(column.string is not None and column.string.top_values is not None for column in columns)
    assert all(
        column.string.top_values[0].frequency == 1.0 for column in columns if column.string and column.string.top_values
    )


@pytest.mark.parametrize(
    ("detect_pii", "privacy", "policy"),
    [
        (False, None, None),
        (True, PrivacyPolicy(enumerations=ValueTreatment.SUPPRESSED), None),
        (True, None, PiiPolicy(columns={"t.category": PiiRule(action=PiiAction.KEEP)})),
    ],
    ids=["pii-detection-off", "enumerations-suppressed", "pii-policy-rule"],
)
def test_string_top_values_are_suppressed_by_privacy_controls(
    spark: SparkSession, detect_pii: bool, privacy: PrivacyPolicy | None, policy: PiiPolicy | None
) -> None:
    frame = spark.createDataFrame([("public",)] * 20, "category string")

    column = (
        profile_dataframe("t", frame, detect_pii=detect_pii, privacy=privacy, pii_policy=policy).tables[0].columns[0]
    )

    assert column.string is not None and column.string.top_values is None


def test_sensitivity_policy_rule_suppresses_top_values(spark: SparkSession) -> None:
    frame = spark.createDataFrame([("Boston",)] * 10 + [("New York",)] * 10, "city string")
    defaults = PiiPolicy().sensitivity
    policy = PiiPolicy(sensitivity={**defaults, Sensitivity.QUASI_IDENTIFIER: PiiRule(action=PiiAction.SUPPRESS)})

    column = profile_dataframe("t", frame, pii_policy=policy).tables[0].columns[0]

    assert column.semantic is not None and column.semantic.sensitivity == Sensitivity.QUASI_IDENTIFIER
    assert column.string is not None and column.string.top_values is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("email", "alice@example.com"),
        ("secret_token", "yZ2mQ8vL5pR9tW3nK7xC"),
        ("notes", "contact alice@example.com today"),
    ],
    ids=["direct-identifier", "secret", "free-text"],
)
def test_sensitive_strings_never_emit_top_values(spark: SparkSession, name: str, value: str) -> None:
    frame = spark.createDataFrame([(value,)] * 20, f"{name} string")

    column = profile_dataframe("t", frame).tables[0].columns[0]

    assert column.semantic is not None
    assert column.string is not None and column.string.top_values is None


def test_nested_string_top_values_use_nested_population_and_k(spark: SparkSession) -> None:
    values = [(["common", "common"],)] * 9 + [(["rare-0", "rare-1"],)]
    frame = spark.createDataFrame(values, "tags array<string>")

    tags = profile_dataframe("t", frame, privacy=PrivacyPolicy(min_value_count=10)).tables[0].columns[0]
    (element,) = tags.children or []

    assert element.value_count == 20
    assert element.string is not None and element.string.top_values is not None
    assert [item.value for item in element.string.top_values] == ["common"]
    assert [item.frequency for item in element.string.top_values] == pytest.approx([18 / 20])


def test_pii_detection_off_skips_nested_string_value_counts(
    spark: SparkSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    include_strings: list[bool] = []
    original = spark_engine._with_value_counts

    def recording_counts(*args: object, **kwargs: object) -> dict[str, object]:
        include_strings.append(bool(kwargs["include_strings"]))
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(spark_engine, "_with_value_counts", recording_counts)
    frame = spark.createDataFrame([(["common"],)] * 10, "tags array<string>")

    profile_dataframe("t", frame, detect_pii=False)

    assert include_strings and not any(include_strings)


CORE_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
FULL_GRID = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]


@pytest.mark.parametrize(
    ("rows", "grid"),
    [
        (60, [0.0, 0.25, 0.5, 0.75, 1.0]),
        (199, CORE_GRID),
        (200, [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]),
        (999, [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]),
        (1000, FULL_GRID),
    ],
)
def test_temporal_tail_quantiles_need_k_rows_beyond_them(spark: SparkSession, rows: int, grid: list[float]) -> None:
    frame = spark.range(rows).selectExpr("date_add(DATE '2026-01-01', CAST(id AS INT)) AS day")
    column = profile_dataframe("quantiles", frame).tables[0].columns[0]

    assert column.temporal is not None
    assert [item.q for item in column.temporal.quantiles or []] == grid


@pytest.mark.parametrize(
    ("rows", "steps"),
    [
        (60, [0, 17, 34, 51, 68, 100]),
        (150, [*range(0, 92, 7), 100]),
        (200, [*range(0, 100, 5), 100]),
        (999, [*range(0, 100, 2), 100]),
        (1000, list(range(101))),
    ],
)
def test_numeric_quantiles_are_dense_with_k_rows_per_interval(spark: SparkSession, rows: int, steps: list[int]) -> None:
    frame = spark.range(rows).selectExpr("id * 1.5 AS number")
    stats = profile_dataframe("quantiles", frame).tables[0].columns[0].numeric

    assert stats is not None
    grid = [item.q for item in stats.quantiles or []]
    assert grid == [step / 100 for step in steps]
    assert all(rows * (right - left) >= 10 - 1e-9 for left, right in pairwise(grid))


@pytest.mark.parametrize("extremes", [ValueTreatment.EXACT, ValueTreatment.SUPPRESSED])
@pytest.mark.parametrize("rows", [60, 61, 73, 99, 100, 150, 199, 333, 999, 1000])
def test_producer_quantiles_always_pass_strict_validation(
    spark: SparkSession, rows: int, extremes: ValueTreatment
) -> None:
    frame = spark.range(rows).selectExpr(
        "id * 1.5 AS number", "id * 7 AS wide_long", "date_add(DATE '2026-01-01', CAST(id AS INT)) AS day"
    )
    profile = profile_dataframe("quantiles", frame, privacy=PrivacyPolicy(extremes=extremes))

    load_profile(dump_profile(profile), strict=True)


def test_dense_int64_quantiles_are_exact_integers(spark: SparkSession) -> None:
    frame = spark.range(1000).selectExpr(f"{2**62} + id * id AS big")
    stats = profile_dataframe("quantiles", frame).tables[0].columns[0].numeric

    assert stats is not None and stats.histogram is None and stats.quantiles is not None
    assert [item.q for item in stats.quantiles] == [step / 100 for step in range(101)]
    values = [int(str(item.value)) for item in stats.quantiles]
    assert all(isinstance(item.value, str) for item in stats.quantiles)
    assert values == sorted(values)
    assert values[0] == 2**62
    assert abs(values[-1] - (2**62 + 999 * 999)) <= 2**10


@pytest.mark.parametrize(("numeric_columns", "steps"), [(50, list(range(101))), (51, list(range(0, 101, 5)))])
def test_wide_tables_cap_the_numeric_quantile_grid(spark: SparkSession, numeric_columns: int, steps: list[int]) -> None:
    frame = spark.range(1000).selectExpr(*(f"id * {i + 1}.5 AS x{i}" for i in range(numeric_columns)), "'a' AS s")
    columns = profile_dataframe("wide", frame).tables[0].columns

    assert all(column.numeric is not None for column in columns[:-1])
    assert {tuple(item.q for item in column.numeric.quantiles or []) for column in columns[:-1] if column.numeric} == {
        tuple(step / 100 for step in steps)
    }


def test_dense_numeric_quantiles_follow_a_bimodal_mixture(spark: SparkSession) -> None:
    frame = spark.range(1000).selectExpr(
        "IF(id % 2 = 0, CAST(id AS DOUBLE) / 1000, 100 + CAST(id AS DOUBLE) / 1000) AS x"
    )
    stats = profile_dataframe("quantiles", frame).tables[0].columns[0].numeric

    assert stats is not None and stats.quantiles is not None
    values = {item.q: float(item.value) for item in stats.quantiles}
    assert values[0.49] < 1 and values[0.51] > 100


def test_suppressed_extremes_drop_dense_quantile_ends(spark: SparkSession) -> None:
    policy = PrivacyPolicy(extremes=ValueTreatment.SUPPRESSED)
    stats = profile_dataframe("private", spark.range(1000).selectExpr("id * 1.5 AS x"), privacy=policy).tables[0]
    numeric = stats.columns[0].numeric

    assert numeric is not None and numeric.quantiles is not None
    assert [item.q for item in numeric.quantiles] == [step / 100 for step in range(1, 100)]
    assert all(item.value not in (0.0, 1498.5) for item in numeric.quantiles)


def test_low_cardinality_integers_get_k_anonymous_histogram(spark: SparkSession) -> None:
    counts = {0: 3, 1: 4, 2: 40, 3: 25, 4: 12, 6: 9, 9: 1}
    frame = spark.createDataFrame([(value,) for value, count in counts.items() for _ in range(count)], "n int")
    stats = profile_dataframe("histogram", frame).tables[0].columns[0].numeric

    assert stats is not None and stats.histogram is not None
    assert stats.quantiles is None
    assert stats.histogram.edges == [0, 3, 4, 6, 9]
    assert stats.histogram.counts == [47, 25, 12, 10]
    assert not stats.histogram.generalized_outer_edges


def test_high_cardinality_and_non_integer_columns_keep_quantiles(spark: SparkSession) -> None:
    frame = spark.range(1000).selectExpr("id % 65 AS wide", "CAST(id % 3 AS DOUBLE) AS real")
    columns = profile_dataframe("quantiles", frame).tables[0].columns

    assert all(column.numeric is not None and column.numeric.histogram is None for column in columns)
    assert all(column.numeric is not None and column.numeric.quantiles for column in columns)


def test_k_safe_numeric_atoms_cover_integer_decimal_float_and_long_tail(spark: SparkSession) -> None:
    frame = spark.range(1000).selectExpr(
        "CAST(id % 76 AS INT) AS zip",
        "CAST(id % 8 AS DECIMAL(12,2)) AS amount",
        "CAST(id % 5 AS DOUBLE) AS category",
        "IF(id < 920, CAST(id % 4 AS DOUBLE) * 0.5, 1000.0 + id) AS fare_amount",
        "IF(id % 2 = 0, 0.12345678901234566D, 0.9876543210987654D) AS exact_float",
    )
    columns = profile_dataframe("atoms", frame, detect_pii=False, features=["numeric_fidelity"]).tables[0].columns
    numeric = [column.numeric for column in columns if column.numeric is not None]

    assert [len(stats.top_values or []) for stats in numeric] == [76, 8, 5, 4, 2]
    assert all(stats.quantiles for stats in numeric)
    assert {entry.value for entry in numeric[0].top_values or []} == set(range(76))
    assert {entry.value for entry in numeric[1].top_values or []} == {f"{value}.00" for value in range(8)}
    assert {entry.value for entry in numeric[3].top_values or []} == {0.0, 0.5, 1.0, 1.5}
    assert float(sum(entry.frequency for entry in numeric[3].top_values or [])) == pytest.approx(0.92)
    assert {entry.value for entry in numeric[4].top_values or []} == {0.12345678901234566, 0.9876543210987654}
    load_profile(
        dump_profile(profile_dataframe("atoms", frame, detect_pii=False, features=["numeric_fidelity"])), strict=True
    )


def test_numeric_atoms_require_ninety_percent_coverage_and_respect_suppressed_extremes(
    spark: SparkSession,
) -> None:
    sparse = spark.range(1000).selectExpr("IF(id < 899, CAST(id % 4 AS DOUBLE), 1000.0 + id) AS x")
    sparse_stats = (
        profile_dataframe("sparse", sparse, detect_pii=False, features=["numeric_fidelity"])
        .tables[0]
        .columns[0]
        .numeric
    )
    assert sparse_stats is not None and sparse_stats.top_values is None

    above_cap = spark.range(10_250).selectExpr("CAST(id % 1025 AS DOUBLE) AS x")
    cap_stats = (
        profile_dataframe("above_cap", above_cap, detect_pii=False, features=["numeric_fidelity"])
        .tables[0]
        .columns[0]
        .numeric
    )
    assert cap_stats is not None and cap_stats.top_values is None

    private = spark.range(1000).selectExpr(
        "CAST(CASE WHEN id < 20 THEN 0.0 WHEN id >= 980 THEN 2.0 ELSE 1.0 END AS DOUBLE) AS x"
    )
    stats = (
        profile_dataframe(
            "private",
            private,
            privacy=PrivacyPolicy(extremes=ValueTreatment.SUPPRESSED),
            detect_pii=False,
            features=["numeric_fidelity"],
        )
        .tables[0]
        .columns[0]
        .numeric
    )

    assert stats is not None and stats.top_values is not None
    assert [(entry.value, entry.frequency) for entry in stats.top_values] == [(1.0, 0.96)]
    assert stats.quantiles is not None
    assert all(entry.value not in (0.0, 2.0) for entry in stats.top_values)


def test_numeric_atom_counting_adds_no_spark_job(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    frame = spark.range(1000).selectExpr("CAST(id % 80 AS DOUBLE) AS x")

    def jobs(*, fold: bool) -> int:
        _patch_value_count_fold(monkeypatch, fold)
        return _spark_job_count(
            spark,
            lambda: profile_dataframe("atoms", frame, detect_pii=False, features=["numeric_fidelity"]),
        )

    assert jobs(fold=True) == jobs(fold=False)


def test_pii_policy_removes_numeric_atoms(spark: SparkSession) -> None:
    frame = spark.range(1000).selectExpr("CAST(id % 4 AS DOUBLE) AS amount")
    policy = PiiPolicy(columns={"t.amount": PiiRule(action=PiiAction.SUBSTITUTE)})

    column = (
        profile_dataframe("t", frame, detect_pii=False, pii_policy=policy, features=["numeric_fidelity"])
        .tables[0]
        .columns[0]
    )

    assert column.numeric is not None
    assert column.numeric.top_values is None


def test_relationship_key_suppression_removes_numeric_atoms(spark: SparkSession) -> None:
    profile = profile_tables(
        {
            "products": spark.range(4).selectExpr("id AS product_id"),
            "orders": spark.range(100).selectExpr(
                "id AS order_id", "id % 4 AS product_id", "CAST(id % 4 AS INT) AS bucket"
            ),
        },
        detect_pii=False,
        features=["numeric_fidelity"],
    )
    orders = next(table for table in profile.tables if table.name == "orders")
    product_id = next(column for column in orders.columns if column.name == "product_id")
    bucket = next(column for column in orders.columns if column.name == "bucket")

    assert product_id.numeric is not None
    assert product_id.numeric.top_values is None
    assert bucket.numeric is not None
    assert bucket.numeric.top_values is not None


def test_nested_numeric_atoms_require_numeric_fidelity_feature(spark: SparkSession) -> None:
    frame = spark.range(100).selectExpr(
        "array(CAST(id % 4 AS INT)) AS items",
        "named_struct('a', CAST(id % 3 AS INT)) AS pair",
    )
    off = profile_dataframe("nested", frame, detect_pii=False)
    on = profile_dataframe("nested", frame, detect_pii=False, features=["numeric_fidelity"])

    assert off.tables[0].columns[0].children is not None
    assert off.tables[0].columns[1].children is not None
    assert off.tables[0].columns[0].children[0].numeric is not None
    assert off.tables[0].columns[1].children[0].numeric is not None
    assert off.tables[0].columns[0].children[0].numeric.top_values is None
    assert off.tables[0].columns[1].children[0].numeric.top_values is None

    assert on.tables[0].columns[0].children is not None
    assert on.tables[0].columns[1].children is not None
    items = on.tables[0].columns[0].children[0].numeric
    field_a = on.tables[0].columns[1].children[0].numeric
    assert items is not None and items.top_values is not None
    assert field_a is not None and field_a.top_values is not None
    assert {entry.value for entry in items.top_values} == {0, 1, 2, 3}
    assert {entry.value for entry in field_a.top_values} == {0, 1, 2}


def test_nested_integer_children_get_histograms(spark: SparkSession) -> None:
    frame = spark.range(100).selectExpr(
        "array(CAST(id % 4 AS INT)) AS items",
        "named_struct('a', CAST(id % 3 AS INT), 'b', CAST(id % 5 AS INT)) AS pair",
    )
    columns = profile_dataframe("nested", frame).tables[0].columns

    assert columns[0].children is not None
    histogram = columns[0].children[0].numeric.histogram if columns[0].children[0].numeric else None
    assert histogram is not None and histogram.edges == [0, 1, 2, 3, 3]
    assert histogram.counts == [25, 25, 25, 25]
    assert columns[1].children is not None
    assert [child.numeric.histogram is not None for child in columns[1].children if child.numeric] == [True, True]


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([(5, 9), (6, 1)], None),
        ([(5, 10), (6, 9)], None),
        ([(5, 10), (6, 10)], ([5, 6, 6], [10, 10])),
        ([(1, 1), (2, 30), (3, 30), (4, 1)], ([1, 3, 4], [31, 31])),
    ],
)
def test_histogram_bins_hold_at_least_k_rows(
    counts: list[tuple[int, int]], expected: tuple[list[int], list[int]] | None
) -> None:
    histogram = _histogram(counts, T.IntegerType(), PrivacyPolicy())

    assert (histogram and (histogram.edges, histogram.counts)) == expected


def test_suppressed_extremes_widen_histogram_outer_edges() -> None:
    policy = PrivacyPolicy(extremes=ValueTreatment.SUPPRESSED)
    histogram = _histogram([(23, 10), (40, 10), (70, 10)], T.IntegerType(), policy)
    on_step = _histogram([(20, 10), (25, 10), (30, 10)], T.IntegerType(), policy)

    assert histogram is not None and on_step is not None
    assert histogram.generalized_outer_edges and histogram.edges == [20, 40, 70, 80]
    assert on_step.edges == [10, 25, 30, 40]
    assert _histogram([(-128, 10), (0, 10)], T.ByteType(), policy) is None
    assert _histogram([(0, 10), (2**63 - 1, 10)], T.LongType(), policy) is None


def test_int64_histogram_edges_are_lossless() -> None:
    values = {"c0_non_null": 20, "c0_value_counts": [(-(2**63), 10), (2**63 - 1, 10)]}
    histogram = _numeric_stats(T.LongType(), values, "c0", PrivacyPolicy()).histogram

    assert histogram is not None
    assert histogram.edges == [str(-(2**63)), str(2**63 - 1), str(2**63 - 1)]


def test_timestamp_fraction_is_canonical_six_digits(spark: SparkSession) -> None:
    """Spark cast-to-string drops trailing zeros (5 digits here); the engine must pad to micros."""
    frame = spark.sql(
        """
        SELECT
          TIMESTAMP '2024-02-04 16:27:43.79144' AS ts,
          TIMESTAMP_NTZ '2024-02-04 16:27:43.79144' AS ntz,
          TIMESTAMP '2024-02-04 16:27:43' AS whole
        """
    )
    columns = {column.name: column for column in profile_dataframe("fractions", frame).tables[0].columns}
    assert columns["ts"].temporal is not None
    assert columns["ntz"].temporal is not None
    assert columns["whole"].temporal is not None
    assert columns["ts"].temporal.min == "2024-02-04T16:27:43.791440Z"
    assert columns["ts"].temporal.max == "2024-02-04T16:27:43.791440Z"
    assert columns["ntz"].temporal.min == "2024-02-04T16:27:43.791440"
    assert columns["ntz"].temporal.max == "2024-02-04T16:27:43.791440"
    assert columns["whole"].temporal.min == "2024-02-04T16:27:43Z"
    assert columns["whole"].temporal.max == "2024-02-04T16:27:43Z"


def test_timestamp_extremes_are_utc_when_host_is_not(spark: SparkSession, monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        with monkeypatch.context() as patch:
            patch.setenv("TZ", "America/New_York")
            time.tzset()
            frame = spark.sql("SELECT TIMESTAMP '2026-01-02 03:04:05' AS moment")
            column = profile_dataframe("timestamps", frame).tables[0].columns[0]
    finally:
        time.tzset()
    assert column.temporal is not None
    assert column.temporal.min == "2026-01-02T03:04:05Z"
    assert column.temporal.max == "2026-01-02T03:04:05Z"


def test_profile_restores_session_time_zone(spark: SparkSession) -> None:
    key = "spark.sql.session.timeZone"
    previous = spark.conf.get(key, None)
    spark.conf.set(key, "America/Los_Angeles")
    try:
        frame = spark.sql("SELECT TIMESTAMP '2026-01-02 03:04:05' AS moment")
        column = profile_dataframe("timestamps", frame).tables[0].columns[0]
        assert spark.conf.get(key) == "America/Los_Angeles"
        assert column.temporal is not None
        assert column.temporal.min == "2026-01-02T11:04:05Z"
        assert column.temporal.max == "2026-01-02T11:04:05Z"
    finally:
        if previous is None:
            spark.conf.unset(key)
        else:
            spark.conf.set(key, previous)


def test_non_finite_float_extremes_are_omitted(spark: SparkSession) -> None:
    column = (
        profile_dataframe("non_finite", spark.createDataFrame([(float("inf"),)], "value double")).tables[0].columns[0]
    )
    assert column.numeric is not None
    assert column.numeric.min is None
    assert column.numeric.max is None
    assert "min" not in column.numeric.model_dump(exclude_none=True)
    assert "max" not in column.numeric.model_dump(exclude_none=True)


def test_lossless_decimal_and_int64_extremes_and_quantiles(spark: SparkSession) -> None:
    schema = T.StructType([T.StructField("integer", T.LongType()), T.StructField("decimal", T.DecimalType(38, 18))])
    rows = [
        (-(2**63), Decimal("-99999999999999999999.999999999999999999")),
        (2**63 - 1, Decimal("99999999999999999999.999999999999999999")),
    ] * 30
    columns = profile_dataframe("lossless", spark.createDataFrame(rows, schema)).tables[0].columns
    assert columns[0].numeric is not None and columns[1].numeric is not None
    assert columns[0].numeric.min == "-9223372036854775808"
    assert columns[0].numeric.max == "9223372036854775807"
    assert columns[1].numeric.min == "-99999999999999999999.999999999999999999"
    assert columns[1].numeric.max == "99999999999999999999.999999999999999999"
    assert columns[0].numeric.quantiles is None
    assert columns[0].numeric.histogram is not None
    assert columns[0].numeric.histogram.edges == ["-9223372036854775808", "9223372036854775807", "9223372036854775807"]


def test_lossless_decimal_quantiles(spark: SparkSession) -> None:
    values = [Decimal("1.250000000000000000"), Decimal("9.750000000000000000")]
    frame = spark.createDataFrame([(value,) for value in values] * 30, "value decimal(38,18)")
    stats = profile_dataframe("lossless", frame).tables[0].columns[0].numeric

    assert stats is not None
    quantiles = stats.quantiles or []
    assert [item.q for item in quantiles] == [0.0, 0.17, 0.34, 0.51, 0.68, 1.0]
    assert [item.value for item in quantiles] == [
        "1.250000000000000000",
        "1.250000000000000000",
        "1.250000000000000000",
        "9.750000000000000000",
        "9.750000000000000000",
        "9.750000000000000000",
    ]


def test_decimal_quantile_interiors_never_round_trip_through_float(spark: SparkSession) -> None:
    values = [
        Decimal("1.0000000000"),
        Decimal("2.0000000001"),
        Decimal("3.0000000001"),
        Decimal("4.0000000001"),
        Decimal("5.0000000001"),
        Decimal("6.0000000001"),
        Decimal("9.0000000000"),
    ]
    frame = spark.createDataFrame([(value,) for value in values for _ in range(10)], "value decimal(38,10)")
    stats = profile_dataframe("lossless", frame).tables[0].columns[0].numeric

    assert stats is not None
    assert [(item.q, item.value) for item in stats.quantiles or []] == [
        (0.0, "1.0000000000"),
        (0.15, "2.0000000001"),
        (0.3, "3.0000000001"),
        (0.45, "4.0000000001"),
        (0.6, "5.0000000001"),
        (0.75, "6.0000000001"),
        (1.0, "9.0000000000"),
    ]


def _wide_decimals(scale: int, count: int) -> list[Decimal]:
    rng = random.Random(scale)
    digits = 38 - scale
    return [
        Decimal(f"{rng.choice(['', '-'])}{rng.randrange(1, 10 ** rng.randint(1, digits))}E-{scale}")
        for _ in range(count)
    ]


@pytest.mark.parametrize("scale", [0, 10])
def test_numeric_fidelity_takes_exact_nearest_rank_decimal38_quantiles(spark: SparkSession, scale: int) -> None:
    values = _wide_decimals(scale, 600)
    frame = spark.createDataFrame([(value,) for value in values], f"value decimal(38,{scale})").repartition(3)

    baseline = profile_dataframe("wide", frame, detect_pii=False).tables[0].columns[0].numeric
    stats = profile_dataframe("wide", frame, detect_pii=False, features=["numeric_fidelity"]).tables[0].columns[0]
    assert baseline is not None and stats.numeric is not None
    assert baseline.quantiles is None or any(
        Decimal(item.value) not in set(values) for item in baseline.quantiles[1:-1]
    )
    quantiles = stats.numeric.quantiles or []
    ordered = sorted(values)
    assert len(quantiles) > 50
    assert (quantiles[0].q, quantiles[-1].q) == (0.0, 1.0)
    for item in quantiles:
        rank = max(1, math.ceil(round(item.q * 100) * len(values) / 100))
        assert item.value == format(ordered[rank - 1], "f")
    assert stats.numeric.min == format(ordered[0], "f")
    assert stats.numeric.max == format(ordered[-1], "f")


def test_numeric_fidelity_exact_decimal_quantiles_keep_privacy_rules(spark: SparkSession) -> None:
    values = _wide_decimals(0, 600)
    frame = spark.createDataFrame([(value,) for value in values], "value decimal(38,0)")
    privacy = PrivacyPolicy(min_value_count=50, extremes=ValueTreatment.SUPPRESSED)

    stats = profile_dataframe("wide", frame, privacy=privacy, detect_pii=False, features=["numeric_fidelity"])
    numeric = stats.tables[0].columns[0].numeric

    assert numeric is not None and numeric.quantiles is not None
    assert numeric.min is None and numeric.max is None
    published = {item.value for item in numeric.quantiles}
    assert not published & {format(min(values), "f"), format(max(values), "f")}
    qs = [0.0, *(item.q for item in numeric.quantiles), 1.0]
    assert all(right - left >= 50 / 600 - 1e-9 for left, right in pairwise(qs))


def test_numeric_fidelity_exact_quantiles_cover_nested_decimals(spark: SparkSession) -> None:
    values = _wide_decimals(0, 600)
    frame = spark.createDataFrame(
        [(values[index : index + 3],) for index in range(0, len(values), 3)], "value array<decimal(38,0)>"
    )

    column = profile_dataframe("wide", frame, detect_pii=False, features=["numeric_fidelity"]).tables[0].columns[0]

    element = (column.children or [])[0]
    assert element.numeric is not None and element.numeric.quantiles is not None
    assert element.numeric.quantiles[-1].value == format(max(values), "f")


@pytest.mark.parametrize(
    ("data_type", "support", "enabled", "expected"),
    [
        (T.DecimalType(38, 10), 1_000_000, True, 1_000_000),
        (T.DecimalType(16, 0), 10, True, 10),
        (T.DecimalType(38, 10), 1_000_001, True, None),
        (T.DecimalType(38, 10), 0, True, None),
        (T.DecimalType(15, 2), 10, True, None),
        (T.LongType(), 10, True, None),
        (T.DecimalType(38, 10), 10, False, None),
    ],
)
def test_exact_quantiles_only_for_wide_decimals_on_the_deterministic_path(
    data_type: T.DataType, support: int, enabled: bool, expected: int | None
) -> None:
    assert spark_engine._exact_quantile_support(data_type, support, enabled) == expected


def test_exact_quantile_ranks_are_nearest_ranks() -> None:
    ranks = spark_engine._exact_quantile_ranks(7)

    assert len(ranks) == 101
    assert ranks[0] == 1 and ranks[-1] == 7
    assert ranks[50] == 4
    assert ranks[14] == 1 and ranks[15] == 2
    assert ranks == sorted(ranks)


def test_non_decimal_quantile_result_omits_all_decimal_quantiles() -> None:
    low = Decimal("1.0000000000")
    high = Decimal("9.0000000000")
    values = {
        "c0_non_null": 60,
        "c0_min": low,
        "c0_max": high,
        "c0_quantiles": [low] * 51 + [3.0000000001] + [high] * 49,
    }

    assert _numeric_stats(T.DecimalType(38, 10), values, "c0", PrivacyPolicy()).quantiles is None
    values["c0_quantiles"] = [low] * 51 + [Decimal("3.000000001")] + [high] * 49
    assert _numeric_stats(T.DecimalType(38, 10), values, "c0", PrivacyPolicy()).quantiles is None


def test_non_integral_quantile_result_omits_all_int64_quantiles() -> None:
    low = 2**63 - 100
    high = 2**63 - 1
    values = {
        "c0_non_null": 60,
        "c0_min": low,
        "c0_max": high,
        "c0_quantiles": [low] * 34 + [float(low + 25)] + [high] * 66,
    }

    assert _numeric_stats(T.LongType(), values, "c0", PrivacyPolicy()).quantiles is None


def test_large_numeric_aggregates_do_not_overflow_in_ansi_mode(spark: SparkSession) -> None:
    key = "spark.sql.ansi.enabled"
    previous = spark.conf.get(key, None)
    spark.conf.set(key, "true")
    try:
        frame = spark.range(100_000).selectExpr(
            "IF(id % 2 = 0, 9999999999999999999999999999.9999999999, "
            "8999999999999999999999999999.9999999999)::DECIMAL(38, 10) AS scaled",
            "IF(id % 2 = 0, 99999999999999999999999999999999999999, "
            "89999999999999999999999999999999999999)::DECIMAL(38, 0) AS unscaled",
            f"IF(id % 2 = 0, {-(2**63)}, {2**63 - 1})::BIGINT AS integer",
        )

        profile = profile_dataframe("large_numeric", frame)
        columns = {column.name: column for column in profile.tables[0].columns}
        scaled = columns["scaled"].numeric
        unscaled = columns["unscaled"].numeric
        integer = columns["integer"].numeric

        assert scaled is not None and unscaled is not None and integer is not None
        assert scaled.min == "8999999999999999999999999999.9999999999"
        assert scaled.max == "9999999999999999999999999999.9999999999"
        assert scaled.mean == pytest.approx(9.5e27)
        assert scaled.stddev == pytest.approx(5e26, rel=1e-4)
        assert unscaled.min == "89999999999999999999999999999999999999"
        assert unscaled.max == "99999999999999999999999999999999999999"
        assert unscaled.mean == pytest.approx(9.5e37)
        assert unscaled.stddev == pytest.approx(5e36, rel=1e-4)
        assert integer.min == "-9223372036854775808"
        assert integer.max == "9223372036854775807"
        assert integer.mean == pytest.approx(0.0, abs=1024.0)
        assert integer.stddev == pytest.approx(2**63, rel=1e-4)
    finally:
        if previous is None:
            spark.conf.unset(key)
        else:
            spark.conf.set(key, previous)


@pytest.mark.parametrize("row_count", [1, 59, 60])
def test_suppressed_extremes_never_appear_as_quantiles(spark: SparkSession, row_count: int) -> None:
    policy = PrivacyPolicy(extremes=ValueTreatment.SUPPRESSED)
    profile = profile_dataframe(
        "private",
        spark.createDataFrame([(1, date(2026, 1, 1))] * row_count, "n int, d date"),
        privacy=policy,
    )
    assert profile.tables[0].columns[0].numeric is not None
    assert profile.tables[0].columns[1].temporal is not None
    assert profile.tables[0].columns[0].numeric.min is None
    assert profile.tables[0].columns[1].temporal.min is None
    assert profile.tables[0].columns[0].numeric.quantiles is None
    assert profile.tables[0].columns[1].temporal.quantiles is None


def test_nested_columns_have_value_counts(spark: SparkSession) -> None:
    schema = "record struct<x:int>, items array<struct<name:string>>, lookup map<string,long>"
    rows = [(Row(x=1), [Row(name="a"), Row(name=None)], {"a": 1}), (None, [], None)]
    columns = profile_dataframe("nested", spark.createDataFrame(rows, schema)).tables[0].columns
    assert columns[0].children is not None and columns[1].children is not None and columns[2].children is not None
    assert columns[1].children[0].children is not None
    assert columns[0].children[0].value_count == 2
    assert columns[1].children[0].value_count == 2
    assert columns[1].children[0].children[0].value_count == 2
    assert columns[2].children[0].value_count == 1
    assert columns[2].children[1].value_count == 1


def test_profiles_multiple_tables(spark: SparkSession) -> None:
    profile = profile_tables(
        {"first": spark.createDataFrame([(1,)], "id int"), "second": spark.createDataFrame([(2,)], "id int")}
    )
    assert [table.name for table in profile.tables] == ["first", "second"]


def test_discovers_only_exact_keys_and_relationships_without_key_literals(spark: SparkSession) -> None:
    profile = profile_tables(
        {
            "customers": spark.createDataFrame([(1,), (2,), (3,), (4,), (5,)], "customer_id long"),
            "orders": spark.createDataFrame(
                [(10, 1), (11, 1), (12, 2), (13, 3), (14, 5)], "order_id long, customer_id long"
            ),
            "order_items": spark.createDataFrame(
                [(10, 1), (10, 2), (11, 1), (12, 1), (14, 1)], "order_id long, line_no int"
            ),
            "documented_false": spark.createDataFrame([(1,), (1,), (2,)], "view_id long"),
            "wrong_type": spark.createDataFrame([("1",), ("2",)], "customer_id string"),
        },
        privacy=PrivacyPolicy(min_value_count=5),
        detect_pii=False,
    )
    tables = {table.name: table for table in profile.tables}

    assert tables["customers"].primary_key is not None
    assert tables["customers"].primary_key.columns == ["customer_id"]
    assert tables["orders"].primary_key is not None
    assert tables["orders"].primary_key.columns == ["order_id"]
    assert tables["order_items"].primary_key is not None
    assert tables["order_items"].primary_key.columns == ["order_id", "line_no"]
    assert tables["documented_false"].primary_key is None
    assert tables["wrong_type"].primary_key is not None
    assert tables["wrong_type"].primary_key.columns == ["customer_id"]

    relationships = {
        (relationship.child_table, tuple(relationship.child_columns), relationship.parent_table)
        for relationship in profile.relationships or []
    }
    assert relationships == {
        ("order_items", ("order_id",), "orders"),
        ("orders", ("customer_id",), "customers"),
    }
    assert all(relationship.coverage == 1.0 for relationship in profile.relationships or [])
    assert all(relationship.fan_out is not None for relationship in profile.relationships or [])
    assert [domain.model_dump(mode="json") for domain in profile.substitution_domains or []] == [
        {
            "name": "customers.customer_id",
            "columns": ["customers.customer_id", "orders.customer_id"],
            "serialization_version": "v1",
        },
        {
            "name": "order_items.order_id",
            "columns": ["order_items.order_id", "orders.order_id"],
            "serialization_version": "v1",
        },
    ]

    for table_name, column_name in (("customers", "customer_id"), ("orders", "order_id")):
        column = next(column for column in tables[table_name].columns if column.name == column_name)
        assert column.numeric is not None
        assert column.numeric.min is None
        assert column.numeric.max is None
        assert column.numeric.quantiles is None
        assert column.numeric.histogram is None


def test_discovers_named_unique_keys_deterministically(spark: SparkSession) -> None:
    frame = spark.createDataFrame(
        [(1, "u1", "s1"), (2, "u2", "s2"), (3, "u3", "s3")], "id long, uuid string, session_token string"
    )

    profiles = [profile_dataframe("contacts", frame, detect_pii=False) for _ in range(2)]

    assert profiles[0].tables[0].primary_key is not None
    assert profiles[0].tables[0].primary_key.columns == ["id"]
    assert [key.columns for key in profiles[0].tables[0].unique_keys or []] == [["session_token"], ["uuid"]]
    normalized = [
        profile.model_copy(update={"created_at": datetime(2000, 1, 1, tzinfo=timezone.utc)}) for profile in profiles
    ]
    assert normalized[0].model_dump_json() == normalized[1].model_dump_json()


def test_feature_flags_do_not_change_profiles(spark: SparkSession) -> None:
    frame = spark.createDataFrame([(index, f"v{index}") for index in range(20)], "id long, label string")
    fixed = datetime(2000, 1, 1, tzinfo=timezone.utc)
    baseline = profile_dataframe("t", frame, detect_pii=False).model_copy(update={"created_at": fixed})
    others = sorted(FEATURE_GROUPS - {"identifier_statistics"})
    for features in (None, [], others, ["numeric_fidelity"]):
        profile = profile_dataframe("t", frame, detect_pii=False, features=features).model_copy(
            update={"created_at": fixed}
        )
        assert profile.model_dump_json() == baseline.model_dump_json()
    with pytest.raises(ValueError, match="unknown feature group"):
        normalize_features(["not_a_group"])
    with pytest.raises(ValueError, match="unknown feature group"):
        profile_dataframe("t", frame, detect_pii=False, features=["not_a_group"])


def test_numeric_atoms_require_numeric_fidelity_feature(spark: SparkSession) -> None:
    frame = spark.createDataFrame([(index % 4, f"v{index}") for index in range(100)], "x int, label string")
    fixed = datetime(2000, 1, 1, tzinfo=timezone.utc)
    baseline = profile_dataframe("t", frame, detect_pii=False).model_copy(update={"created_at": fixed})
    features: list[str] | None
    for features in (None, []):
        profile = profile_dataframe("t", frame, detect_pii=False, features=features).model_copy(
            update={"created_at": fixed}
        )
        assert profile.model_dump_json() == baseline.model_dump_json()
    for features in (None, sorted(FEATURE_GROUPS - {"numeric_fidelity"})):
        numeric = profile_dataframe("t", frame, detect_pii=False, features=features).tables[0].columns[0].numeric
        assert numeric is not None
        assert numeric.top_values is None
    enabled = profile_dataframe("t", frame, detect_pii=False, features=["numeric_fidelity"])
    assert enabled.tables[0].columns[0].numeric is not None
    assert enabled.tables[0].columns[0].numeric.top_values is not None
    with pytest.raises(ValueError, match="unknown feature group"):
        normalize_features(["not_a_group"])
    with pytest.raises(ValueError, match="unknown feature group"):
        profile_dataframe("t", frame, detect_pii=False, features=["not_a_group"])


@pytest.mark.parametrize(
    ("counts", "k", "expected"),
    [
        ({1: 10}, 5, [(1, 1, 10)]),
        ({1: 3, 2: 4, 3: 6, 7: 2}, 5, [(1, 2, 7), (3, None, 8)]),
        ({1: 10, 3: 5, 100: 2}, 5, [(1, 1, 10), (2, None, 7)]),
        ({1: 10, 3: 3, 4: 3}, 5, [(1, 1, 10), (2, 4, 6)]),
        ({4: 6, 20: 5}, 5, [(1, 4, 6), (5, 32, 5)]),
        ({1: 2, 2: 2}, 5, None),
        ({1: 3, 2: 4}, 5, None),
        ({1: 9, 50: 2}, 5, None),
        ({}, 5, None),
    ],
)
def test_repetition_buckets_merge_sparse_ranges_upward(
    counts: dict[int, int], k: int, expected: list[tuple[int, int | None, int]] | None
) -> None:
    buckets = spark_engine._repetition_buckets(counts, k)
    assert (None if buckets is None else [(b.min, b.max, b.distinct_count) for b in buckets]) == expected


def test_repetition_buckets_never_bound_by_fewer_than_k_values() -> None:
    rng = random.Random(0)
    for _ in range(2000):
        k = rng.randint(1, 8)
        counts = {rng.randint(1, 300): rng.randint(1, 12) for _ in range(rng.randint(1, 8))}
        buckets = spark_engine._repetition_buckets(counts, k)
        if buckets is None:
            continue
        assert all(bucket.distinct_count >= k for bucket in buckets)
        assert sum(bucket.distinct_count for bucket in buckets) == sum(counts.values())
        last = buckets[-1]
        if last.max is not None:
            assert max(counts) <= last.max
            assert sum(n for occurrences, n in counts.items() if occurrences > last.max // 2) >= k


def _repetition_frame(spark: SparkSession) -> DataFrame:
    rows = [
        (
            index,
            f"p{index // 2 if index < 40 else index}",
            index % 3,
            ["a", "b"][index % 2],
            f"s{index % 30}",
            1000 + index,
            index,
        )
        for index in range(80)
    ]
    return spark.createDataFrame(
        rows, "id long, phone string, small int, label string, secret string, account long, tiny tinyint"
    )


def test_repetition_is_emitted_only_with_identifier_statistics(spark: SparkSession) -> None:
    frame = _repetition_frame(spark)
    fixed = datetime(2000, 1, 1, tzinfo=timezone.utc)
    privacy = PrivacyPolicy(min_value_count=5)
    off = profile_dataframe("t", frame, privacy=privacy, detect_pii=False).model_copy(update={"created_at": fixed})
    on = [
        profile_dataframe("t", frame, privacy=privacy, detect_pii=False, features=["identifier_statistics"]).model_copy(
            update={"created_at": fixed}
        )
        for _ in range(2)
    ]

    assert all(column.repetition is None for column in off.tables[0].columns)
    assert on[0].model_dump_json() == on[1].model_dump_json()
    columns = {column.name: column for column in on[0].tables[0].columns}
    assert columns["id"].repetition is None
    assert columns["small"].repetition is None
    assert columns["tiny"].repetition is None
    assert columns["label"].repetition is None
    phone = [(b.min, b.max, b.distinct_count) for b in columns["phone"].repetition or []]
    assert phone == [(1, 1, 40), (2, 2, 20)]
    assert [(b.min, b.max, b.distinct_count) for b in columns["secret"].repetition or []] == [(1, 2, 10), (3, 4, 20)]
    assert [(b.min, b.max, b.distinct_count) for b in columns["account"].repetition or []] == [(1, 1, 80)]
    assert on[0].model_dump(exclude={"tables"}) == off.model_dump(exclude={"tables"})
    stripped = on[0].model_copy(
        update={
            "tables": [
                table.model_copy(
                    update={"columns": [column.model_copy(update={"repetition": None}) for column in table.columns]}
                )
                for table in on[0].tables
            ]
        }
    )
    assert stripped.model_dump_json() == off.model_dump_json()
    Profile.model_validate(on[0].model_dump(), context={"strict": True})


def test_repetition_skips_pii_dropped_columns_and_foreign_keys(spark: SparkSession) -> None:
    parents = spark.createDataFrame(
        [(index, f"n{index // 2 if index < 20 else index}") for index in range(30)], "customer_id long, name string"
    )
    children = spark.createDataFrame(
        [(index, index % 30, f"c{index % 15}") for index in range(90)], "order_id long, customer_id long, code string"
    )
    policy = PiiPolicy(columns={"orders.code": PiiRule(action=PiiAction.DROP)})
    profile = profile_tables(
        {"customers": parents, "orders": children},
        privacy=PrivacyPolicy(min_value_count=5),
        detect_pii=False,
        pii_policy=policy,
        features=["identifier_statistics"],
    )
    columns = {(table.name, column.name): column for table in profile.tables for column in table.columns}

    assert profile.relationships
    assert columns[("orders", "customer_id")].repetition is None
    assert columns[("orders", "code")].repetition is None
    assert columns[("customers", "name")].repetition is not None
