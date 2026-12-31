"""Tests for default string fidelity (graduated `string_fidelity`): run-length pattern splits and length spread."""

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import types as T

from dbldatagen_profiler.engines.spark import patterns
from dbldatagen_profiler.engines.spark.engine import profile_dataframe
from dbldatagen_profiler.engines.spark.patterns import FINE, patterns_for
from dbldatagen_profiler.model import PrivacyPolicy


pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")

POLICY = PrivacyPolicy(min_value_count=10)


def _counts(values: dict[str, int]) -> dict[str, object]:
    fine: dict[str, int] = {}
    for value, count in values.items():
        key = patterns._item(value, FINE, 10)
        assert key is not None
        fine[key] = fine.get(key, 0) + count
    return {"s0_0": [{"item": key, "count": count} for key, count in fine.items()], "s0_0_n": sum(fine.values())}


def _regexes(values: dict[str, int]) -> list[tuple[str, float]]:
    shapes = patterns.shapes_from_counts(_counts(values), 0, 10)
    return [(p.regex, p.coverage) for p in patterns_for(shapes, sum(values.values()), 10, literal_free=True) or []]


def test_a_run_length_most_rows_share_splits_the_shape() -> None:
    values = {"1234 Main St": 90, "12 Main St": 10}

    assert _regexes(values) == [
        (r"\d{4}[ ][A-Z][a-z]{3}[ ][A-Z][a-z]", 0.9),
        (r"\d{2}[ ][A-Z][a-z]{3}[ ][A-Z][a-z]", 0.1),
    ]


@pytest.mark.parametrize(
    ("values", "merged"),
    [
        ({"1234 Main St": 95, "12 Main St": 5}, r"\d{2,4}[ ][A-Z][a-z]{3}[ ][A-Z][a-z]"),
        ({"1234 Main St": 40, "123 Main St": 30, "12 Main St": 30}, r"\d{2,4}[ ][A-Z][a-z]{3}[ ][A-Z][a-z]"),
    ],
    ids=["minority-below-k", "no-majority"],
)
def test_shapes_stay_merged_without_a_k_safe_majority(values: dict[str, int], merged: str) -> None:
    assert _regexes(values) == [(merged, 1.0)]


def test_split_parts_still_need_a_large_language() -> None:
    values = {"Abcdefgh": 60, "Abc": 40}

    assert [regex for regex, _ in _regexes(values)] == [r"[A-Z][a-z]{7}"]


@pytest.mark.spark
def test_default_splits_nested_patterns_and_publishes_length_spread(spark: SparkSession) -> None:
    schema = T.StructType([T.StructField("address", T.StructType([T.StructField("street", T.StringType())]))])
    rows = [((f"{1000 + i} Elmwood Rd",),) for i in range(450)] + [((f"{i % 90 + 10} Elmwood Rd",),) for i in range(50)]
    df = spark.createDataFrame(rows, schema)

    (street,) = profile_dataframe("t", df, privacy=POLICY).tables[0].columns[0].children or []

    assert street.string is not None and street.string.length is not None
    assert [(p.regex, p.coverage) for p in street.string.patterns or []] == [
        (r"\d{4}[ ][A-Z][a-z]{6}[ ][A-Z][a-z]", 0.9),
        (r"\d{2}[ ][A-Z][a-z]{6}[ ][A-Z][a-z]", 0.1),
    ]
    assert street.string.length.stddev == pytest.approx(0.6006, abs=1e-3)


@pytest.mark.spark
def test_default_splits_top_level_patterns_and_rejects_the_retired_flag(spark: SparkSession) -> None:
    rows = [(f"{1000 + i} Elmwood Rd",) for i in range(450)] + [(f"{i % 90 + 10} Elmwood Rd",) for i in range(50)]
    df = spark.createDataFrame(rows, "street string")

    (column,) = profile_dataframe("t", df, privacy=POLICY).tables[0].columns

    assert column.string is not None and column.string.length is not None
    assert column.string.length.stddev == pytest.approx(0.6006, abs=1e-3)
    assert [(p.regex, p.coverage) for p in column.string.patterns or []] == [
        (r"\d{4}[ ][A-Z][a-z]{6}[ ][A-Z][a-z]", 0.9),
        (r"\d{2}[ ][A-Z][a-z]{6}[ ][A-Z][a-z]", 0.1),
    ]
    with pytest.raises(ValueError, match="unknown feature group"):
        profile_dataframe("t", df, privacy=POLICY, features=["string_fidelity"])


@pytest.mark.spark
@pytest.mark.parametrize(("rows", "published"), [(9, False), (10, True)])
def test_string_length_stddev_needs_k_non_null_values(spark: SparkSession, rows: int, published: bool) -> None:
    values = [(f"{'x' * (3 + i % 4)}",) for i in range(rows)] + [(None,)] * 20
    df = spark.createDataFrame(values, "code string")

    (column,) = profile_dataframe("t", df, privacy=POLICY).tables[0].columns

    assert column.string is not None and column.string.length is not None
    assert (column.string.length.stddev is not None) is published


@pytest.mark.spark
@pytest.mark.parametrize(("rows", "published"), [(9, False), (10, True)])
def test_nested_string_length_stddev_needs_k_non_null_values(spark: SparkSession, rows: int, published: bool) -> None:
    values = [((f"{'x' * (3 + i % 4)}",),) for i in range(rows)] + [((None,),)] * 20
    df = spark.createDataFrame(values, "record struct<code: string>")

    (code,) = profile_dataframe("t", df, privacy=POLICY).tables[0].columns[0].children or []

    assert code.string is not None and code.string.length is not None
    assert (code.string.length.stddev is not None) is published
