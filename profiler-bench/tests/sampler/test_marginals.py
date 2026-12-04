from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal

import numpy as np
import pytest
from pyspark.sql import SparkSession
from pyspark.sql import types as T

from dbldatagen_profiler.model import (
    DistinctCount,
    Histogram,
    LengthStats,
    LogicalType,
    NumericStats,
    NumericValueFrequency,
    Quantile,
    StringStats,
    TableProfile,
    TemporalStats,
    ValueFrequency,
)
from profiler_bench.sampler import sample

from .profiles import column, profile


@pytest.mark.parametrize(
    ("name", "stats", "expected_mean", "mean_tolerance", "expected_std", "std_tolerance"),
    [
        (
            "histogram",
            NumericStats(histogram=Histogram(edges=[0.0, 10.0, 20.0], counts=[1_250, 3_750])),
            12.5,
            0.35,
            None,
            None,
        ),
        (
            "quantiles",
            NumericStats(quantiles=[Quantile(q=0, value=0.0), Quantile(q=0.5, value=10.0), Quantile(q=1, value=20.0)]),
            10.0,
            0.25,
            None,
            None,
        ),
        (
            "truncated_normal",
            NumericStats(min=-4.0, max=4.0, mean=0.5, stddev=0.8),
            0.5,
            0.05,
            0.8,
            0.05,
        ),
        ("uniform", NumericStats(min=2.0, max=8.0), 5.0, 0.08, math.sqrt(3), 0.08),
    ],
)
def test_numeric_marginal_paths_recover_statistics(
    spark: SparkSession,
    name: str,
    stats: NumericStats,
    expected_mean: float,
    mean_tolerance: float,
    expected_std: float | None,
    std_tolerance: float | None,
) -> None:
    result = sample(
        profile(TableProfile(name="t", row_count=5_000, columns=[column("x", LogicalType.FLOAT64, numeric=stats)])),
        spark,
        seed=12,
    )
    values = np.asarray([row.x for row in result.tables["t"].collect()])

    assert float(values.mean()) == pytest.approx(expected_mean, abs=mean_tolerance)
    if expected_std is not None and std_tolerance is not None:
        assert float(values.std(ddof=1)) == pytest.approx(expected_std, abs=std_tolerance)
    if name == "histogram":
        assert float(np.mean(values >= 10)) == pytest.approx(0.75, abs=0.03)
    if name == "quantiles":
        assert np.quantile(values, [0.25, 0.5, 0.75]).tolist() == pytest.approx([5, 10, 15], abs=0.35)
    fields = result.report.columns["t.x"].used + result.report.columns["t.x"].approximated
    assert any(name in field for field in fields)


@pytest.mark.parametrize(
    ("kind", "values", "expected"),
    [
        (LogicalType.INT64, [("9223372036854775806", 0.3)], 9223372036854775806),
        (LogicalType.DECIMAL, [("123456.7800", 0.2)], Decimal("123456.7800")),
        (LogicalType.FLOAT64, [(3.25, 0.4)], 3.25),
    ],
)
def test_numeric_top_values_draw_exact_seeded_atoms(
    spark: SparkSession, kind: LogicalType, values: list[tuple[object, float]], expected: object
) -> None:
    kwargs = {"precision": 12, "scale": 4} if kind == LogicalType.DECIMAL else {}
    bounds: tuple[object, object] = (0.0, 10.0)
    if kind == LogicalType.INT64:
        bounds = ("0", "10")
    elif kind == LogicalType.DECIMAL:
        bounds = ("0.0000", "10.0000")
    stats = NumericStats(
        quantiles=[Quantile(q=0, value=bounds[0]), Quantile(q=1, value=bounds[1])],
        top_values=[NumericValueFrequency(value=value, frequency=frequency) for value, frequency in values],
    )
    request = profile(TableProfile(name="t", row_count=1_000, columns=[column("x", kind, numeric=stats, **kwargs)]))

    first = sample(request, spark, seed=77)
    second = sample(request, spark, seed=77)
    rows = [row.x for row in first.tables["t"].collect()]

    assert rows.count(expected) == round(1_000 * values[0][1])
    assert first.tables["t"].collect() == second.tables["t"].collect()
    assert "numeric.top_values" in first.report.columns["t.x"].used


@pytest.mark.parametrize("row_count", [101, 999, 1_001, 5_003])
def test_full_coverage_numeric_atoms_allocate_every_row(spark: SparkSession, row_count: int) -> None:
    stats = NumericStats(
        quantiles=[Quantile(q=0, value=0), Quantile(q=1, value=4)],
        top_values=[NumericValueFrequency(value=value, frequency=0.2) for value in range(5)],
    )
    request = profile(
        TableProfile(name="t", row_count=row_count, columns=[column("x", LogicalType.INT32, numeric=stats)])
    )

    values = [row.x for row in sample(request, spark, seed=73).tables["t"].collect()]

    assert len(values) == row_count
    assert all(abs(values.count(value) - row_count * 0.2) <= 1 for value in range(5))


def test_full_coverage_histogram_atoms_allocate_rounding_remainder(spark: SparkSession) -> None:
    row_count = 1_001
    stats = NumericStats(
        histogram=Histogram(edges=[0, 1, 2, 3, 4, 4], counts=[200, 200, 200, 200, 201]),
        top_values=[NumericValueFrequency(value=value, frequency=0.2) for value in range(5)],
    )
    request = profile(
        TableProfile(name="t", row_count=row_count, columns=[column("x", LogicalType.INT32, numeric=stats)])
    )

    values = [row.x for row in sample(request, spark, seed=79).tables["t"].collect()]

    assert len(values) == row_count
    assert sorted(values.count(value) for value in range(5)) == [200, 200, 200, 200, 201]


def test_partial_coverage_numeric_atom_rounding_is_unchanged(spark: SparkSession) -> None:
    row_count = 1_001
    stats = NumericStats(
        quantiles=[Quantile(q=0, value=0), Quantile(q=1, value=10)],
        top_values=[NumericValueFrequency(value=5, frequency=0.2)],
    )
    request = profile(
        TableProfile(name="t", row_count=row_count, columns=[column("x", LogicalType.INT32, numeric=stats)])
    )

    values = [row.x for row in sample(request, spark, seed=83).tables["t"].collect()]

    assert len(values) == row_count
    assert values.count(5) == round(row_count * 0.2)


def test_empty_residual_support_assigns_leftovers_to_atoms(spark: SparkSession) -> None:
    row_count = 101
    stats = NumericStats(
        quantiles=[Quantile(q=0, value=0), Quantile(q=0.5, value=1), Quantile(q=1, value=1)],
        top_values=[
            NumericValueFrequency(value=0, frequency=0.4),
            NumericValueFrequency(value=1, frequency=0.4),
        ],
    )
    request = profile(
        TableProfile(name="t", row_count=row_count, columns=[column("x", LogicalType.INT32, numeric=stats)])
    )

    values = [row.x for row in sample(request, spark, seed=89).tables["t"].collect()]

    assert len(values) == row_count
    assert sorted((values.count(0), values.count(1))) == [50, 51]


def test_numeric_top_values_preserve_residual_distinct_count(spark: SparkSession) -> None:
    stats = NumericStats(
        quantiles=[
            Quantile(q=0, value=10.0),
            Quantile(q=0.9, value=10.0),
            Quantile(q=1, value=100.0),
        ],
        top_values=[NumericValueFrequency(value=10.0, frequency=0.9)],
    )
    request = profile(
        TableProfile(
            name="t",
            row_count=5_000,
            columns=[
                column(
                    "x",
                    LogicalType.FLOAT64,
                    numeric=stats,
                    distinct_count=DistinctCount(value=81, exact=True),
                )
            ],
        )
    )

    result = sample(request, spark, seed=91)
    values = [row.x for row in result.tables["t"].collect()]

    assert len(set(values)) == 81
    assert values.count(10.0) == 4_500
    assert "distinct_count" in result.report.columns["t.x"].used


def test_numeric_top_values_remove_atoms_from_histogram_residual(spark: SparkSession) -> None:
    stats = NumericStats(
        histogram=Histogram(edges=[0, 10, 20], counts=[6_000, 4_000]),
        top_values=[NumericValueFrequency(value=5, frequency=0.2)],
    )
    request = profile(TableProfile(name="t", row_count=10_000, columns=[column("x", LogicalType.INT32, numeric=stats)]))

    values = [row.x for row in sample(request, spark, seed=37).tables["t"].collect()]
    residual = [value for value in values if value != 5]

    assert values.count(5) == 2_000
    assert 5 not in residual
    assert sum(value >= 10 for value in residual) / len(residual) == pytest.approx(0.5, abs=0.02)


def test_numeric_top_values_remove_plateau_from_quantile_residual(spark: SparkSession) -> None:
    stats = NumericStats(
        quantiles=[
            Quantile(q=0, value=0),
            Quantile(q=0.4, value=0),
            Quantile(q=0.7, value=10),
            Quantile(q=1, value=20),
        ],
        top_values=[NumericValueFrequency(value=0, frequency=0.4)],
    )
    request = profile(TableProfile(name="t", row_count=10_000, columns=[column("x", LogicalType.INT32, numeric=stats)]))

    values = [row.x for row in sample(request, spark, seed=41).tables["t"].collect()]
    residual = [value for value in values if value != 0]

    assert values.count(0) == 4_000
    assert 0 not in residual
    assert np.quantile(residual, [0.25, 0.5, 0.75]).tolist() == pytest.approx([5, 10, 15], abs=1)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (LogicalType.INT32, 0),
        (LogicalType.FLOAT64, 0.0),
        (LogicalType.DATE, date(1970, 1, 1)),
        (LogicalType.TIMESTAMP_NTZ, datetime(1970, 1, 1)),
    ],
)
def test_type_defaults_are_valid(spark: SparkSession, kind: LogicalType, expected: object) -> None:
    frame = sample(profile(TableProfile(name="t", row_count=20, columns=[column("x", kind)])), spark, seed=2).tables[
        "t"
    ]

    values = {row.x for row in frame.collect()}

    assert values == {expected}


def test_boolean_default_is_balanced(spark: SparkSession) -> None:
    values = (
        sample(
            profile(TableProfile(name="t", row_count=2_000, columns=[column("x", LogicalType.BOOLEAN)])), spark, seed=2
        )
        .tables["t"]
        .collect()
    )

    assert sum(row.x for row in values) / len(values) == pytest.approx(0.5, abs=0.04)


def test_integer_histogram_rounds_and_stays_in_range(spark: SparkSession) -> None:
    stats = NumericStats(histogram=Histogram(edges=[1, 5, 10], counts=[1_000, 1_000]))
    frame = sample(
        profile(TableProfile(name="t", row_count=2_000, columns=[column("x", LogicalType.INT32, numeric=stats)])),
        spark,
        seed=3,
    ).tables["t"]

    values = [row.x for row in frame.collect()]

    assert all(isinstance(value, int) and 1 <= value <= 10 for value in values)
    assert 10 in values
    assert np.mean(values) == pytest.approx(5.0, abs=0.2)


def test_decimal_preserves_precision_scale_and_distribution(spark: SparkSession) -> None:
    stats = NumericStats(min="10.00", max="20.00")
    frame = sample(
        profile(
            TableProfile(
                name="t",
                row_count=1_000,
                columns=[column("amount", LogicalType.DECIMAL, precision=8, scale=2, numeric=stats)],
            )
        ),
        spark,
        seed=4,
    ).tables["t"]
    values = [row.amount for row in frame.collect()]

    assert frame.schema["amount"].dataType == T.DecimalType(8, 2)
    assert all(isinstance(value, Decimal) and value.as_tuple().exponent == -2 for value in values)
    assert float(np.mean([float(value) for value in values])) == pytest.approx(15.0, abs=0.2)


def test_decimal_histogram_uses_half_open_bins_and_closed_last_bin(spark: SparkSession) -> None:
    stats = NumericStats(histogram=Histogram(edges=["10.00", "10.02", "10.04"], counts=[1_000, 1_000]))
    rows = (
        sample(
            profile(
                TableProfile(
                    name="t",
                    row_count=2_000,
                    columns=[column("amount", LogicalType.DECIMAL, precision=6, scale=2, numeric=stats)],
                )
            ),
            spark,
            seed=41,
        )
        .tables["t"]
        .collect()
    )
    values = {row.amount for row in rows}

    assert Decimal("10.02") in values
    assert Decimal("10.04") in values
    assert values <= {Decimal("10.00"), Decimal("10.01"), Decimal("10.02"), Decimal("10.03"), Decimal("10.04")}


@pytest.mark.parametrize(
    ("scale", "low", "high"),
    [
        (0, "-" + "9" * 38, "9" * 38),
        (10, "-" + "9" * 28 + "." + "9" * 10, "9" * 28 + "." + "9" * 10),
    ],
)
def test_decimal38_quantiles_interpolate_at_column_precision(
    spark: SparkSession, scale: int, low: str, high: str
) -> None:
    middle = "31415926535897932384626433832795028841"[: 38 - scale] + ("." + "2718281828" if scale else "")
    stats = NumericStats(quantiles=[Quantile(q=0, value=low), Quantile(q=0.5, value=middle), Quantile(q=1, value=high)])
    values = [
        row.amount
        for row in sample(
            profile(
                TableProfile(
                    name="t",
                    row_count=2_000,
                    columns=[column("amount", LogicalType.DECIMAL, precision=38, scale=scale, numeric=stats)],
                )
            ),
            spark,
            seed=7,
        )
        .tables["t"]
        .collect()
    ]

    assert all(value.as_tuple().exponent == -scale for value in values)
    assert all(Decimal(low) <= value <= Decimal(high) for value in values)
    assert len(set(values)) == len(values)
    assert np.mean([value > Decimal(middle) for value in values]) == pytest.approx(0.5, abs=0.05)
    assert np.mean([str(value).replace(".", "")[-10:] != "0" * 10 for value in values]) > 0.99


def test_decimal38_histogram_draws_exact_units(spark: SparkSession) -> None:
    high = "9" * 38
    stats = NumericStats(histogram=Histogram(edges=["0", "1" + "0" * 37, high], counts=[1_000, 1_000]))
    values = [
        row.amount
        for row in sample(
            profile(
                TableProfile(
                    name="t",
                    row_count=2_000,
                    columns=[column("amount", LogicalType.DECIMAL, precision=38, scale=0, numeric=stats)],
                )
            ),
            spark,
            seed=8,
        )
        .tables["t"]
        .collect()
    ]

    assert all(Decimal(0) <= value <= Decimal(high) for value in values)
    assert sum(int(value) % 2**20 == 0 for value in values) < 10


@pytest.mark.parametrize(
    ("kind", "stats", "expected"),
    [
        (
            LogicalType.DATE,
            TemporalStats(quantiles=[Quantile(q=0, value="2020-01-01"), Quantile(q=1, value="2020-01-11")]),
            date(2020, 1, 6),
        ),
        (
            LogicalType.TIMESTAMP_NTZ,
            TemporalStats(min="2020-01-01T00:00:00", max="2020-01-03T00:00:00"),
            datetime(2020, 1, 2),
        ),
    ],
)
def test_temporal_marginals_recover_midpoint(
    spark: SparkSession, kind: LogicalType, stats: TemporalStats, expected: date | datetime
) -> None:
    frame = sample(
        profile(TableProfile(name="t", row_count=3_000, columns=[column("x", kind, temporal=stats)])),
        spark,
        seed=5,
    ).tables["t"]
    values = [row.x for row in frame.collect()]
    midpoint = sorted(values)[len(values) // 2]
    tolerance = 1 if kind == LogicalType.DATE else 7_200

    if kind == LogicalType.DATE:
        assert abs((midpoint - expected).days) <= tolerance
    else:
        assert abs((midpoint - expected).total_seconds()) <= tolerance


def test_top_values_other_mass_and_distinct_count(spark: SparkSession) -> None:
    stats = StringStats(
        top_values=[ValueFrequency(value="red", frequency=0.3), ValueFrequency(value="blue", frequency=0.2)],
        length=LengthStats(min=8, max=8),
    )
    frame = sample(
        profile(
            TableProfile(
                name="t",
                row_count=5_000,
                columns=[
                    column(
                        "color",
                        LogicalType.STRING,
                        string=stats,
                        nullable=True,
                        null_fraction=0.2,
                        distinct_count=DistinctCount(value=12, exact=True),
                    )
                ],
            )
        ),
        spark,
        seed=6,
    ).tables["t"]
    counts = {row.color: row["count"] for row in frame.groupBy("color").count().collect()}
    nulls = counts.pop(None)
    total = sum(counts.values())
    observed = [counts["red"] / total, counts["blue"] / total, 1 - (counts["red"] + counts["blue"]) / total]
    tvd = 0.5 * sum(abs(actual - target) for actual, target in zip(observed, [0.3, 0.2, 0.5], strict=True))

    assert tvd <= 0.02
    assert nulls == 1_000
    assert counts["red"] == 1_200
    assert counts["blue"] == 800
    assert len(counts) == pytest.approx(12, abs=1)


def test_non_finite_values_are_reproduced(spark: SparkSession) -> None:
    stats = NumericStats(min=float("-inf"), max=float("inf"), mean=0.0, stddev=1.0)
    values = (
        sample(
            profile(TableProfile(name="t", row_count=1_000, columns=[column("x", LogicalType.FLOAT64, numeric=stats)])),
            spark,
            seed=7,
        )
        .tables["t"]
        .collect()
    )
    numbers = [row.x for row in values]

    assert float("-inf") in numbers
    assert float("inf") in numbers
