"""Reference sampler support for ordered temporal pairs."""

from datetime import datetime, timezone

import numpy as np
import pytest
from pyspark.sql import SparkSession

from dbldatagen_profiler.model import LogicalType, Quantile, TableProfile, TemporalPair, TemporalStats
from profiler_bench.sampler import sample

from .profiles import column, profile


HOUR = 60 * 60 * 1_000_000


def _table(*, with_pair: bool = True) -> TableProfile:
    start = TemporalStats(
        min="2025-01-01T00:00:00.000000Z",
        max="2025-02-01T00:00:00.000000Z",
        quantiles=[
            Quantile(q=0.1, value="2025-01-04T00:00:00.000000Z"),
            Quantile(q=0.5, value="2025-01-16T00:00:00.000000Z"),
            Quantile(q=0.9, value="2025-01-29T00:00:00.000000Z"),
        ],
    )
    end = TemporalStats(
        min="2025-01-01T00:00:00.000000Z",
        max="2025-02-02T00:00:00.000000Z",
        quantiles=[
            Quantile(q=0.1, value="2025-01-05T00:00:00.000000Z"),
            Quantile(q=0.5, value="2025-01-17T00:00:00.000000Z"),
            Quantile(q=0.9, value="2025-01-30T00:00:00.000000Z"),
        ],
    )
    pairs = None
    if with_pair:
        pairs = [
            TemporalPair(
                columns=("check_in", "check_out"),
                paired_count=9_000,
                ordering_fraction=0.99,
                lag_quantiles=[
                    Quantile(q=0.1, value=HOUR),
                    Quantile(q=0.25, value=2 * HOUR),
                    Quantile(q=0.5, value=4 * HOUR),
                    Quantile(q=0.75, value=6 * HOUR),
                    Quantile(q=0.9, value=8 * HOUR),
                ],
            )
        ]
    return TableProfile(
        name="stays",
        row_count=10_000,
        columns=[
            column("check_in", LogicalType.TIMESTAMP, nullable=True, null_fraction=0.1, temporal=start),
            column("check_out", LogicalType.TIMESTAMP, nullable=True, null_fraction=0.1, temporal=end),
        ],
        temporal_pairs=pairs,
    )


def test_sampler_reproduces_ordering_and_lag_quantiles_without_changing_earlier_marginal(
    spark: SparkSession,
) -> None:
    baseline = sample(profile(_table(with_pair=False)), spark, seed=91).tables["stays"].orderBy("__row_id").collect()
    result = sample(profile(_table()), spark, seed=91)
    rows = result.tables["stays"].orderBy("__row_id").collect()
    paired = [row for row in rows if row.check_in is not None and row.check_out is not None]
    lags = [
        (row.check_out.replace(tzinfo=timezone.utc) - row.check_in.replace(tzinfo=timezone.utc)).total_seconds()
        for row in paired
        if row.check_out >= row.check_in
    ]

    assert [row.check_in for row in rows] == [row.check_in for row in baseline]
    assert sum(row.check_out >= row.check_in for row in paired) / len(paired) == pytest.approx(0.99, abs=0.003)
    assert np.quantile(lags, [0.25, 0.5, 0.75]) == pytest.approx([2 * 3600, 4 * 3600, 6 * 3600], abs=300)
    assert sum(row.check_in is None for row in rows) == 1_000
    assert sum(row.check_out is None for row in rows) == 1_000
    assert min(row.check_out for row in rows if row.check_out is not None) >= datetime(2025, 1, 1)
    assert max(row.check_out for row in rows if row.check_out is not None) <= datetime(2025, 2, 2)
    for name in ("stays.check_in", "stays.check_out"):
        assert "temporal_pairs.lag_quantiles" in result.report.columns[name].used


def test_absent_temporal_pairs_leave_generated_rows_byte_identical(spark: SparkSession) -> None:
    request = profile(_table(with_pair=False))

    first = sample(request, spark, seed=92).tables["stays"].toJSON().collect()
    second = sample(request.model_copy(deep=True), spark, seed=92).tables["stays"].toJSON().collect()

    assert first == second
