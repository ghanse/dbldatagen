from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from dbldatagen_profiler.model import (
    DependenceMethod,
    Dependency,
    LogicalType,
    NumericStats,
    Quantile,
    RepetitionBucket,
    StringStats,
    TableProfile,
    ValueFrequency,
)
from profiler_bench.sampler import core
from profiler_bench.sampler.report import ReportBuilder

from .profiles import column


ZIP_STATS = StringStats(
    top_values=[
        ValueFrequency(value="10001", frequency=0.30),
        ValueFrequency(value="10002", frequency=0.15),
        ValueFrequency(value="10003", frequency=0.10),
        ValueFrequency(value="10004", frequency=0.05),
    ],
    patterns=[{"regex": "1[0-9]{4}", "coverage": 1.0}],
)
ZIP_BUCKETS = [
    RepetitionBucket(min=1, max=1, distinct_count=40),
    RepetitionBucket(min=2, max=9, distinct_count=30),
    RepetitionBucket(min=10, max=None, distinct_count=10),
]
X_STATS = NumericStats(quantiles=[Quantile(q=0, value=0.0), Quantile(q=0.5, value=50.0), Quantile(q=1, value=100.0)])
ID_STATS = NumericStats(
    quantiles=[Quantile(q=0, value="0"), Quantile(q=0.5, value="5000"), Quantile(q=1, value="100000")]
)


def _generate(table: TableProfile, seed: int = 5) -> dict[str, list]:
    return core._generate_table(table, table.row_count, seed, ReportBuilder())


def _zip_table(repetition: list[RepetitionBucket] | None) -> TableProfile:
    return TableProfile(
        name="trips",
        row_count=1_000,
        columns=[
            column("zip", LogicalType.STRING, string=ZIP_STATS, repetition=repetition),
            column("fare", LogicalType.FLOAT64, numeric=X_STATS),
        ],
    )


def test_repetition_keeps_the_most_frequent_value_on_the_largest_bucket() -> None:
    plain = Counter(_generate(_zip_table(None))["zip"])
    relabeled = Counter(_generate(_zip_table(ZIP_BUCKETS))["zip"])

    top = [value for value, _ in plain.most_common(3)]
    assert top[0] == "10001"
    assert [value for value, _ in relabeled.most_common(3)] == top
    assert relabeled["10001"] == max(relabeled.values())


def test_repetition_matches_declared_bucket_histogram() -> None:
    relabeled = Counter(_generate(_zip_table(ZIP_BUCKETS))["zip"])
    histogram = [
        sum(bucket.min <= repeats <= (bucket.max or repeats) for repeats in relabeled.values())
        for bucket in ZIP_BUCKETS
    ]

    assert histogram == [bucket.distinct_count for bucket in ZIP_BUCKETS]
    assert sum(relabeled.values()) == 1_000


def test_repetition_preserves_copula_correlation() -> None:
    def spearman(repetition: list[RepetitionBucket] | None) -> float:
        table = TableProfile(
            name="t",
            row_count=5_000,
            columns=[
                column("x", LogicalType.INT64, numeric=ID_STATS, repetition=repetition),
                column("y", LogicalType.FLOAT64, numeric=X_STATS),
            ],
            dependencies=[Dependency(columns=("x", "y"), method=DependenceMethod.PEARSON, value=0.8)],
        )
        columns = _generate(table, seed=24)
        return float(pd.Series(columns["x"]).corr(pd.Series(columns["y"]), method="spearman"))

    buckets = [
        RepetitionBucket(min=1, max=1, distinct_count=500),
        RepetitionBucket(min=2, max=20, distinct_count=300),
    ]

    assert spearman(buckets) == pytest.approx(spearman(None), abs=0.05)


def test_no_buckets_is_byte_identical() -> None:
    values = ["b", "a", "b"]
    assert (
        core._apply_repetition(
            column("v", LogicalType.STRING), values, 3, np.random.default_rng(0), ReportBuilder(), "t.v"
        )
        is values
    )
    plain = _generate(_zip_table(None))
    assert _generate(_zip_table(ZIP_BUCKETS))["fare"] == plain["fare"]
