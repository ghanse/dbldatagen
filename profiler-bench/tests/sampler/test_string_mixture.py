from __future__ import annotations

import itertools
import re
import statistics

import numpy as np
import pytest
from pyspark.sql import SparkSession

from dbldatagen_profiler.model import (
    DistinctCount,
    KeyCandidate,
    LengthStats,
    LogicalType,
    Pattern,
    StringStats,
    TableProfile,
    ValueFrequency,
)
from profiler_bench.sampler import sample
from profiler_bench.sampler.regex import class_runs, iter_matches, pattern_alphabet
from profiler_bench.sampler.strings import string_mixture

from .profiles import column, profile


ZIP4 = r"\d{5}-\d{4}"
PHONE_US = r"\(\d{3}\)[ ]\d{3}-\d{4}"
PHONE_INTL = r"\+\d-\d{3}-\d{3}-\d{4}"


def _values(table: TableProfile, name: str, spark: SparkSession, seed: int = 3) -> list[str]:
    rows = sample(profile(table), spark, seed=seed).tables[table.name].collect()
    return [row[name] for row in rows]


def _share(values: list[str], regex: str) -> float:
    return sum(bool(re.fullmatch(regex, value)) for value in values) / len(values)


def test_uncovered_share_is_drawn_from_pattern_alphabet_at_residual_length(spark: SparkSession) -> None:
    stats = StringStats(
        length=LengthStats(min=5, max=10, mean=0.8 * 5 + 0.2 * 10), patterns=[Pattern(regex=ZIP4, coverage=0.2)]
    )
    table = TableProfile(name="t", row_count=4_000, columns=[column("zip", LogicalType.STRING, string=stats)])
    values = _values(table, "zip", spark=spark)

    assert _share(values, ZIP4) == pytest.approx(0.2, abs=0.03)
    assert _share(values, r"\d{5}") == pytest.approx(0.8, abs=0.03)


def test_residual_follows_the_class_runs_of_the_largest_pattern(spark: SparkSession) -> None:
    stats = StringStats(
        length=LengthStats(min=4, max=8, mean=0.3 * 4.5 + 0.7 * 7),
        patterns=[Pattern(regex=r"[A-Z][a-z]{5,7}", coverage=0.7)],
    )
    table = TableProfile(name="t", row_count=2_000, columns=[column("city", LogicalType.STRING, string=stats)])
    values = _values(table, "city", spark)

    assert all(re.fullmatch(r"[A-Z][a-z]+", value) for value in values)
    assert sum(len(value) < 6 for value in values) / len(values) == pytest.approx(0.3, abs=0.05)


def test_pattern_mix_weights_are_matched(spark: SparkSession) -> None:
    stats = StringStats(
        length=LengthStats(min=14, max=15, mean=14.3),
        patterns=[Pattern(regex=PHONE_US, coverage=0.7), Pattern(regex=PHONE_INTL, coverage=0.3)],
    )
    table = TableProfile(name="t", row_count=4_000, columns=[column("phone", LogicalType.STRING, string=stats)])
    values = _values(table, "phone", spark=spark)

    assert _share(values, PHONE_US) == pytest.approx(0.7, abs=0.03)
    assert _share(values, PHONE_INTL) == pytest.approx(0.3, abs=0.03)


def test_pattern_weights_describe_the_remainder_after_top_values(spark: SparkSession) -> None:
    stats = StringStats(
        length=LengthStats(min=4, max=4, mean=4),
        top_values=[ValueFrequency(value="NONE", frequency=0.5)],
        patterns=[Pattern(regex=r"\d{4}", coverage=0.5)],
    )
    table = TableProfile(name="t", row_count=2_000, columns=[column("code", LogicalType.STRING, string=stats)])
    values = _values(table, "code", spark=spark)

    assert values.count("NONE") == 1_000
    assert _share(values, r"\d{4}") == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize(("mean", "stddev"), [(9.0, 1.5), (6.5, None)])
def test_length_distribution_is_matched(spark: SparkSession, mean: float, stddev: float | None) -> None:
    stats = StringStats(
        length=LengthStats(min=4, max=14, mean=mean, stddev=stddev), patterns=[Pattern(regex=r"[a-z]+", coverage=1.0)]
    )
    table = TableProfile(name="t", row_count=4_000, columns=[column("word", LogicalType.STRING, string=stats)])
    lengths = [len(value) for value in _values(table, "word", spark=spark)]

    assert statistics.mean(lengths) == pytest.approx(mean, abs=0.2)
    if stddev is not None:
        assert statistics.stdev(lengths) == pytest.approx(stddev, abs=0.2)
    assert min(lengths) >= 4
    assert max(lengths) <= 14


def test_unique_keys_and_distinct_count_redraw_instead_of_suffixing(spark: SparkSession) -> None:
    stats = StringStats(length=LengthStats(min=3, max=3, mean=3), patterns=[Pattern(regex=r"\d{3}", coverage=1.0)])
    code = column("code", LogicalType.STRING, string=stats, distinct_count=DistinctCount(value=600, exact=True))
    table = TableProfile(
        name="t", row_count=600, columns=[code], unique_keys=[KeyCandidate(columns=["code"], confidence=1.0)]
    )
    values = _values(table, "code", spark=spark)

    assert len(set(values)) == 600
    assert all(re.fullmatch(r"\d{3}", value) for value in values)


def test_distinct_count_below_row_count_keeps_values_in_the_pattern(spark: SparkSession) -> None:
    stats = StringStats(
        length=LengthStats(min=8, max=8, mean=8), patterns=[Pattern(regex=r"[A-Z]{3}-\d{4}", coverage=1)]
    )
    sku = column("sku", LogicalType.STRING, string=stats, distinct_count=DistinctCount(value=50, exact=True))
    values = _values(TableProfile(name="t", row_count=1_000, columns=[sku]), "sku", spark=spark)

    assert len(set(values)) == 50
    assert all(re.fullmatch(r"[A-Z]{3}-\d{4}", value) for value in values)


def test_nested_struct_fields_follow_their_pattern_mix(spark: SparkSession) -> None:
    postal = column(
        "postal_code",
        LogicalType.STRING,
        string=StringStats(
            length=LengthStats(min=5, max=10, mean=6.0),
            patterns=[Pattern(regex=r"\d{5}", coverage=0.8), Pattern(regex=ZIP4, coverage=0.2)],
        ),
    )
    address = column("address", LogicalType.STRUCT, source_type="struct", children=[postal])
    rows = sample(profile(TableProfile(name="t", row_count=4_000, columns=[address])), spark, seed=5).tables["t"]
    values = [row.address.postal_code for row in rows.collect()]

    assert _share(values, r"\d{5}") == pytest.approx(0.8, abs=0.03)
    assert _share(values, ZIP4) == pytest.approx(0.2, abs=0.03)


def test_pattern_sampling_is_deterministic_per_seed(spark: SparkSession) -> None:
    stats = StringStats(length=LengthStats(min=5, max=10, mean=6.0), patterns=[Pattern(regex=ZIP4, coverage=0.2)])
    table = TableProfile(name="t", row_count=500, columns=[column("zip", LogicalType.STRING, string=stats)])

    assert _values(table, "zip", spark, seed=9) == _values(table, "zip", spark, seed=9)
    assert _values(table, "zip", spark, seed=9) != _values(table, "zip", spark, seed=10)


def test_mixture_residual_moments_and_unsupported_patterns() -> None:
    stats = StringStats(
        length=LengthStats(min=5, max=10, mean=6.0),
        patterns=[Pattern(regex=ZIP4, coverage=0.2), Pattern(regex=r"(?=x)x", coverage=0.1)],
    )
    mixture = string_mixture(stats, 0.0)
    residual = mixture.components[-1]

    assert mixture.unsupported == (r"(?=x)x",)
    assert mixture.residual == pytest.approx(0.8)
    assert mixture.alphabet == "0123456789"
    assert float(residual.probabilities @ residual.lengths) == pytest.approx(5.0, abs=0.01)
    assert {len(mixture.draw(np.random.default_rng(seed))) for seed in range(50)} <= {5, 10}


def test_pattern_alphabet_ignores_literals() -> None:
    assert pattern_alphabet(r"\+1-[a-c]{2}(x|[0-1])") == "01abc"


@pytest.mark.parametrize(
    ("pattern", "runs"),
    [
        (r"[A-Z][a-c]{5,7}", "[ABCDEFGHIJKLMNOPQRSTUVWXYZ][abc]+"),
        (r"\d{2}-[0-1]", "[0123456789]+[01]"),
        ("abc", None),
        ("(a|[0-9])", None),
    ],
)
def test_class_runs_drop_literals_and_free_repeats(pattern: str, runs: str | None) -> None:
    assert class_runs(pattern) == runs


def _small_space(rows: int) -> TableProfile:
    stats = StringStats(length=LengthStats(min=2, max=2, mean=2), patterns=[Pattern(regex=r"\d{2}", coverage=1.0)])
    code = column("code", LogicalType.STRING, string=stats, distinct_count=DistinctCount(value=rows, exact=True))
    return TableProfile(
        name="t", row_count=rows, columns=[code], unique_keys=[KeyCandidate(columns=["code"], confidence=1.0)]
    )


def test_near_full_small_pattern_space_gets_every_value_without_suffixes(spark: SparkSession) -> None:
    result = sample(profile(_small_space(100)), spark, seed=3)
    values = [row.code for row in result.tables["t"].collect()]

    assert sorted(values) == [f"{number:02d}" for number in range(100)]
    assert "unique_keys" in result.report.columns["t.code"].used
    assert "distinct_count" in result.report.columns["t.code"].used


def test_too_small_pattern_space_reports_unmet_without_suffixes(spark: SparkSession) -> None:
    result = sample(profile(_small_space(120)), spark, seed=3)
    values = [row.code for row in result.tables["t"].collect()]

    assert len(set(values)) == 100
    assert all(re.fullmatch(r"\d{2}", value) for value in values)
    assert {"unique_keys", "distinct_count"} <= set(result.report.columns["t.code"].unmet)


def test_enumeration_lists_every_match_in_the_length_range_shortest_first() -> None:
    assert list(iter_matches(r"[ab]\d?", 0, 2)) == ["a", "b"] + [f"{c}{d}" for c in "ab" for d in range(10)]
    assert list(iter_matches(r"[ab]\d?", 2, 2)) == [f"{c}{d}" for c in "ab" for d in range(10)]
    assert list(iter_matches(r"(x|yz)+", 0, 3)) == ["x", "yz", "xx", "xyz", "yzx", "xxx"]


def test_enumeration_skips_lengths_below_the_published_minimum() -> None:
    stats = StringStats(length=LengthStats(min=20, max=20, mean=20), patterns=[Pattern(regex=r"[01]+", coverage=1.0)])
    mixture = string_mixture(stats, 0.0)
    taken = set(itertools.islice(iter_matches(r"[01]+", 20, 20), 5_000))

    value = mixture.first_unused(taken)

    assert value is not None
    assert value not in taken
    assert re.fullmatch(r"[01]{20}", value)
