"""Ordered same-row temporal pair profiling."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError
from pyspark.sql import SparkSession

from dbldatagen_profiler.engines.spark import profile_dataframe
from dbldatagen_profiler.model import Profile, dump_profile, load_profile


pytestmark = [pytest.mark.spark, pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")]


def _normalized(profile: Profile) -> str:
    return profile.model_copy(update={"created_at": datetime(2000, 1, 1, tzinfo=timezone.utc)}).model_dump_json()


def test_detects_ordered_temporal_pair_and_suppresses_raw_values(spark: SparkSession) -> None:
    frame = spark.range(200).selectExpr(
        "DATE_ADD(DATE '2025-01-01', CAST(id AS INT)) AS starts_on",
        "DATE_ADD(DATE '2025-01-01', CAST(id + IF(id = 0, -1, id % 20) AS INT)) AS ends_on",
    )

    profile = profile_dataframe("stays", frame, detect_pii=False, features=["temporal_structure"])
    (pair,) = profile.tables[0].temporal_pairs or []

    assert pair.columns == ("starts_on", "ends_on")
    assert pair.ordering_fraction == pytest.approx(0.995)
    assert pair.paired_count == 200
    assert all(0 < quantile.q < 1 for quantile in pair.lag_quantiles)
    assert all(isinstance(quantile.value, int) and quantile.value >= 0 for quantile in pair.lag_quantiles)
    encoded = dump_profile(profile)
    assert "2025-01-" not in encoded.split('"temporal_pairs":', 1)[1]
    load_profile(encoded, strict=True)


def test_does_not_publish_unordered_or_under_2k_temporal_pairs(spark: SparkSession) -> None:
    unordered = spark.range(200).selectExpr(
        "DATE_ADD(DATE '2025-01-01', CAST(id AS INT)) AS a",
        "DATE_ADD(DATE '2025-01-01', CAST(199 - id AS INT)) AS b",
    )
    too_small = spark.range(119).selectExpr(
        "DATE_ADD(DATE '2025-01-01', CAST(id AS INT)) AS a",
        "DATE_ADD(DATE '2025-01-02', CAST(id AS INT)) AS b",
    )

    assert (
        profile_dataframe("t", unordered, detect_pii=False, features=["temporal_structure"]).tables[0].temporal_pairs
        is None
    )
    assert (
        profile_dataframe("t", too_small, detect_pii=False, features=["temporal_structure"]).tables[0].temporal_pairs
        is None
    )


def test_flag_off_is_byte_identical(spark: SparkSession) -> None:
    frame = spark.range(200).selectExpr(
        "TIMESTAMP_MICROS(1700000000000000 + id * 1000000) AS a",
        "TIMESTAMP_MICROS(1700000000000000 + id * 1000000 + (id % 5) * 1000000) AS b",
    )
    baseline = _normalized(profile_dataframe("t", frame, detect_pii=False))

    assert _normalized(profile_dataframe("t", frame, detect_pii=False, features=[])) == baseline
    assert _normalized(profile_dataframe("t", frame, detect_pii=False, features=["string_fidelity"])) == baseline
    assert _normalized(profile_dataframe("t", frame, detect_pii=False, features=["temporal_structure"])) != baseline


def test_timestamp_pairs_with_nulls_and_three_column_chain(spark: SparkSession) -> None:
    frame = spark.range(200).selectExpr(
        "IF(id % 10 = 0, NULL, TIMESTAMP_MICROS(1700000000000000 + id * 10000000)) AS a",
        "IF(id % 15 = 0, NULL, TIMESTAMP_MICROS(1700000001234567 + id * 10000000)) AS b",
        "TIMESTAMP_MICROS(1700000008888888 + id * 10000000) AS c",
    )

    table = profile_dataframe("t", frame, detect_pii=False, features=["temporal_structure"]).tables[0]
    pairs = {pair.columns: pair for pair in table.temporal_pairs or []}

    assert list(pairs) == [("a", "b"), ("b", "c"), ("a", "c")]
    assert pairs[("a", "b")].paired_count == 173
    assert pairs[("a", "c")].paired_count == 180
    assert pairs[("b", "c")].paired_count == 186
    assert {quantile.value for quantile in pairs[("a", "b")].lag_quantiles} == {1_234_567}
    assert {quantile.value for quantile in pairs[("b", "c")].lag_quantiles} == {7_654_321}
    assert {quantile.value for quantile in pairs[("a", "c")].lag_quantiles} == {8_888_888}


def test_strict_validation_rejects_non_k_safe_lag_quantiles(spark: SparkSession) -> None:
    frame = spark.range(200).selectExpr(
        "DATE_ADD(DATE '2025-01-01', CAST(id AS INT)) AS a",
        "DATE_ADD(DATE '2025-01-02', CAST(id AS INT)) AS b",
    )
    profile = profile_dataframe("t", frame, detect_pii=False, features=["temporal_structure"])
    data = profile.model_dump(mode="json")
    data["tables"][0]["temporal_pairs"][0]["ordering_fraction"] = 0.25
    data["tables"][0]["temporal_pairs"][0]["lag_quantiles"] = [
        {"q": 0.15, "value": 86_400_000_000},
        {"q": 0.85, "value": 86_400_000_000},
    ]

    with pytest.raises(ValidationError, match="temporal lag quantile intervals cover fewer than 10 rows"):
        load_profile(data, strict=True)


def _lag_positions(spark: SparkSession, rows: int) -> list[float] | None:
    frame = spark.range(rows).selectExpr(
        "TIMESTAMP_MICROS(1700000000000000 + id * 1000000) AS a",
        "TIMESTAMP_MICROS(1700000000000000 + id * 1000000 + id * 1000) AS b",
    )
    profile = profile_dataframe("t", frame, detect_pii=False, features=["temporal_structure"])
    load_profile(dump_profile(profile), strict=True)
    pairs = profile.tables[0].temporal_pairs
    return [quantile.q for quantile in pairs[0].lag_quantiles] if pairs else None


def test_lag_intervals_between_k_and_2k_rows_are_thinned_or_dropped(spark: SparkSession) -> None:
    assert _lag_positions(spark, 200) == [0.1, 0.25, 0.5, 0.75, 0.9]
    assert _lag_positions(spark, 100) is None


def test_2k_safe_lag_quantiles_keep_the_full_interior_grid(spark: SparkSession) -> None:
    assert _lag_positions(spark, 2000) == [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
