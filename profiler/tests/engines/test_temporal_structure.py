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


def test_does_not_publish_unordered_or_under_k_temporal_pairs(spark: SparkSession) -> None:
    unordered = spark.range(200).selectExpr(
        "DATE_ADD(DATE '2025-01-01', CAST(id AS INT)) AS a",
        "DATE_ADD(DATE '2025-01-01', CAST(199 - id AS INT)) AS b",
    )
    too_small = spark.range(59).selectExpr(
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
    frame = spark.range(100).selectExpr(
        "TIMESTAMP_MICROS(1700000000000000 + id * 1000000) AS a",
        "TIMESTAMP_MICROS(1700000000000000 + id * 1000000 + (id % 5) * 1000000) AS b",
    )
    baseline = _normalized(profile_dataframe("t", frame, detect_pii=False))

    assert _normalized(profile_dataframe("t", frame, detect_pii=False, features=[])) == baseline
    assert _normalized(profile_dataframe("t", frame, detect_pii=False, features=["string_fidelity"])) == baseline
    assert _normalized(profile_dataframe("t", frame, detect_pii=False, features=["temporal_structure"])) != baseline


def test_strict_validation_rejects_non_k_safe_lag_quantiles(spark: SparkSession) -> None:
    frame = spark.range(100).selectExpr(
        "DATE_ADD(DATE '2025-01-01', CAST(id AS INT)) AS a",
        "DATE_ADD(DATE '2025-01-02', CAST(id AS INT)) AS b",
    )
    profile = profile_dataframe("t", frame, detect_pii=False, features=["temporal_structure"])
    data = profile.model_dump(mode="json")
    data["tables"][0]["temporal_pairs"][0]["lag_quantiles"] = [
        {"q": 0.01, "value": 86_400_000_000},
        {"q": 0.99, "value": 86_400_000_000},
    ]

    with pytest.raises(ValidationError, match="temporal lag quantile intervals cover fewer than 10 rows"):
        load_profile(data, strict=True)
