"""Private text composition, including source-value rather than token support."""

from unittest.mock import patch

import pytest
from pyspark.sql import SparkSession

from dbldatagen_profiler.engines.spark.composition import _composition, _merge_bins
from dbldatagen_profiler.engines.spark.engine import profile_dataframe
from dbldatagen_profiler.model import dump_profile, load_profile
from dbldatagen_profiler.model.profile import COMPOSITION_SHARE_GRID, TextComposition


pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")


def test_k_thinning() -> None:
    bins = _merge_bins(COMPOSITION_SHARE_GRID, [1, 2, 3, 4, 5, 6, 7, 11, 1], [1, 2, 3, 4, 5, 6, 7, 11, 1], 10)
    assert sum(b.count for b in bins) == 40
    assert all(b.support >= 10 for b in bins)
    assert bins[0].lower == 0 and bins[-1].upper == 1


def test_composition_counts_and_tiny_suppression(spark: SparkSession) -> None:
    df = spark.createDataFrame([("Hello 123! world",)] * 20 + [(" ",)] * 10 + [(None,)], ["comment"])
    result = _composition(df, df.comment, 10)
    assert result is not None
    assert sum(b.count for b in result.letters) == 30
    assert sum(b.count for b in result.word_length or []) == 60
    assert all(b.support >= 10 for b in result.word_length or [])
    assert _composition(df.limit(9), df.comment, 10) is None
    # A thousand tokens from one value cannot establish k-value support.
    rare = spark.createDataFrame([("x " * 1000,)] + [("",)] * 19, ["comment"])
    thinned = _composition(rare, rare.comment, 10)
    assert thinned is not None and thinned.word_length is None
    varied = spark.createDataFrame([("a",)] * 9 + [("bb",)] * 9, ["comment"])
    merged = _composition(varied, varied.comment, 10)
    assert merged is not None and merged.word_length is not None
    assert len(merged.word_length) == 1 and merged.word_length[0].support == 18
    controls = spark.createDataFrame([("hi\x1c42\x1fA",)] * 10, ["comment"])
    control_shape = _composition(controls, controls.comment, 10)
    assert control_shape is not None
    assert sum(b.count for b in control_shape.word_length or []) == 30
    assert control_shape.whitespace[0].lower == 0.2


def test_flag_off_identity_and_strict_roundtrip(spark: SparkSession) -> None:
    df = spark.createDataFrame([("Hello there, call 1234567890 please!",)] * 20, ["comment"])
    with patch("dbldatagen_profiler.engines.spark.engine.with_composition", side_effect=AssertionError("flag off")):
        left = profile_dataframe("t", df)
        right = profile_dataframe("t", df, features=set())
    right.created_at = left.created_at
    assert dump_profile(left) == dump_profile(right)
    assert left.spec_version == "0.9.0"
    on = profile_dataframe("t", df, features={"text_composition"})
    assert on.tables[0].columns[0].string is not None
    assert on.tables[0].columns[0].string.composition is not None
    assert on.spec_version == "0.10.0"
    load_profile(dump_profile(on), strict=True)
    second = profile_dataframe("t", df.repartition(2), features={"text_composition"})
    second.created_at = on.created_at
    assert dump_profile(on) == dump_profile(second)
    data = on.model_dump(mode="json")
    data["tables"][0]["columns"][0]["string"]["composition"]["letters"][0]["support"] = 9
    with pytest.raises(ValueError, match="k support"):
        load_profile(data, strict=True)


@pytest.mark.parametrize("bad", ["a", "0.1", True, float("inf")])
def test_numeric_only(bad: object) -> None:
    bucket = {"lower": bad, "upper": 1.0, "count": 20, "support": 20}
    data = {name: [bucket] for name in TextComposition.model_fields if name != "word_length"}
    with pytest.raises(ValueError):
        TextComposition.model_validate(data, context={"strict": True})
