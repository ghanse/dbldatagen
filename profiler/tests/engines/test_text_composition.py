"""Private text composition, including source-value rather than token support."""

from unittest.mock import patch

import pytest
from pyspark.sql import SparkSession

from dbldatagen_profiler.engines.spark.composition import _composition, _merge_bins
from dbldatagen_profiler.engines.spark.engine import profile_dataframe
from dbldatagen_profiler.model import PrivacyPolicy, ValueTreatment, dump_profile, load_profile
from dbldatagen_profiler.model.profile import COMPOSITION_SHARE_GRID, TextComposition
from dbldatagen_profiler.pii import PiiPolicy, PiiRule


pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")


def test_k_thinning() -> None:
    bins = _merge_bins(COMPOSITION_SHARE_GRID, [1, 2, 3, 4, 5, 6, 7, 11, 1], [1, 2, 3, 4, 5, 6, 7, 11, 1], 10)
    assert sum(b.count for b in bins) == 40
    assert all(b.support >= 10 for b in bins)
    assert bins[0].lower == 0.6 and bins[-1].upper == 0.8
    assert bins[0].lower_support == bins[-1].upper_support == 11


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
    assert merged is None  # No individual value-length cell has k source values.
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


@pytest.mark.parametrize("action", ["suppress", "drop"])
def test_pii_policy_excludes_composition(action: str, spark: SparkSession) -> None:
    frame = spark.createDataFrame([("Hello there, call 1234567890 please!",)] * 20, ["comment"])
    policy = PiiPolicy(columns={"t.comment": PiiRule.model_validate({"action": action})})
    profile = profile_dataframe("t", frame, features={"text_composition"}, pii_policy=policy)
    assert profile.tables[0].columns[0].string is not None
    assert profile.tables[0].columns[0].string.composition is None


def test_single_value_tails_do_not_set_edges(spark: SparkSession) -> None:
    frame = spark.createDataFrame([("abcd efgh",)] * 19 + [("9" * 3000,)], ["comment"])
    composition = _composition(frame, frame.comment, 10)
    assert composition is not None and composition.word_length is not None
    assert composition.digits[-1].upper == 1e-9
    assert composition.word_length[-1].upper == 5
    assert composition.value_length[-1].upper == 10
    assert sum(b.count for b in composition.word_length) == 39
    for name in type(composition).model_fields:
        bins = getattr(composition, name)
        assert bins[0].lower_support >= 10 and bins[-1].upper_support >= 10


def test_suppressed_extremes_and_strict_edge_validation(spark: SparkSession) -> None:
    frame = spark.createDataFrame([("Hello there, call 1234567890 please!",)] * 20, ["comment"])
    profile = profile_dataframe("t", frame, features={"text_composition"})
    data = profile.model_dump(mode="json")
    field = data["tables"][0]["columns"][0]["string"]["composition"]["letters"][0]
    field["lower_support"] = 1
    with pytest.raises(ValueError, match="outer edge cell"):
        load_profile(data, strict=True)
    data = profile.model_dump(mode="json")
    field = data["tables"][0]["columns"][0]["string"]["composition"]["letters"][0]
    field["support"] -= 1
    field["lower_support"] -= 1
    field["upper_support"] -= 1
    with pytest.raises(ValueError, match="support must equal count"):
        load_profile(data, strict=True)
    data = profile.model_dump(mode="json")
    data["privacy"]["extremes"] = "suppressed"
    with pytest.raises(ValueError, match="extremes are suppressed"):
        load_profile(data, strict=True)
    suppressed = profile_dataframe(
        "t", frame, features={"text_composition"}, privacy=PrivacyPolicy(extremes=ValueTreatment.SUPPRESSED)
    )
    assert suppressed.tables[0].columns[0].string is not None
    assert suppressed.tables[0].columns[0].string.composition is None


@pytest.mark.parametrize("change", ["phone", "pii_class"])
def test_identifier_name_and_class_floor(change: str, spark: SparkSession) -> None:
    frame = spark.createDataFrame([("Hello there, call 1234567890 please!",)] * 20, ["comment"])
    profile = profile_dataframe("t", frame, features={"text_composition"})
    data = profile.model_dump(mode="json")
    column = data["tables"][0]["columns"][0]
    if change == "phone":
        column["name"] = "phone"
    else:
        column["semantic"]["pii_class"] = "phone"
    with pytest.raises(ValueError, match="free_text_pii"):
        load_profile(data, strict=True)
    renamed = frame.withColumnRenamed("comment", "phone")
    excluded = profile_dataframe("t", renamed, features={"text_composition"})
    assert excluded.tables[0].columns[0].string is not None
    assert excluded.tables[0].columns[0].string.composition is None
