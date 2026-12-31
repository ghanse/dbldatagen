"""PII detection precision (feature group ``pii_precision``, rsi-0029)."""

from __future__ import annotations

import random
from datetime import datetime, timezone

import pytest
from pyspark.sql import DataFrame, SparkSession

from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.model import Semantic, dump_profile, load_profile
from dbldatagen_profiler.pii.detect import analyze_table


pytestmark = [pytest.mark.spark, pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")]

_STREET_TYPES = ["Ave", "St", "Blvd", "Ct.", "Cir.", "Dr.", "Lane", "Pkwy", "Road", "Way", "Boulevard", "Wy"]
_COLORS = ["lace", "snow", "sandy", "powder", "chocolate"]
_FIXED = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _formulation(index: int, rng: random.Random) -> str:
    """A 20-character code like TPC-DS ``i_formulation``: a color word and digits, no whitespace."""
    color = _COLORS[index % len(_COLORS)]
    if index % 2:
        return (color + "0" * 20)[:20]
    ssn = f"{rng.randint(100, 899)}{rng.randint(10, 99)}{rng.randint(1000, 9999)}"
    return (color + ssn + color[0] * 20)[:20]


def _semantics(spark: SparkSession, name: str, values: list[str], *, precision: bool) -> Semantic | None:
    frame = spark.createDataFrame([(value,) for value in values], f"{name} string")
    return analyze_table(frame, precision=precision)[0].get(name)


def _classes(spark: SparkSession, name: str, values: list[str]) -> tuple[str | None, str | None]:
    off, on = (_semantics(spark, name, values, precision=flag) for flag in (False, True))
    return (off.pii_class.value if off else None), (on.pii_class.value if on else None)


def test_street_type_label_column_is_not_a_street_address(spark: SparkSession) -> None:
    values = [_STREET_TYPES[index % len(_STREET_TYPES)] for index in range(240)]
    assert _classes(spark, "ca_street_type", values) == ("street_address", None)
    assert _classes(spark, "street_suffix", values) == ("street_address", None)


def test_fixed_width_code_column_is_not_free_text(spark: SparkSession) -> None:
    rng = random.Random(0)
    values = [_formulation(index, rng) for index in range(200)]
    assert {len(value) for value in values} == {20}
    assert _classes(spark, "i_formulation", values) == ("free_text_pii", None)


@pytest.mark.parametrize(
    ("name", "values", "expected"),
    [
        ("ca_street_name", [f"{word}" for word in ["Main", "Oak", "Elm", "Pine", "Hill"] * 40], "street_address"),
        ("ca_street_number", [str(100 + index % 7) for index in range(200)], "street_address"),
        ("street", ["Main", "Oak", "Elm", "Pine"] * 50, "street_address"),
        ("address", [f"{index} Main St" for index in range(200)], "street_address"),
        ("street_address", ["1 Main St", "2 Oak Ave"], "street_address"),
        ("street_type", [f"{index % 9} Main St" for index in range(200)], "street_address"),
        ("address_type", [f"type{index}" for index in range(200)], "street_address"),
        ("full_name", ["Alice Example", "Bob Example"] * 50, "person_name"),
        ("first_name", ["Alice", "Bob", "Carol"] * 50, "person_name"),
        ("phone", ["+14155552671", "+12125550199"], "phone"),
        ("email", ["alice@example.com", "bob@example.org"], "email"),
        ("notes", ["contact alice@example.com today", "call +14155552671 tomorrow"], "free_text_pii"),
        (
            "comment",
            [f"order {index} shipped, call 415-555-{1000 + index} if late" for index in range(50)],
            "free_text_pii",
        ),
        ("payload", [f"ID:123-45-{6000 + index}:ok" for index in range(20)], "free_text_pii"),
    ],
)
def test_genuine_personal_data_keeps_its_classification(
    spark: SparkSession, name: str, values: list[str], expected: str | None
) -> None:
    off, on = _classes(spark, name, values)
    assert off == on == expected


def _tables(spark: SparkSession) -> dict[str, DataFrame]:
    rng = random.Random(1)
    address = spark.createDataFrame(
        [(index, _STREET_TYPES[index % len(_STREET_TYPES)], f"{index} Main St") for index in range(240)],
        "ca_address_sk long, ca_street_type string, ca_address string",
    )
    item = spark.createDataFrame(
        [(index, _formulation(index, rng)) for index in range(200)], "i_item_sk long, i_formulation string"
    )
    return {"customer_address": address, "item": item}


def _profile_json(spark: SparkSession, features: list[str] | None) -> str:
    profile = profile_tables(_tables(spark), features=features).model_copy(update={"created_at": _FIXED})
    return dump_profile(profile)


def test_flag_off_profile_is_byte_identical(spark: SparkSession) -> None:
    baseline = _profile_json(spark, None)
    assert _profile_json(spark, []) == baseline
    assert _profile_json(spark, ["pii_precision"]) != baseline


def test_reclassified_columns_publish_k_safe_values_and_validate_strictly(spark: SparkSession) -> None:
    off, on = (load_profile(_profile_json(spark, f), strict=True) for f in (None, ["pii_precision"]))
    assert _profile_json(spark, ["pii_precision"]) == _profile_json(spark, ["pii_precision"])

    def column(profile, table: str, name: str):  # noqa: ANN001, ANN202
        found = next(t for t in profile.tables if t.name == table)
        return next(c for c in found.columns if c.name == name)

    street_off, street_on = (column(p, "customer_address", "ca_street_type") for p in (off, on))
    assert street_off.semantic is not None and street_off.string.top_values is None
    assert street_on.semantic is None
    k = on.privacy.min_value_count
    published = {value.value: float(value.frequency) * 240 for value in street_on.string.top_values or []}
    assert set(published) <= set(_STREET_TYPES) and published
    assert all(count >= k - 1e-9 for count in published.values())

    code_off, code_on = (column(p, "item", "i_formulation") for p in (off, on))
    assert code_off.semantic is not None and code_off.semantic.pii_class.value == "free_text_pii"
    assert code_on.semantic is None
    assert all(float(value.frequency) * 200 >= k - 1e-9 for value in code_on.string.top_values or [])

    address_on = column(on, "customer_address", "ca_address")
    assert address_on.semantic is not None and address_on.semantic.pii_class.value == "street_address"
    assert address_on.string.top_values is None
